#!/usr/bin/env python3
"""Audit the complete scientific manifest, raw traces, measurements and witnesses."""
import array
from collections import defaultdict
from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
TOL=1e-12
A_ARMS=("naive","remask","local","full","dense","rotated","blind","stale","infeasible")
B1_ARMS=("vanilla","lap","full","raw_m3","shift_linear")
B2_ARMS=("vanilla","lap","full","no_comb","no_honey","no_hodge","no_affine","no_gain","p1","linear",
         "vanilla_m3","lap_m3","nu1","nu2","wrong_hodge")
SUITES=("A","B1","B2")
BS=305*18+8

def load(name):
    return json.loads((ROOT/name).read_text())

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def write(name,obj):
    (ROOT/name).write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")

def read_trace(f,m,typ):
    f.seek(m["offset"])
    a=array.array(typ)
    a.fromfile(f,m["length"])
    return a

def stride(n):
    return 9*n+n+n//4+n//8+4

class Checks:
    def __init__(self):
        self.gates={}
        self.mutants={}
        self.failures=[]
    def check(self,name,ok,case="",mutant=False):
        target=self.mutants if mutant else self.gates
        ok=bool(ok)
        target[name]=target.get(name,True) and ok
        if not ok:
            self.failures.append(f"{name} {case}".strip())
    def mutant(self,name,ok,case=""):
        self.check(name,ok,case,True)

def manifest():
    return {"A":{f"{n}/{s}/{a}" for n in (64,128,256) for s in range(32) for a in A_ARMS},
            "B1":set(B1_ARMS),"B2":{f"{s}/{t}/{a}" for s in range(32) for t in range(2) for a in B2_ARMS}}

def parity(cpp,py,c):
    summary={}
    expected=manifest()
    for suite in SUITES:
        integer=suite=="A"
        exact=0
        maxerr=0.0
        compared=0
        first=None
        def compare_scalar(x,y,path,discrete):
            nonlocal exact,maxerr,compared,first
            if isinstance(x,bool) or isinstance(y,bool) or discrete:
                good=type(x)==type(y) and x==y
                exact+=not good
                if not good and first is None:
                    first=(path,x,y)
            elif isinstance(x,(int,float)) and isinstance(y,(int,float)):
                good=math.isfinite(x) and math.isfinite(y)
                delta=abs(x-y) if good else math.inf
                maxerr=max(maxerr,delta)
                if delta>TOL and first is None:
                    first=(path,x,y)
            else:
                good=type(x)==type(y) and x==y
                exact+=not good
                if not good and first is None:
                    first=(path,x,y)
            compared+=1
        def walk(x,y,path,discrete):
            nonlocal exact,first
            if isinstance(x,dict) and isinstance(y,dict):
                if x.keys()!=y.keys():
                    exact+=1
                    if first is None: first=(path,sorted(x),sorted(y))
                for k in sorted(x.keys()&y.keys()):
                    walk(x[k],y[k],f"{path}/{k}",discrete or k in ("offset","length","proposals","increases"))
            elif isinstance(x,list) and isinstance(y,list):
                if len(x)!=len(y):
                    exact+=1
                    if first is None: first=(path,len(x),len(y))
                for i,(a,b) in enumerate(zip(x,y)):
                    walk(a,b,f"{path}/{i}",discrete)
            else:
                compare_scalar(x,y,path,discrete)
        c.check(f"{suite}.manifest",set(cpp[suite])==set(py[suite])==expected[suite])
        walk(cpp[suite],py[suite],suite,integer)
        with (ROOT/f"cpp20_{suite}.bin").open("rb") as fc,(ROOT/f"pyref_{suite}.bin").open("rb") as fp:
            previous=0
            for case,m in sorted(cpp[suite].items(),key=lambda p:p[1]["offset"]):
                if case not in py[suite]:
                    continue
                typ="i" if integer else "d"
                nbytes=m["length"]*array.array(typ).itemsize
                c.check(f"{suite}.trace_layout",m["offset"]==previous,case)
                previous+=nbytes
                a=read_trace(fc,m,typ)
                b=read_trace(fp,py[suite][case],typ)
                if suite=="A":
                    n=int(case.split("/")[0])
                    expected_length=m["ticks"]*stride(n)
                else:
                    expected_length=115 if suite=="B1" else 16*BS
                c.check(f"{suite}.trace_layout",len(a)==len(b)==expected_length,case)
                if a.tobytes()==b.tobytes():
                    compared+=len(a)
                    if not integer and not all(map(math.isfinite,a)):
                        maxerr=math.inf
                        if first is None: first=(case,"nonfinite","nonfinite")
                else:
                    if len(a)!=len(b):
                        exact+=1
                        if first is None: first=(case,len(a),len(b))
                    for i,(x,y) in enumerate(zip(a,b)):
                        compare_scalar(x,y,f"{suite}/{case}/trace/{i}",integer)
            c.check(f"{suite}.trace_layout",previous==fc.seek(0,2)==fp.seek(0,2))
        c.check(f"{suite}.parity",exact==0 and maxerr<=TOL,str(first or ""))
        summary[suite]=dict(discrete_mismatches=exact,max_absolute_error=maxerr,scalars_compared=compared,
                            first_mismatch=first,trace_sha256=digest(ROOT/f"cpp20_{suite}.bin"),
                            byte_identical=digest(ROOT/f"cpp20_{suite}.bin")==digest(ROOT/f"pyref_{suite}.bin"))
    c.check("controls.parity",cpp["controls"]==py["controls"])
    c.check("shadow.parity",cpp["shadow"]==py["shadow"])
    return summary

def science(result,prefix):
    c=Checks()
    A,B1,B2=(result[s] for s in SUITES)
    with (ROOT/f"{prefix}_A.bin").open("rb") as f:
        for n in (64,128,256):
            nv=fv=dense_count=skip_count=0
            for seed in range(32):
                case=f"{n}/{seed}"
                a={arm:A[f"{case}/{arm}"] for arm in A_ARMS}
                full,dense=a["full"],a["dense"]
                c.check("A.valid",full["final_v"]==full["wrong"]==full["masks"]==0 and full["released"] and
                        not full["false_release"] and full["ticks"]==24,case)
                c.check("A.completion",1<=full["completion"]<=8,case)
                c.check("A.tail",full["tail_flips"]==0,case)
                c.check("A.flips",full["max_flips"]<=6,case)
                c.check("A.proposal_savings",dense["proposals"]>0 and 100*(dense["proposals"]-full["proposals"])>=15*dense["proposals"],case)
                c.check("A.counted_work",dense["proposals"]==24*n and full["proposals"]==20*n//8 and
                        full["transitions"]==12*n//8,case)
                nv+=a["naive"]["final_v"]
                fv+=full["final_v"]
                dense_count+=dense["proposals"]
                skip_count+=full["proposals"]
                c.mutant("A.naive_wrong",a["naive"]["final_v"]==n//2 and a["naive"]["wrong"]==n//4,case)
                c.mutant("A.remask_livelock",a["remask"]["transitions"]==24*n and a["remask"]["completion"]==0,case)
                c.mutant("A.local_livelock",a["local"]["transitions"]==16*n and a["local"]["completion"]==0,case)
                c.mutant("A.blind_verifier",a["blind"]["false_release"] and a["blind"]["final_v"]>0,case)
                c.mutant("A.stale_alias",a["stale"]["stale"] and a["stale"]["ticks"]==2 and not a["stale"]["released"],case)
                c.mutant("A.infeasible",a["infeasible"]["infeasible"] and not a["infeasible"]["released"] and a["infeasible"]["final_v"]==1,case)
                c.mutant("A.rotated_mask",a["rotated"]["proposals"]==full["proposals"] and a["rotated"]["final_v"]>0,case)
                ft,dt,rt=[read_trace(f,a[arm],"i") for arm in ("full","dense","rotated")]
                ss=stride(n)
                match=True
                monotone=True
                rotation=True
                old_r=[0]*(n//8)
                for k in range(24):
                    base=k*ss
                    for i in range(n):
                        pos=base+9*i
                        # Dense and skip must agree on every decision, including the actual open proposal.
                        for l in (0,1,2,4,5,6,7):
                            match &= ft[pos+l]==dt[pos+l]
                        if ft[pos+8]:
                            match &= ft[pos+3]==dt[pos+3]
                        p=(i//8)*8+(i+7)%8
                        rotation &= rt[pos+8]==ft[base+9*p+8]
                    match &= ft[base+9*n:base+ss-2]==dt[base+9*n:base+ss-2]
                    match &= ft[base+ss-1]==dt[base+ss-1]
                    ranks=ft[base+9*n+n+n//4:base+ss-4]
                    monotone &= all(a>=b for a,b in zip(ranks,old_r))
                    old_r=ranks
                c.check("A.skip_decision_parity",match,case)
                c.check("A.prefix_monotone",monotone,case)
                c.check("A.rotated_count_trace",rotation,case)
            c.check("A.aggregate_V",nv>0 and 2*fv<=nv,str(n))
            c.check("A.aggregate_skip",dense_count>0 and 100*(dense_count-skip_count)>=15*dense_count,str(n))
    controls=result["controls"]
    c.mutant("A.P1_unranked",controls["p1_12"][0]==24 and controls["p1_24"][0]==48)
    c.check("A.P1_ranked",controls["p1_ranked"]==[6,1,0,1])
    full=B1["full"];vanilla=B1["vanilla"]
    c.check("B1.monotone",full["increases"]==0)
    c.check("B1.peak",full["peak"]<=1+TOL)
    c.check("B1.peak_reduction",vanilla["peak"]>0 and full["peak"]<=0.7*vanilla["peak"]+TOL)
    c.check("B1.final_energy",0.060-TOL<=full["final"]<=0.063+TOL)
    c.mutant("B1.raw_transient",vanilla["peak"]>1+TOL and B1["raw_m3"]["peak"]>1+TOL)
    with (ROOT/f"{prefix}_B2.bin").open("rb") as f:
        for seed in range(32):
            for task in range(2):
                case=f"{seed}/{task}"
                a={arm:B2[f"{case}/{arm}"] for arm in B2_ARMS}
                full,van,lap=a["full"],a["vanilla"],a["lap"]
                c.check("B2.dc",full["dc_max"]==0 and full["drift"]>0,case)
                c.check("B2.keep",0.90-TOL<=full["keep"]<=1.01+TOL,case)
                c.check("B2.error",full["err"]<=0.01+TOL and full["err"]<=0.8*min(van["err"],lap["err"])+TOL,case)
                c.check("B2.high",lap["high"]>0 and full["high"]<=0.01*lap["high"]+TOL,case)
                c.check("B2.forbidden",full["total"]>0 and full["forbidden"]<=TOL,case)
                c.check("B2.counts",all(v["proposals"]==16*305*3 for v in a.values()),case)
                c.check("B2.reference",abs(full["keep"]-(32/33)**2)<=TOL and
                        abs(full["err"]-0.002768676296)<=TOL and abs(full["high"]/lap["high"]-0.000094523382)<=TOL,case)
                for arm in B2_ARMS:
                    if arm!="no_affine":
                        c.check("B2.all_arm_dc",a[arm]["dc_max"]==0,f"{case}/{arm}")
                c.mutant("B2.nu1",a["nu1"]["keep"]<0.90 and abs(a["nu1"]["keep"]-1/4)<=TOL,case)
                c.mutant("B2.nu2",a["nu2"]["keep"]<0.90 and abs(a["nu2"]["keep"]-1/9)<=TOL,case)
                c.mutant("B2.no_affine",a["no_affine"]["dc_max"]>TOL,case)
                c.mutant("B2.no_hodge",a["no_hodge"]["forbidden"]>TOL,case)
                c.mutant("B2.no_honey",a["no_honey"]["err"]>0.01 and a["no_honey"]["spread"]>full["spread"],case)
                c.mutant("B2.no_gain",a["no_gain"]["high"]>0.01*lap["high"],case)
                c.mutant("B2.p1",a["p1"]["high"]>0.01*lap["high"],case)
                c.check("B2.comb_ablation_spread",a["no_comb"]["spread"]>full["spread"],case)
                c.check("B2.clock_null",abs(a["linear"]["err"]-full["err"])<=TOL and
                        abs(a["vanilla_m3"]["err"]-van["err"])<=TOL and abs(a["lap_m3"]["err"]-lap["err"])<=TOL,case)
                trace=read_trace(f,full,"d")
                # DC common stream is (1/8,-1/8) before and after C and H, then projected.
                c.check("B2.common_signal",all(trace[k*BS:k*BS+6]==trace[k*BS+6:k*BS+12] for k in range(16)),case)
                if task==1:
                    wrong=read_trace(f,a["wrong_hodge"],"d")
                    last=15*BS
                    desired=[wrong[last+18+12+2*r+1] for r in range(3)]+[wrong[last+36+12+2*r] for r in range(3)]
                    c.mutant("B2.wrong_physical_curl",max(map(abs,desired))<=TOL and a["wrong_hodge"]["err"]>0.01,case)
                # Recompute fixed-order checksums from the selected, charged shadow arms.
                for j,arm in enumerate(B2_ARMS[:3]):
                    selected=trace if arm=="full" else read_trace(f,a[arm],"d")
                    checksum=0.0
                    for value in selected:
                        checksum+=value
                    c.check("B2.shadow",checksum==result["shadow"][case][j],f"{case}/{arm}")
    C=((Q(1,2),Q(1,2),Q(0)),(Q(0),Q(0),Q(1)),(Q(1,2),Q(1,2),Q(0)))
    H=tuple(tuple(Q(i==j,4)+Q(1,4) for j in range(3)) for i in range(3))
    c.check("B2.balanced_common",all(sum(row)==1 for row in C+H) and all(sum(col)==1 for col in zip(*C)))
    w={key:list(map(Q,value)) for key,value in controls["witnesses"].items()}
    c.mutant("B.symmetrization",w["symmetrization"]==[Q(13,2),Q(29,16),Q(49,16),Q(7,8),Q(-3,8),Q(-7,4)])
    c.mutant("B.stable_factors",w["stable_factors"][:4]==[Q(1,2),Q(1,2),Q(21,4),Q(5,4)] and w["stable_factors"][4]==Q(1,16))
    c.check("B.spectral_selectivity",w["spectral"]==[Q(6),Q(86),Q(4,9),Q(129*32,33)])
    c.mutant("B.sequential_KKT",w["kkt"]==[0,1,Q(1,2),1,0,0,0,0,Q(-1,4),Q(3,4)])
    c.mutant("B.Farkas_empty",w["farkas"]==[0,0,1])
    c.mutant("B.floor_cycle",w["floor"][:2]==[1,0] and w["floor"][4]==0)
    c.mutant("B.floor_stall",w["floor"][2:4]==[1,Q(1,2)])
    c.mutant("B.alias_expansion",w["alias"]==[Q(1,2),Q(3,2)])
    c.mutant("B.shared_verifier",w["verifier"]==[0,0,1,1])
    c.mutant("B.Lakatos_diagonal_stall",w["lakatos"]==[Q(3,2),Q(1,2),0,0,0,-1] and
             max(max(v.numerator.bit_length(),v.denominator.bit_length()) for v in w["lakatos"])<=128)
    p=w["lyapunov"]
    c.check("B.P_energy_identity",p[:4]==[0]*4 and p[4]>0 and p[5]>0)
    c.mutant("B.P_norm_false",p[6]==Q(-27467,1500625))
    c.check("B.M_norm",p[7:9]==[Q(31,400),Q(561,40000)])
    c.mutant("B.Euclidean_norm_false",p[9]==Q(-639,160000))
    c.mutant("B.anisotropic_order",w["anisotropy"]==[Q(-5,2),Q(1,2),Q(1,2),Q(1,2),Q(1,4)])
    c.mutant("B.metric_and_exit",w["metric"]==[Q(5,4),2,Q(207,200)])
    c.mutant("B.oblique_and_residual_comb",w["oblique_comb"]==[2,Q(81,64),4])
    c.mutant("B.Honey_before_constraint",w["honey_before_constraint"]==[Q(1,4)])
    c.mutant("B.diagonal_blind",w["diagonal_blind"]==[0,0,-1])
    return c

def telemetry(result,bench):
    cache=bench["environment"]["cache"]
    line=cache["cache_line"]
    entries={}
    for name,arena,fixture,trace in (("A",cache["A_arena"],cache["A_fixture"],cache["A_trace_max"]),
                                     ("B1",16,16,cache["B1_trace"]),
                                     ("B2",cache["B2_arena"],cache["B2_fixture"],cache["B2_trace"])):
        hot=arena+fixture
        inclusive=hot+trace
        entries[name]=dict(arena_bytes=arena,fixture_bytes=fixture,trace_bytes=trace,hot_bytes=hot,
                           hot_cache_lines=math.ceil(hot/line),hot_rounded_bytes=math.ceil(hot/line)*line,
                           inclusive_bytes=inclusive,inclusive_lines=math.ceil(inclusive/line),
                           hot_fits_l1=hot<=cache["L1"],inclusive_fits_l1=inclusive<=cache["L1"],
                           inclusive_fits_l2=inclusive<=cache["L2"])
    full=sum(v["proposals"] for k,v in result["A"].items() if k.endswith("/full"))
    dense=sum(v["proposals"] for k,v in result["A"].items() if k.endswith("/dense"))
    return dict(cache=cache,working_sets=entries,full_proposals=full,dense_proposals=dense,
                compute_skip_ratio=1-full/dense,active_fraction=full/dense,
                theoretical_silicon_marginal_ratio=128,cache_residency_kind="capacity comparison, no hardware cache hit counters")

def roofline_accounting(result,bench):
    """Logical source-level kernel traffic, independent of compiler cache/load elimination.

    Count scalar arithmetic, comparisons and transfers of typed operands. Exclude loop
    indexing, pointer arithmetic and clock setup; count each trace write. A row probe
    charges a conservative three 32-bit operands, including short-circuited operands.
    """
    arows={}
    for arm in A_ARMS:
        cases=[(int(k.split("/")[0]),v) for k,v in result["A"].items() if k.endswith("/"+arm)]
        ticks=sum(v["ticks"] for _,v in cases)
        sites=sum(n*v["ticks"] for n,v in cases)
        proposals=sum(v["proposals"] for _,v in cases)
        rows=sum(v["row_reads"] for _,v in cases)
        trace_bytes=sum(v["length"]*4 for _,v in cases)
        # Tag encoding (2*8), normalized signal (11), transition/count (2),
        # one arithmetic slot per lookup and row probe. Comparison slots are
        # one tag, presence, threshold, timer, reset and transition per site,
        # plus the row probes. This is a nominal budget, not retired instructions.
        ops=29*sites+proposals+rows+ticks
        comparisons=6*sites+3*rows
        # Tag/pred/label reads, bank and flip writes, rank read, proposal
        # operands, verifier row operands, and output trajectory.
        read_bytes=(4+4+8+4+4)*sites+8*proposals+12*rows
        write_bytes=(16+4)*sites+trace_bytes
        arows[arm]=dict(ticks=ticks,sites=sites,proposals=proposals,row_reads=rows,
                        ops=ops,comparisons=comparisons,read_bytes=read_bytes,write_bytes=write_bytes,
                        ops_per_tick=ops/ticks,comparisons_per_tick=comparisons/ticks,
                        bytes_per_tick=(read_bytes+write_bytes)/ticks,
                        read_bytes_per_tick=read_bytes/ticks,write_bytes_per_tick=write_bytes/ticks,
                        intensity=ops/(read_bytes+write_bytes))
    b1rows={}
    for arm in B1_ARMS:
        # Shifted 2x2 multiply and scale: 10 ops, raw triangular path: 7.
        # T and hone: 12 ops, norm: 3 ops. One energy increase comparison.
        ops=(10 if arm in ("full","shift_linear") else 7)+12+3
        rd=8+16
        wr=16+7*8
        b1rows[arm]=dict(ops_per_tick=ops,comparisons_per_tick=1,read_bytes_per_tick=rd,
                         write_bytes_per_tick=wr,bytes_per_tick=rd+wr,intensity=ops/(rd+wr))
    b2rows={}
    for arm in B2_ARMS:
        base=arm in ("vanilla","lap","vanilla_m3","lap_m3")
        comb=not base and arm!="no_comb"
        honey=not base and arm!="no_honey"
        hodge=not base and arm!="no_hodge"
        gain=arm not in ("vanilla","vanilla_m3","no_gain")
        p1=arm in ("lap","lap_m3","p1")
        ops=6
        comparisons=0
        rd=8
        wr=8*8
        for q,count in ((0,1),(1,2),(64,302)):
            # Raw stream proposal, common-stream filters, Hodge, modal gain.
            raw_ops=0 if not q else 42 if q==1 else 30
            filter_ops=4*comb+24*honey+(18*hodge+(9 if p1 else 10)*gain if q else 0)
            # Six-coordinate target/blend (31), mean (6), diagnostic energy,
            # reference error and spread (21 per stream), forbidden energy (7
            # per stream), high/DC energy sums, and DC drift / low-band keep.
            diagnostic=6+3*21+(21 if q else 12)+3*(q!=1)+5*(q==1)
            ops+=count*(raw_ops+filter_ops+31+diagnostic)
            comparisons+=count*(3*(1+bool(q))+2+1+2*bool(q)+1+1+12+1)
            # Fixture, raw/f buffers, C/H/D/g operand traffic, old/candidate
            # state, per-mode diagnostic reads, and raw/f/state trace.
            rd_mode=24+48+48*comb+96*honey+(48*hodge+48*gain if q else 0)+96+144+96
            wr_mode=48+48+48*comb+48*honey+(48*hodge+48*gain if q else 0)+48+144
            if not q:
                rd_mode+=48
                wr_mode+=48*(arm!="no_affine")
            rd+=count*rd_mode
            wr+=count*wr_mode
        b2rows[arm]=dict(ops_per_tick=ops,comparisons_per_tick=comparisons,read_bytes_per_tick=rd,
                         write_bytes_per_tick=wr,bytes_per_tick=rd+wr,intensity=ops/(rd+wr))
    rates={}
    for suite,rows,count in (("A",arows,arows["full"]["ticks"]),("B1",b1rows,4096*16),("B2",b2rows,64*16)):
        r=rows["full"]
        item={}
        for label,threads in (("cpp_serial",1),("cpp_parallel",bench["environment"]["physical_cores"])):
            elapsed=bench["suites"][suite][label]["median_ms"]/1000
            w=bench["roofline"][str(threads)]["W"]["rate_per_s"]
            f=bench["roofline"][str(threads)]["F"]["rate_per_s"]
            rate=dict(logical_bytes_per_s=count*r["bytes_per_tick"]/elapsed,
                      ops_per_s=count*r["ops_per_tick"]/elapsed,ticks_per_s=count/elapsed,
                      empirical_ceiling_ops_per_s=min(f,r["intensity"]*w))
            if suite=="A":
                rate["sites_per_s"]=r["sites"]/elapsed
            item[label]=rate
        rates[suite]=item
    return dict(model="scalar logical source-level budget; A uses conservative nominal probe slots; excludes address arithmetic, loop control and clock setup; includes trace writes and diagnostics",
                arms={"A":arows,"B1":b1rows,"B2":b2rows},full_rates=rates)

def benchmark_trace_check(data,prefix,bench,c):
    # Independently consume the observable batch traces in the same fixed order.
    for suite in SUITES:
        checksum=0.0
        count=0
        with (ROOT/f"{prefix}_{suite}.bin").open("rb") as f:
            rows=[(k,v) for k,v in sorted(data[suite].items(),key=lambda kv:kv[1]["offset"])
                  if k=="full" or k.endswith("/full")]
            for _,v in rows:
                tr=read_trace(f,v,"i" if suite=="A" else "d")
                repeats=4096 if suite=="B1" else 1
                for _ in range(repeats):
                    count+=1
                    for value in tr:
                        checksum+=value
        c.check(f"C.{prefix}.{suite}.observable_work",count=={"A":96,"B1":4096,"B2":64}[suite] and
                checksum==bench["suites"][suite]["python"]["checksum"],f"count={count} checksum={checksum:.17g}")

def main():
    seal=sys.argv[1:]==["--seal"]
    cpp,py=(load(f"{name}_results.json") for name in ("cpp20","pyref"))
    bench=load("benchmark.json")
    repeatability=load("science_repeatability.json")
    c=Checks()
    p=parity(cpp,py,c)
    sc={}
    for name,data in (("cpp20",cpp),("pyref",py)):
        check=science(data,name)
        sc[name]=check
        for gate,ok in check.gates.items():
            c.check(f"{name}.{gate}",ok)
        for mutant,ok in check.mutants.items():
            c.mutant(f"{name}.{mutant}",ok)
        c.failures.extend(f"{name} {failure}" for failure in check.failures)
        hashes=repeatability[name]
        c.check(f"C.{name}.repeatability",len(hashes)==3 and hashes[0]==hashes[1]==hashes[2])
        for suite in SUITES:
            filename=f"{name}_{suite}.bin"
            c.check(f"C.{name}.trace_hash",digest(ROOT/filename)==hashes[-1][filename],suite)
        raw=ROOT/f"{name}_science.json"
        if seal and not raw.exists():
            raw.write_bytes((ROOT/f"{name}_results.json").read_bytes())
        c.check(f"C.{name}.science_hash",raw.exists() and digest(raw)==hashes[-1][f"{name}_results.json"])
        benchmark_trace_check(data,name,bench,c)
        if raw.exists():
            raw_data=json.loads(raw.read_text())
            c.check(f"C.{name}.science_payload",all(data[k]==v for k,v in raw_data.items()))
    for suite in SUITES:
        info=bench["suites"][suite]
        c.check(f"C.{suite}.speedup",info["speedup"]>=20 and
                info["speedup"]==info["python"]["median_ms"]/info["cpp_parallel"]["median_ms"])
        c.check(f"C.{suite}.paired_samples",all(len(info[k]["samples_ms"])==11 and info[k]["repeats"]>=1 and
                all(x>0 and math.isfinite(x) for x in info[k]["samples_ms"]) for k in ("python","cpp_parallel","cpp_serial")))
        c.check(f"C.{suite}.benchmark_checksum",len({info[k]["checksum"] for k in ("python","cpp_parallel","cpp_serial")})==1)
    n=bench["environment"]["physical_cores"]
    c.check("C.roofline",all(bench["roofline"][str(t)][k]["rate_per_s"]>0 and
                           len(bench["roofline"][str(t)][k]["samples_ms"])==11 for t in (1,n) for k in ("W","F")))
    c.check("C.compiler","16.2.1" in bench["environment"]["compiler"])
    t=telemetry(cpp,bench)
    t["roofline_accounting"]=roofline_accounting(cpp,bench)
    passed=all(c.gates.values()) and all(c.mutants.values())
    out=dict(status="PASS" if passed else "FAIL",kill_gates=c.gates,mutant_detections=c.mutants,parity=p,failures=c.failures,
             telemetry=t,timing=bench)
    if seal:
        for name,data in (("cpp20",cpp),("pyref",py)):
            data.update(kill_gates=sc[name].gates,mutant_detections=sc[name].mutants,overall_kill_gates=c.gates,
                        overall_mutant_detections=c.mutants,parity=p,timing=bench,telemetry=t,status=out["status"])
            write(f"{name}_results.json",data)
        write("audit_results.json",out)
    else:
        stored=load("audit_results.json")
        if stored!=out:
            c.check("C.sealed_audit",False,"sealed result differs from recomputation")
            passed=False
        for data in (cpp,py):
            if data.get("overall_kill_gates")!=c.gates or data.get("overall_mutant_detections")!=c.mutants:
                c.check("C.sealed_gates",False,"JSON gates differ from recomputation")
                passed=False
    print(f"Stage-1 {'PASS' if passed else 'FAIL'}")
    for suite in SUITES:
        print(f"{suite} compared={p[suite]['scalars_compared']} discrete_mismatches={p[suite]['discrete_mismatches']} "
              f"max_abs={p[suite]['max_absolute_error']:.17g} speedup={bench['suites'][suite]['speedup']:.17g}")
    for name,ok in sorted(c.gates.items()):
        print(f"GATE {'PASS' if ok else 'FAIL'} {name}")
    for name,ok in sorted(c.mutants.items()):
        print(f"MUTANT {'DETECTED' if ok else 'MISSED'} {name}")
    for fail in c.failures:
        print("FAILURE",fail)
    print(f"gates={sum(c.gates.values())}/{len(c.gates)} mutants={sum(c.mutants.values())}/{len(c.mutants)}")
    print(f"compute_skip_ratio={t['compute_skip_ratio']:.17g}")
    return 0 if passed else 1

if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,EOFError,OverflowError) as exc:
        print(f"Stage-1 FAIL: {type(exc).__name__}: {exc}")
        sys.exit(1)
