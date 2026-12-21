#!/usr/bin/env python3
"""Scalar CPython implementation of the frozen Stage-1 fixtures."""
import array
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS_A = ("naive", "remask", "local", "full", "dense", "rotated", "blind", "stale", "infeasible")
ARMS_B1 = ("vanilla", "lap", "full", "raw_m3", "shift_linear")
ARMS_B2 = ("vanilla", "lap", "full", "no_comb", "no_honey", "no_hodge", "no_affine", "no_gain",
           "p1", "linear", "vanilla_m3", "lap_m3", "nu1", "nu2", "wrong_hodge")
A_FIELDS = 9
B_FIELDS = 18
MODES = [(0, 0), (1, 0), (0, 1)] + [(i, j) for i in range(-16, 17) for j in range(-16, 17)
                                          if (i > 0 or (i == 0 and j > 0)) and 64 <= i*i+j*j <= 256]
M = len(MODES)
B_STRIDE = M*B_FIELDS+8

def fixture_a(n, s):
    truth = [( (73*s+151*b+19*s*b+41) % 256 >> j) & 1 for b in range(n//8) for j in range(8)]
    obs = [v ^ (i % 8 in (2, 5)) for i, v in enumerate(truth)]
    parent = [(i//8)*8+(i+7)%8 for i in range(n)]
    edge = [truth[i]^truth[parent[i]] for i in range(n)]
    links = [truth[8*b+7]^truth[(8*b+8)%n] for b in range(n//8)]
    return (n,s,obs,truth[::8],parent,edge,links), truth

def astride(n):
    return A_FIELDS*n+n+n//4+n//8+4

def tag(n,s,arm,k,i):
    return (((((s*257+n)*16+arm)*25+k)*256)+i)

def prefix(vals, anchors, edge, b, blind):
    j = 0
    reads = 0
    while j < 8:
        i = b*8+j
        reads += 1
        if vals[i] < 0 or (not blind and (vals[i] != anchors[b] if j == 0 else
                                         (vals[i]^vals[i-1]) != edge[i])):
            break
        j += 1
    return j, reads

def scan_a(fix, arm, out, rotated=None):
    n,s,obs,anchors,parent,edge,links = fix
    arm_id = ARMS_A.index(arm)
    ranked = arm_id >= 3
    blind = arm == "blind"
    if arm == "infeasible":
        edge = edge.copy()
        edge[0] ^= 1
    stride = astride(n)
    vals, timers, prior, flips = [-1]*n, [0]*n, [-1]*n, [0]*n
    tags = [tag(n,s,arm_id,0,i) for i in range(n)]
    rows = [0]*(n+n//4)
    new = [-1]*n
    next_timer, next_prior, next_tags = [0]*n, [-1]*n, [0]*n
    r = [0]*(n//8)
    counts = 0
    reads = 0
    for k in range(24):
        if arm == "stale" and k == 2:
            tags[0] -= 256
        for i in range(n):
            if tags[i] != tag(n,s,arm_id,k,i):
                return k, True, False, counts, reads
        if ranked:
            for b in range(n//8):
                r[b], nr = prefix(vals,anchors,edge,b,blind)
                reads += nr
        base = k*stride
        tick_count = 0
        for i in range(n):
            j = i%8
            b = i//8
            p = parent[i]
            old = vals[i]
            closed = old >= 0
            compute = arm != "full" or not closed
            if arm == "rotated":
                compute = bool(rotated[base+A_FIELDS*p+8])
            proposal = (anchors[b] if j == 0 else (vals[p]^edge[i] if vals[p]>=0 else obs[i])) if compute else -1
            tick_count += compute
            noise = ((s+3*i+k)%3-1)*0.25
            sigma = 2.0**(k%5-2)
            raw = sigma*(1-2*(vals[p]>=0)+noise)
            z = raw/sigma
            reset = 0
            value, timer, prev = old, 0, -1
            if ranked and j == r[b] and not closed:
                z = 1+noise
            if arm == "naive":
                if k == 0:
                    value = proposal
            elif closed:
                if ranked:
                    if j == r[b]:
                        reset = 2
                elif z <= (0 if arm == "remask" else -0.5):
                    reset = 1
                if reset:
                    value = -1
            elif compute and z >= (0 if arm == "remask" else 0.5):
                timer = timers[i]+1 if prior[i]==proposal else 1
                prev = proposal
                if timer >= (1 if arm == "remask" else 2):
                    value, timer, prev = proposal, 0, -1
            flips[i] += (old >= 0) != (value >= 0)
            new[i], next_timer[i], next_prior[i] = value,timer,prev
            next_tags[i] = tag(n,s,arm_id,k+1,i)
            pos = base+A_FIELDS*i
            out[pos:pos+A_FIELDS] = [value,timer,prev,proposal,reset,int(z*4),k+1,flips[i],int(compute)]
        counts += tick_count
        # Direct independent verification, including the closing and cross-block edges.
        v = 0
        offset = base+A_FIELDS*n
        for i in range(n):
            p = parent[i]
            rows[i] = int(new[i]<0 or new[p]<0 or (new[i]^new[p])!=edge[i])
            v += rows[i]
        for b in range(n//8):
            i = 8*b
            rows[n+2*b] = int(new[i]<0 or new[i]!=anchors[b])
            rows[n+2*b+1] = int(new[i+7]<0 or new[(i+8)%n]<0 or
                                (new[i+7]^new[(i+8)%n])!=links[b])
            v += rows[n+2*b]+rows[n+2*b+1]
        reads += len(rows)
        out[offset:offset+len(rows)] = [0]*len(rows) if blind else rows
        offset += len(rows)
        all_ranked = True
        for b in range(n//8):
            rank, nr = prefix(new,anchors,edge,b,blind)
            reads += nr
            out[offset+b] = rank
            all_ranked &= rank == 8
        release = (blind and all_ranked) or (not blind and v==0)
        infeasible = ranked and all_ranked and v!=0 and not blind
        out[base+stride-4:base+stride] = [int(release),int(infeasible),tick_count,reads]
        vals,new = new,vals
        timers,next_timer = next_timer,timers
        prior,next_prior = next_prior,prior
        tags,next_tags = next_tags,tags
        if infeasible:
            return k+1, False, True, counts, reads
    return 24, False, False, counts, reads

def score_a(fix, truth, arm, out, ret):
    n,s,_,anchors,parent,edge,links = fix
    ticks,stale,infeasible,proposals,reads = ret
    if arm=="infeasible":
        edge = edge.copy()
        edge[0] ^= 1
    stride = astride(n)
    violations, changes, releases = [], [], []
    best = n+n//4
    last = [0]*n
    for k in range(ticks):
        base = k*stride
        vals = out[base:base+n*A_FIELDS:A_FIELDS]
        fs = out[base+7:base+n*A_FIELDS:A_FIELDS]
        v = sum(vals[i]<0 or vals[parent[i]]<0 or vals[i]^vals[parent[i]]!=edge[i] for i in range(n))
        v += sum(vals[8*b]<0 or vals[8*b]!=anchors[b] for b in range(n//8))
        v += sum(vals[8*b+7]<0 or vals[(8*b+8)%n]<0 or vals[8*b+7]^vals[(8*b+8)%n]!=links[b] for b in range(n//8))
        violations.append(v)
        changes.append(sum(fs)-sum(last))
        last = fs
        if min(vals)>=0:
            best = min(best,v)
        releases.append(bool(out[base+stride-4]))
    completion = 0
    if violations and violations[-1]==0:
        completion = 1+next((k+1 for k in range(ticks-1,-1,-1) if violations[k]!=0),0)
    return dict(ticks=ticks,stale=stale,infeasible=infeasible,proposals=proposals,row_reads=reads,
                final_v=violations[-1],best_latched_v=best,masks=vals.count(-1),
                wrong=sum(v>=0 and v!=t for v,t in zip(vals,truth)),completion=completion,
                transitions=sum(last),max_flips=max(last),tail_flips=sum(changes[16:]),
                false_release=any(r and v!=0 for r,v in zip(releases,violations)),
                released=any(releases),violations=violations,changes=changes)

def m3(u):
    return 10*u**3-15*u**4+6*u**5

# Binary fractions at the exact 16 clock nodes, using identical multiplication order.
def clock(warp):
    if not warp:
        return [1/16]*16
    def m(u):
        u2=u*u
        u3=u2*u
        return 10*u3-15*(u3*u)+6*((u3*u)*u)
    return [m((k+1)/16)-m(k/16) for k in range(16)]

def scan_b1(arm,out,x0=0.0,y0=1.0):
    ds=clock(arm in ("full","raw_m3"))
    x,y=x0,y0
    out[0:3]=[x,y,x*x+y*y]
    shift=arm in ("full","shift_linear")
    gain=32/33 if arm=="lap" else 1.0
    for k,d in enumerate(ds):
        fx=2*((-3*x+2.5*y) if shift else (-x+5*y))*gain
        fy=2*((2.5*x-3*y) if shift else -y)*gain
        tx=x+2*d*fx
        ty=y+2*d*fy
        x=x+0.5*(tx-x)
        y=y+0.5*(ty-y)
        out[3+7*k:10+7*k]=[fx,fy,tx,ty,x,y,x*x+y*y]

def score_b1(out):
    es=[out[2]]+[out[9+7*k] for k in range(16)]
    return dict(peak=math.sqrt(max(es)),peak_squared=max(es),final=es[-1],
                increases=sum(b>a+1e-12 for a,b in zip(es,es[1:])))

def fixture_b2(s,task):
    result=[]
    for i,j in MODES:
        q=i*i+j*j
        dx,dy,nx,ny=(-j,i,i,j) if task else (i,j,-j,i)
        sign=1-2*((37*(i+17)+67*(j+17)+29*s+11*s*(i+17))%101<50)
        result.append((q,dx,dy,nx,ny,sign))
    return result

def scan_b2(fix,arm,out):
    warp=arm not in ("vanilla","lap","linear")
    ds=clock(warp)
    comb=arm not in ("vanilla","lap","vanilla_m3","lap_m3","no_comb")
    honey=arm not in ("vanilla","lap","vanilla_m3","lap_m3","no_honey")
    hodge=arm not in ("vanilla","lap","vanilla_m3","lap_m3","no_hodge")
    power=1 if arm in ("lap","lap_m3","p1") else 2
    nu=1.0 if arm=="nu1" else 2.0 if arm=="nu2" else 1/32
    gain_on=arm not in ("vanilla","vanilla_m3","no_gain")
    project=arm!="no_affine"
    x=[0.0]*(M*6)
    elapsed=0.0
    for k,d in enumerate(ds):
        mid=elapsed+d/2
        w=1+(mid-0.5)/2
        elapsed+=d
        total=high=spread=keep=forbidden=err=dc=drift=0.0
        for mode,(q,dx,dy,nx,ny,sign) in enumerate(fix):
            raw=[0.0]*6
            for r in range(3):
                l=1-r
                if q==0:
                    a,b=0.125,-0.125
                elif q==1:
                    a=w*dx+sign*(l*dx/4+nx/2)
                    b=w*dy+sign*(l*dy/4+ny/2)
                else:
                    a=sign*(dx+(1+l)*nx)/q
                    b=sign*(dy+(1+l)*ny)/q
                raw[2*r],raw[2*r+1]=a,b
            f=raw.copy()
            if comb:
                for c in range(2):
                    h=(raw[c]+raw[2+c])*0.5
                    f[c],f[2+c],f[4+c]=h,raw[4+c],h
            if honey:
                for c in range(2):
                    mean=(f[c]+f[2+c]+f[4+c])/3
                    for r in range(3):
                        u=2*r+c
                        f[u]=0.25*f[u]+0.75*mean
            if q:
                if hodge:
                    hx,hy=(nx,ny) if arm=="wrong_hodge" else (dx,dy)
                    for r in range(3):
                        u=2*r
                        dot=(hx*f[u]+hy*f[u+1])/q
                        f[u],f[u+1]=hx*dot,hy*dot
                if gain_on:
                    g=1/(1+nu*(q if power==1 else q*q))
                    for u in range(6):
                        f[u]*=g
            start=mode*6
            for u in range(6):
                old=x[start+u]
                target=old+2*d*f[u]
                val=old+0.5*(target-old)
                if q==0:
                    drift+=val*val
                    if project:
                        val=0.0
                x[start+u]=val
            v=x[start:start+6]
            at=k*B_STRIDE+mode*B_FIELDS
            out[at:at+B_FIELDS]=raw+f+v
            weight=1.0 if q==0 else 0.5
            mx=(v[0]+v[2]+v[4])/3
            my=(v[1]+v[3]+v[5])/3
            for r in range(3):
                a,b=v[2*r:2*r+2]
                e=weight*(a*a+b*b)
                total+=e
                if q>=64:
                    high+=e
                if q==0:
                    dc+=e
                else:
                    dot=(nx*a+ny*b)
                    forbidden+=weight*dot*dot/q
                ea=a-(dx if q==1 else 0)
                eb=b-(dy if q==1 else 0)
                err+=weight*(ea*ea+eb*eb)
                spread+=weight*((a-mx)*(a-mx)+(b-my)*(b-my))
            if q==1:
                keep+=0.5*(mx*mx+my*my)
        out[(k+1)*B_STRIDE-8:(k+1)*B_STRIDE]=[total,high,spread,keep,forbidden,err,dc,drift]

def score_b2(out):
    total,high,spread,keep,forbidden,err,dc,drift=out[-8:]
    return dict(total=total,high=high,spread=spread,keep=keep,forbidden=forbidden/total if total else 0.0,
                err=err/3,dc=dc,dc_max=max(out[(k+1)*B_STRIDE-2] for k in range(16)),
                drift=max(out[(k+1)*B_STRIDE-1] for k in range(16)),proposals=16*M*3)

def p1(k,ranked):
    l=[0]*3
    timer=[0]*3
    changes=0
    for _ in range(k):
        nxt=l.copy()
        for i in range(3):
            p=(i+2)%3
            z=1-2*l[p]
            if l[i]:
                if z<0 and (not ranked or p<i):
                    nxt[i]=0
                timer[i]=0
            else:
                timer[i]=timer[i]+1 if z>0 else 0
                if timer[i]==2:
                    nxt[i]=1
                    timer[i]=0
        changes+=sum(a!=b for a,b in zip(l,nxt))
        l=nxt
    return [changes,*l]

"""Exact rational fixtures, independent of numeric scan timing."""
from fractions import Fraction as Q

def witnesses():
    result={}
    def emit(name,*values):
        result[name]=[f"{Q(v).numerator}/{Q(v).denominator}" for v in values]
    def dot(a,b): return sum(x*y for x,y in zip(a,b))
    def mv(a,x): return tuple(dot(row,x) for row in a)
    def trans(a): return tuple(zip(*a))
    def prod(a,b): return tuple(tuple(dot(row,col) for col in trans(b)) for row in a)
    def sub(a,b): return tuple(tuple(x-y for x,y in zip(ar,br)) for ar,br in zip(a,b))
    def scale(s,a): return tuple(tuple(s*x for x in row) for row in a)
    def det(a): return a[0][0]*a[1][1]-a[0][1]*a[1][0]
    def energy(a): return dot(a,a)
    I=((1,0),(0,1))
    def step(j,h): return sub(I,scale(-h,j))
    J=((-1,5),(0,-1))
    S=((-1,Q(5,2)),(Q(5,2),-1))
    Jr=((-3,Q(5,2)),(Q(5,2),-3))
    e1,e2,ones,odd=(1,0),(0,1),(1,1),(1,-1)
    sr=step(Jr,Q(1,4))
    emit("symmetrization",energy(mv(step(J,Q(1,2)),e2)),energy(mv(step(S,Q(1,2)),e2)),
         energy(mv(step(S,Q(1,2)),ones))/Q(energy(ones)),
         mv(sr,ones)[0],mv(sr,odd)[0],mv(step(Jr,Q(1,2)),odd)[0])
    a=((Q(1,2),2),(0,Q(1,2)))
    ab=prod(a,trans(a))
    emit("stable_factors",a[0][0],a[1][1],*mv(ab,ones),det(ab))
    def gain(nu,q,p): return 1/(1+nu*q**p)
    emit("spectral",gain(Q(1,2),1,1)/gain(Q(1,2),16,1),gain(Q(1,2),1,2)/gain(Q(1,2),16,2),
         gain(Q(1,2),1,2)**2,gain(Q(1,32),1,2)/gain(Q(1,32),64,2))
    A=((1,0),(-1,1))
    b=(Q(1,2),0)
    rhs=(0,1)
    determinant=det(A)
    y=(Q(rhs[0]*A[1][1]-rhs[1]*A[0][1],determinant),Q(A[0][0]*rhs[1]-A[1][0]*rhs[0],determinant))
    mu=(y[0]-b[0]+y[1]-b[1],y[1]-b[1])
    stat=mv(trans(A),mu)
    gap=rhs[1]-dot(A[1],b)
    seq=tuple(b[i]+A[1][i]*gap/2 for i in range(2))
    emit("kkt",*y,*mu,stat[0]-(y[0]-b[0]),stat[1]-(y[1]-b[1]),
         dot(A[0],y)-rhs[0],dot(A[1],y)-rhs[1],*seq)
    emit("farkas",*mv(trans(((1,0),(-1,0))),ones),dot(ones,rhs))
    x1=(1-Q(0)/2).__floor__()
    x2=(1-Q(x1)/2).__floor__()
    stuck=(1+Q(1)/2).__floor__()
    emit("floor",x1,x2,stuck,1+Q(stuck)/2-stuck,1-Q(2,3)/2-Q(2,3))
    c=((Q(3,4),Q(1,4)),(Q(1,4),Q(3,4)))
    emit("alias",mv(c,odd)[0],mv(c,odd)[0]+odd[0])
    shared=sub(I,I)
    independent=sub(I,((0,0),(0,0)))
    emit("verifier",det(shared),energy(mv(shared,e1)),det(independent),energy(mv(independent,e1)))
    pencil=((-1,Q(1,2)),(Q(1,2),-1))
    cut=-dot(odd,mv(pencil,odd))/energy(odd)
    atcut=sub(scale(cut,I),scale(-1,pencil))
    atone=sub(I,scale(-1,pencil))
    emit("lakatos",cut,atcut[0][0],det(atcut),atone[0][0],atone[1][1],dot(odd,mv(atone,odd)))
    B=((Q(3,4),Q(1,8)),(0,Q(3,4)))
    P=((Q(16,7),Q(24,49)),(Q(24,49),Q(884,343)))
    M=((1,0),(0,4))
    def gram(metric): return prod(prod(trans(B),metric),B)
    residual=sub(sub(P,gram(P)),I)
    pn=sub(scale(Q(16,25),P),gram(P))
    mn=sub(scale(Q(16,25),M),gram(M))
    en=sub(scale(Q(16,25),I),gram(I))
    pe=sub(scale(Q(4,5),P),gram(P))
    emit("lyapunov",*residual[0],*residual[1],pe[0][0],det(pe),det(pn),mn[0][0],det(mn),det(en))
    D=((1,0),(0,Q(1,2)))
    G=((Q(1,2),Q(1,2)),(Q(1,2),Q(1,2)))
    comm=sub(prod(J,D),prod(D,J))
    emit("anisotropy",comm[0][1],*mv(prod(G,D),e1),*mv(prod(D,G),e1))
    ge=mv(G,e1)
    emit("metric",dot(ge,mv(M,ge)),energy((1,1)),Q(9,10)*(1+Q(3,20)))
    emit("oblique_comb",energy(mv(((1,0),(1,0)),e1)),Q(9,8)**2,2**2)
    emit("honey_before_constraint",Q(1,4)*e2[1])
    diagblind=((0,Q(1,2)),(Q(1,2),0))
    emit("diagonal_blind",diagblind[0][0],diagblind[1][1],dot(odd,mv(diagblind,odd)))
    return result


def science():
    results={"A":{},"B1":{},"B2":{},"controls":{"p1_12":p1(12,False),"p1_24":p1(24,False),
                                                "p1_ranked":p1(24,True),"witnesses":witnesses()}}
    times={"A":[0.0]*len(ARMS_A),"B1":[0.0]*len(ARMS_B1),"B2":[0.0]*len(ARMS_B2),"shadow":0.0}
    for suite,typ in (("A","i"),("B1","d"),("B2","d")):
        with (ROOT/f"pyref_{suite}.bin").open("wb") as f:
            def save(key,out,metrics):
                metrics["offset"]=f.tell()
                metrics["length"]=len(out)
                array.array(typ,out).tofile(f)
                results[suite][key]=metrics
            if suite=="A":
                for n in (64,128,256):
                    for s in range(32):
                        fix,truth=fixture_a(n,s)
                        full=None
                        for arm in ARMS_A:
                            out=[0]*(24*astride(n))
                            start=time.perf_counter_ns()
                            ret=scan_a(fix,arm,out,full)
                            times["A"][ARMS_A.index(arm)]+=(time.perf_counter_ns()-start)/1e6
                            if arm=="full":
                                full=out
                            score=score_a(fix,truth,arm,out,ret)
                            save(f"{n}/{s}/{arm}",out[:ret[0]*astride(n)],score)
            elif suite=="B1":
                for arm in ARMS_B1:
                    out=[0.0]*115
                    start=time.perf_counter_ns()
                    scan_b1(arm,out)
                    times["B1"][ARMS_B1.index(arm)]+=(time.perf_counter_ns()-start)/1e6
                    save(arm,out,score_b1(out))
            else:
                for s in range(32):
                    for task in range(2):
                        fix=fixture_b2(s,task)
                        for arm in ARMS_B2:
                            out=[0.0]*(16*B_STRIDE)
                            start=time.perf_counter_ns()
                            scan_b2(fix,arm,out)
                            times["B2"][ARMS_B2.index(arm)]+=(time.perf_counter_ns()-start)/1e6
                            save(f"{s}/{task}/{arm}",out,score_b2(out))
    results["shadow"]={}
    for s in range(32):
        for task in range(2):
            fix=fixture_b2(s,task)
            sums=[]
            for arm in ARMS_B2[:3]:
                out=[0.0]*(16*B_STRIDE)
                start=time.perf_counter_ns()
                scan_b2(fix,arm,out)
                times["shadow"]+=(time.perf_counter_ns()-start)/1e6
                checksum=0.0
                for value in out:
                    checksum+=value
                sums.append(checksum)
            results["shadow"][f"{s}/{task}"]=sums
    (ROOT/"pyref_ablation_times.json").write_text(json.dumps(times,sort_keys=True)+"\n")
    (ROOT/"pyref_results.json").write_text(json.dumps(results,sort_keys=True,indent=2,allow_nan=False)+"\n")

def bench():
    cases_a=[fixture_a(n,s)[0] for n in (64,128,256) for s in range(32)]
    cases_b=[fixture_b2(s,t) for s in range(32) for t in range(2)]
    traces_a=[[0]*(24*astride(f[0])) for f in cases_a]
    traces_b1=[[0.0]*115 for _ in range(4096)]
    initial_b1=[(0.0,1.0)]*4096
    traces_b2=[[0.0]*(16*B_STRIDE) for _ in cases_b]
    print("ready",flush=True)
    for line in sys.stdin:
        suite, repeats=line.split()
        repeats=int(repeats)
        start=time.perf_counter_ns()
        for _ in range(repeats):
            if suite=="A":
                for f,out in zip(cases_a,traces_a):
                    scan_a(f,"full",out)
            elif suite=="B1":
                for out,(x,y) in zip(traces_b1,initial_b1):
                    scan_b1("full",out,x,y)
            else:
                for f,out in zip(cases_b,traces_b2):
                    scan_b2(f,"full",out)
        elapsed=(time.perf_counter_ns()-start)/1e6
        traces={"A":traces_a,"B1":traces_b1,"B2":traces_b2}[suite]
        # Consume all observable states outside timing.
        checksum=0.0
        for t in traces:
            for v in t:
                checksum+=v
        print(f"{elapsed:.17g} {checksum:.17g}",flush=True)

if __name__=="__main__":
    if sys.argv[1:]==["--bench"]:
        bench()
    else:
        science()
