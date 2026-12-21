#!/usr/bin/env python3
"""Reproduce paired timings, empirical roofline, and three scientific trace runs."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
SUITES=("A","B1","B2")

def write_json(name,obj):
    (ROOT/name).write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def stats(samples,repeats,checksum):
    ordered=sorted(samples)
    q1,_,q3=statistics.quantiles(samples,n=4,method="inclusive")
    return dict(samples_ms=samples,median_ms=statistics.median(samples),q1_ms=q1,q3_ms=q3,
                p95_ms=ordered[math.ceil(0.95*len(ordered))-1],repeats=repeats,checksum=checksum)

class Server:
    def __init__(self,cmd,threads,log):
        env=os.environ.copy()
        env.update(OMP_NUM_THREADS=str(threads),OMP_PLACES="cores",OMP_PROC_BIND="close",
                   OMP_DYNAMIC="false",OMP_WAIT_POLICY="PASSIVE",TMPDIR=str(ROOT))
        self.log=(ROOT/log).open("w")
        self.proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   stderr=self.log,text=True,bufsize=1)
        ready=self.proc.stdout.readline().strip()
        if not ready.startswith("ready"):
            raise RuntimeError(f"server failed: {cmd} {ready}")
        self.ready=ready
        self.checksum={}
    def sample(self,suite,repeats,roof=False):
        command=f"{suite} {repeats}"+(" 0.999999 0.000001" if roof else "")
        self.proc.stdin.write(command+"\n")
        self.proc.stdin.flush()
        line=self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"server terminated: {command}")
        elapsed,checksum=map(float,line.split())
        if suite in self.checksum and self.checksum[suite]!=checksum:
            raise RuntimeError(f"unstable benchmark checksum {suite}: {checksum}")
        self.checksum[suite]=checksum
        return elapsed/repeats
    def setup(self,suite,roof=False):
        for _ in range(3):
            self.sample(suite,1,roof)
        repeats=1
        while self.sample(suite,repeats,roof)*repeats<100:
            repeats*=2
        return repeats
    def close(self):
        self.proc.stdin.close()
        if self.proc.wait()!=0:
            raise RuntimeError("benchmark worker failed")
        self.log.close()

def topology():
    allowed=sorted(os.sched_getaffinity(0))
    seen=set()
    cores=[]
    for cpu in allowed:
        path=Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        ident=((path/"physical_package_id").read_text(),(path/"core_id").read_text())
        if ident not in seen:
            seen.add(ident)
            cores.append(cpu)
    return allowed,cores

def timing():
    allowed,cores=topology()
    os.sched_setaffinity(0,cores)
    n=len(cores)
    env=dict(allowed_cpus=allowed,pinned_cpus=cores,physical_cores=n,
             compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
             interpreter=sys.version.splitlines()[0],hardware=subprocess.check_output(["lscpu"],text=True),
             cache=json.loads(subprocess.check_output(["./dssc_stage1","--footprint"],text=True,cwd=ROOT)),
             omp=dict(OMP_PLACES="cores",OMP_PROC_BIND="close",OMP_DYNAMIC="false",OMP_WAIT_POLICY="PASSIVE"),
             background_processes=subprocess.check_output(["ps","-eo","pid,comm,pcpu","--sort=-pcpu"],text=True).splitlines()[:12])
    result={"environment":env,"suites":{},"roofline":{}}
    cmd=["./dssc_stage1","--bench"]
    py=Server([sys.executable,"-I","-B","dssc_stage1_pyref.py","--bench"],1,"pyref_bench.log")
    cpp=Server(cmd,n,"cpp20_bench.log")
    serial=Server(cmd,1,"cpp20_serial.log")
    if cpp.ready!=f"ready {n}" or serial.ready!="ready 1":
        raise RuntimeError(f"unexpected thread counts {cpp.ready}, {serial.ready}")
    try:
        for suite in SUITES:
            print("calibrating",suite,flush=True)
            servers={"python":py,"cpp_parallel":cpp,"cpp_serial":serial}
            repeats={k:s.setup(suite) for k,s in servers.items()}
            samples={k:[] for k in servers}
            for i in range(11):
                order=("python","cpp_parallel") if i%2==0 else ("cpp_parallel","python")
                for k in (*order,"cpp_serial"):
                    samples[k].append(servers[k].sample(suite,repeats[k]))
                print(suite,i+1,{k:round(v[-1],4) for k,v in samples.items()},flush=True)
            info={k:stats(samples[k],repeats[k],s.checksum[suite]) for k,s in servers.items()}
            if len({s.checksum[suite] for s in servers.values()})!=1:
                raise RuntimeError(f"benchmark checksum mismatch for {suite}: {info}")
            info["speedup"]=info["python"]["median_ms"]/info["cpp_parallel"]["median_ms"]
            info["serial_speedup"]=info["python"]["median_ms"]/info["cpp_serial"]["median_ms"]
            result["suites"][suite]=info
            write_json("benchmark.json",result)
    finally:
        for s in (py,cpp,serial): s.close()
    for threads in (1,n):
        roof=Server(["./dssc_stage1","--roof"],threads,f"roof_{threads}.log")
        try:
            row={}
            for kind in ("W","F"):
                repeats=roof.setup(kind,True)
                samples=[roof.sample(kind,repeats,True) for _ in range(11)]
                item=stats(samples,repeats,roof.checksum[kind])
                work=16*(1<<24) if kind=="W" else threads*8*2*(1<<22)
                item["work"]=work
                item["rate_per_s"]=work/(item["median_ms"]/1000)
                row[kind]=item
                print("roof",threads,kind,item["rate_per_s"],flush=True)
            result["roofline"][str(threads)]=row
            write_json("benchmark.json",result)
        finally:
            roof.close()
    os.sched_setaffinity(0,allowed)

def science():
    manifest={}
    for name,cmd in (("cpp20",["./dssc_stage1"]),("pyref",[sys.executable,"-I","-B","dssc_stage1_pyref.py"])):
        hashes=[]
        for run in range(3):
            print("science",name,run+1,flush=True)
            with (ROOT/f"{name}_science_{run+1}.log").open("w") as log:
                subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,
                               env={**os.environ,"TMPDIR":str(ROOT)})
            paths=[ROOT/f"{name}_results.json"]+[ROOT/f"{name}_{s}.bin" for s in SUITES]
            hashes.append({p.name:digest(p) for p in paths})
            manifest[name]=hashes
            write_json("science_repeatability.json",manifest)
        if not hashes[0]==hashes[1]==hashes[2]:
            raise RuntimeError(f"nonrepeatable traces for {name}")

if __name__=="__main__":
    if sys.argv[1:]!=["--science"]:
        timing()
    if sys.argv[1:]!=["--timing"]:
        science()
