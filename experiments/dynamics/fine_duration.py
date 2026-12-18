"""Additional duration controls at the original training amplitude."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from switch_period import seeds, get_start, experiment, LONG
from aggregate import read, write, summarize, DATA
from fine import waveform


def trial(job):
    task,gradual=job
    prior,_,_,_,m,p,end=task
    return experiment(task,signal=waveform(prior,p,m,gradual,0,end))


def run(stage,folder,workers,ramps=False):
    folder.mkdir(exist_ok=True,parents=True)
    records=[]
    with ProcessPoolExecutor(workers) as pool:
        cases=[(60,25,0),(60,25,1),(30,25,1)] if ramps else [(30,26,0),(30,25,0),(60,30,0)]
        for prior,p,gradual in cases:
            check=read(stage/f"fine{prior}_p{p:02d}_g{gradual}_s0.csv")
            initial=list(pool.map(get_start,[(prior,s) for s in sorted(seeds(prior))]))
            jobs=[(prior,s,a,c,630,p,LONG) for s,a,c in initial]
            assert len(jobs)==len(check)
            before=len(records)
            paired=[(job,gradual) for job in jobs]
            for compare,(short,long) in zip(check,pool.map(trial,paired)):
                assert all(str(short.get(k,""))==v for k,v in compare.items()
                           if k not in ("gradual","quarters"))
                records.append(dict(gradual=gradual,**long) if ramps else long)
            part=records[before:]
            print(prior,p,gradual,*[sum(r[k] for r in part) for k in
                           ("survived","uninterrupted","sustained","final_split")],flush=True)
    name="ramp_duration.csv.gz" if ramps else "duration.csv.gz"
    label="ramps.csv" if ramps else "longer.csv"
    write(folder/name,records)
    write(folder/label,summarize(read(folder/name),("gradual",) if ramps else ()))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",type=Path)
    ap.add_argument("--out",type=Path,default=DATA)
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--ramps",action="store_true")
    args=ap.parse_args()
    run(args.stage,args.out,args.workers,args.ramps)
