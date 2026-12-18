"""Reproduce Fig. 2C and trace the individual and planetary albedos separately."""
import argparse
from pathlib import Path
import numpy as np
from bounds import sw,starting,treatment,edges
from replay import ARCHIVE,evaluate,run,SEEDS,digest

CONDITIONS=((.63,"clip"),(.63,"reflect"),(.504,"clip"),(.504,"reflect"),(.567,"clip"),(.441,"clip"))


def trace(seed,amp,mode):
    a,levels,rng=starting(seed,"gradual",amplitude=amp)
    rule=treatment(mode,0,1)
    records=[np.histogram(a,100,(0,1))[0]]
    times=[]
    summaries=[]
    for part,light,stream in (("initial",levels,0),("constant",np.full(sw.LENGTH,sw.L0),202),
                             ("restore",levels,203)):
        if stream: rng=np.random.default_rng([288,seed,stream])
        missed=0
        for j,L in enumerate(light):
            if seed==7 and part=="initial":
                times.append((j,L,a.mean(),(a==1.).sum(),(a>=.99).sum(),(a==0.).sum()))
            if rule(a,L,rng,True) is None:
                missed+=1
                break
            if (j+1)%sw.PERIOD==0:
                records.append(np.histogram(a,100,(0,1))[0])
        summaries.append(dict(seed=seed,amplitude=amp,mode=mode,part=part,strict=int(not missed),
                         step=j+1,sha256=digest(a),
                         **{k:(None if missed else v) for k,v in {**edges(a,0.,1.),**evaluate(a,seed)}.items()}))
        if missed:break
    return np.array(records),np.asarray(times),summaries


def grid(job):
    return trace(*job)[2]


def images(dest):
    arrays={}
    z=np.load(ARCHIVE/"trajectories.npz")
    series=np.concatenate([z["gradual_7_initial"],z["gradual_7_constant"][1:],z["gradual_7_restore"][1:]])
    for a,m in CONDITIONS:
        profiles,path,rows=trace(7,a,m)
        print(a,m,profiles.shape,[(r["part"],r["at_high"],r["rapid"],r["strict"]) for r in rows],flush=True)
        if a==.63 and m=="clip":
            np.testing.assert_array_equal(series,profiles)
            assert len(series)==213 and rows[0]["top_bin"]==819 and rows[0]["at_high"]==349
        key=f"{round(a*1000)}_{m}"
        arrays[key]=profiles.astype(np.uint16)
        arrays[key+"_path"]=path
    np.savez_compressed(dest,**arrays)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",choices=("images","recovery"))
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    if args.destination.exists():raise FileExistsError(args.destination)
    if args.study=="images":images(args.destination)
    else:
        jobs=[(s,a,m) for a,m in CONDITIONS[:4] for s in SEEDS]
        run(grid,jobs,args.destination,args.workers,20)
