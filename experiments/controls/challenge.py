"""Replay the binary light record after changing only the acquisition conditions."""
from pathlib import Path
import argparse
import numpy as np
from bounds import treatment,starting,sw,SEEDS
from replay import run,digest,evaluate
from binary import LOW,HIGH,BLOCK,M,classes,decode,words,BAND

BITS=words("words.csv")


def probe(a,seed,rule,stats):
    x=a.copy()
    rng=np.random.default_rng([20261216,seed,1])
    for j in range(BLOCK):
        if rule(x,sw.L0,rng,True) is None:
            stats["status"]="preparation"
            stats["block_step"]=j
            return
    rng=np.random.default_rng([20261216,seed,2])
    bits=BITS[seed]
    light=np.repeat(np.where(bits,HIGH,LOW),BLOCK)
    A=np.empty(M*BLOCK)
    temp=np.empty(M*BLOCK)
    for i,L in enumerate(light):
        A[i]=x.mean()
        y=rule(x,L,rng,True)
        if y is None:
            stats["status"]="sequence"
            stats["block_step"]=i
            return
        temp[i]=y
    A=A.reshape(M,BLOCK)
    temp=temp.reshape(M,BLOCK)
    cls=classes(temp)
    hit=cls==1
    stats.update(status="complete",block_step=M*BLOCK,hits=int(hit.sum()),
                 end=int(hit[:,-1].sum()),initial_hits=int(hit[:,0].sum()),
                 bad_sign=int(np.count_nonzero((A[:,-1]>sw.OPT)!=bits)),
                 class_errors=int(np.count_nonzero(decode(cls[:,0],bits[0])!=bits)),
                 max_error=float(abs(temp[:,-1]-sw.TOPT).max()),
                 min_gap=float(((2*bits-1)*(A[:,-1]-sw.OPT)).min()))


def trial(job):
    seed,amp,mode,lo,hi,h=job
    a,levels,rng=starting(seed,h,amplitude=amp)
    rule=treatment(mode,lo,hi)
    r=dict(seed=seed,amplitude=amp,mode=mode,lo=lo,hi=hi,history=h)
    missed=0
    for level in levels:
        if rule(a,level,rng,True) is None: missed+=1
    r.update(missed=missed,sha256=digest(a),**evaluate(a,seed))
    r.update(status="interrupted",block_step=None,hits=None,end=None,initial_hits=None,
             bad_sign=None,class_errors=None,max_error=None,min_gap=None)
    if not missed:probe(a,seed,rule,r)
    return [r]


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    variants=[(a,m,lo,hi,"gradual") for a in (.504,.63)
              for m in ("clip","reflect") for lo,hi in ((0.,1.),(.1,.9))]
    variants.extend([(a,"clip",0.,1.,"gradual") for a in (.441,.567)])
    variants.extend([(.504,"clip",0.,1.,h) for h in ("late","full")])
    run(trial,[(s,*v) for v in variants for s in SEEDS],args.destination,args.workers,40)
