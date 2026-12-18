"""Vary exposure and return amplitudes independently after a period at mean light."""
from pathlib import Path
import argparse
import numpy as np
from replay import sw, LAST, SEEDS, run, starting, evaluate, digest
from rechallenge import challenge

TIMES=(0,120,240,480,600,900,1200,1800,3600)
EXPOSURES=(.504,.63)

def one(seed):
    out=[]
    tests={a:starting(seed,"gradual",amplitude=a)[1][-LAST:] for a in EXPOSURES}
    for exposure in EXPOSURES:
        a,seq,rng=starting(seed,"gradual",amplitude=exposure)
        for level in seq:
            if sw.update(a,level,rng,True) is None:
                break
        else:
            wait=np.random.default_rng([288,seed,202])
            for t in range(TIMES[-1]+1):
                if t:
                    assert sw.update(a,sw.L0,wait,True) is not None
                if t not in TIMES:continue
                occ=evaluate(a,seed)
                for target,levels in tests.items():
                    n=challenge(a,seed,levels)
                    out.append(dict(seed=seed,exposure=exposure,amplitude=target,updates=t,
                          sha256=digest(a),steps=n,one_cycle=int(n>=sw.PERIOD),complete=int(n==LAST),**occ))
    return out

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    run(one,SEEDS,args.destination,args.workers,8)
