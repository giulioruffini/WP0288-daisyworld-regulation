"""Paired repeat at full amplitude from the first update with new seeds and phases."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from replay import run,sw,simulate,STEPS


def repeat(seed):
    a=np.full(sw.N,sw.OPT)
    t=np.arange(STEPS)
    out=[]
    for site,phase in (("rising",0.),("spread",(seed-107+.5)/100)):
        for noisy in (0,1):
            rng=np.random.default_rng(seed)
            rng.normal(sw.OPT,.02,sw.N)
            eta=sw.weather(rng.normal(0,1,STEPS),None)
            light=(sw.L0+sw.AMP*np.sin(2*np.pi*t/sw.PERIOD+phase*2*np.pi))*(1+noisy*eta)
            r=simulate(a.copy(),light,rng,seed,period=30,checkpoints=(420,840))
            out.append(dict(seed=seed,setting=site,phase=phase,noisy=noisy,**r))
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    run(repeat,range(107,207),args.destination,args.workers)
