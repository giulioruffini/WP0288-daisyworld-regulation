"""Separate phase at the assay from acquisition under periodic or noisy light."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from replay import sw,run,evaluate,digest,STEPS


def alignment(seed):
    out=[]
    t=np.arange(STEPS)
    for site,phase in (("rising",0.),("spread",(seed-107+.5)/100)):
        head=STEPS-round(sw.PERIOD*phase) if phase else STEPS-sw.PERIOD
        for noisy in (0,1):
            rng=np.random.default_rng(seed)
            rng.normal(sw.OPT,.02,sw.N)
            eta=sw.weather(rng.normal(0,1,STEPS),None)
            levels=(sw.L0+sw.AMP*np.sin(2*np.pi*t/sw.PERIOD+phase*2*np.pi))*(1+noisy*eta)
            a=np.full(sw.N,sw.OPT)
            for i,L in enumerate(levels):
                sw.update(a,L,rng,True)
                if i+1==head: pre=evaluate(a,seed)
            end=evaluate(a,seed)
            out.append(dict(seed=seed,setting=site,noisy=noisy,phase=phase,head=head,
                            sha256=digest(a),**end,**{"early_"+k:v for k,v in pre.items()}))
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    run(alignment,range(107,207),args.destination,args.workers)
