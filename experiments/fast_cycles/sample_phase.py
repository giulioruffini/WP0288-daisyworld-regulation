"""Does the four-update result depend on when the sine is sampled?"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import csv
import argparse
from below_eight import simulate,SEEDS,MUT
from switch import K,TOPT,L0,S,SIG,Q,OPT,distribution

def run(job):
    p,amp,angle,seed=job
    rng=np.random.default_rng(seed)
    n=6000; steps=8000
    a=np.clip(rng.normal(OPT,.02,n),0,1)
    t=np.arange(steps)
    L=L0+amp*np.minimum(1.,t/3600)*np.sin(2*np.pi*t/p+angle)
    scores=[]
    for j,x in enumerate(L):
        A=a.mean()
        T=(S*x*(1.-A)/SIG)**.25
        w=np.maximum(0.,1.-K*(T+Q*(A-a)-TOPT)**2)
        if w.sum()<1.e-9: return None
        target=rng.choice(n,n//10,replace=False)
        parent=rng.choice(n,n//10,p=w/w.sum())
        a[target]=np.clip(a[parent]+rng.normal(0,MUT,n//10),0.,1.)
        if j>steps-4*p: scores.append(distribution(a)[0])
    return np.mean(scores)

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=3) as pool, (folder/"sample_phase.csv").open("w") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow(["period","amplitude","angle","seed","lost","split","depth"])
        for amp in [.25,.304,.357]:
            for angle in [0.,np.pi/4]:
                scores=list(pool.map(run,[(4,amp,angle,j) for j in range(SEEDS)]))
                for j,v in enumerate(scores):
                    out.writerow([4,amp,angle,j,int(v is None),int(v is not None and v>.35),v])
                f.flush()
                print(amp,angle,sum(v is not None and v>.35 for v in scores),scores.count(None),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
