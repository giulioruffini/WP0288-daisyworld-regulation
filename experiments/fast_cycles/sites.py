"""Independent Poisson simulation of the variable-cover recruitment model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from residual import TEMP,HERE,V,I,F,write,N,L0,S,SIG,TOPT,ct,subprocess,distribution
from scipy.ndimage import gaussian_filter1d
lib=Path(TEMP.name)/"sites.so"
subprocess.run(["c++","-std=c++17","-fPIC","-shared","-O3","-ffp-contract=off",
                str(HERE/"sites.cpp"),"-o",str(lib)],check=True)
evolve=ct.CDLL(str(lib)).population
evolve.argtypes=[I,F,F,F,V,V,V]
evolve.restype=I

def run(job):
    m,h,seed=job
    u0=1-.30*(1-h)
    def patch(x):
        A=.5+u0*(x-.5)
        return (S*L0*(1.-A)/SIG)**.25+20.*(A-x)
    founder=brentq(lambda x:patch(x)-TOPT,.50,.99)
    solar=np.zeros((46*40+1,2))
    snapshots=np.zeros((41,N))
    info=np.empty(5)
    n=evolve(seed,m,h,founder,solar,snapshots,info)
    assert n>=0 and np.all(solar>=0.) and np.max(solar)<=1.
    occupied=snapshots>=0.
    assert n==occupied[-1].sum() and np.allclose(occupied.mean(axis=1),solar[-41:,0])
    assert np.abs(np.where(occupied,snapshots,.5).mean(axis=1)-solar[-41:,1]).max()<1.e-10
    late=solar[28*40:-1]
    row=dict(seed=seed,amp=m,h=h,minimum=info[0]/N,skipped=int(info[1]),direct=int(info[2]),
             opened=int(info[3]),births=int(info[4]),survived=int(n>0),final=n/N,cover=late[:,0].mean())
    nsplit=strength=final=rms=passive=std=left=right=None
    if n:
        pops=[a[a>=0.] for a in snapshots]
        depths=[distribution(a)[0] for a in pops]
        nsplit=sum(d>.35 for d in depths[:-1])
        final=int(depths[-1]>.35)
        strength=np.median(depths[:-1])
        std=np.mean([a.std() for a in pops[:-1]])
        left=min(len(a[a<.5])/len(a) for a in pops[:-1])
        right=min(len(a[a>=.5])/len(a) for a in pops[:-1])
        A=late[:,1]
        L=L0+m*np.sin(2*np.pi*np.arange(len(A))/40)
        def error(a):
            return np.sqrt(np.mean(((S*L*(1.-a)/SIG)**.25-TOPT)**2))
        rms=error(A);passive=error(A.mean())
    row.update(n_split=nsplit,depth=strength,end_split=final,sd=std,rmse=rms,fixed=passive,min_dark=left,min_light=right)
    return row,solar,snapshots

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    records=[]; examples={}
    with ThreadPoolExecutor(5) as pool:
        for amp in (.36,.63):
            for h in (0.,.5,1.):
                out=list(pool.map(run,[(amp,h,seed) for seed in range(1,41)]))
                block=[r for r,z,s in out]
                valid=[r for r in block if r["survived"]]
                print(amp,h,len(valid),sum(r['n_split']==40 for r in valid),
                      sum(r['end_split'] for r in valid),
                      *[round(np.median([r[k] for r in valid]),4) if valid else "-" for k in
                        ["n_split","cover","rmse","fixed","minimum","sd"]],flush=True)
                name="a%d_h%d"%(round(amp*100),round(h*10))
                examples[name+"_time"]=out[0][1]
                examples[name+"_hist"]=np.array([[np.histogram(x[x>=0],bins=50,range=(0,1))[0] for x in s] for _,z,s in out])
                records.extend(block)
                write(folder,"sites",records)
    np.savez_compressed(folder/"sites_profiles.npz",**examples)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
