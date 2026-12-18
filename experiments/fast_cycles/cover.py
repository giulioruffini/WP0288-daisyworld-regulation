"""Variable cover, fixed mortality and mutation at birth. No seeding."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from residual import TEMP,HERE,V,I,F,write,N,L0,S,SIG,TOPT,ct,subprocess
from seasonal import grid,stats
lib=Path(TEMP.name)/"cover.so"
subprocess.run(["c++","-std=c++17","-fPIC","-shared","-O3","-ffp-contract=off",
                str(HERE/"cover.cpp"),"-o",str(lib)],check=True)
advance=ct.CDLL(str(lib)).cover
advance.argtypes=[I,V,V,I,V,F,F,I,I,V,V]
advance.restype=I
gamma=.30
def startshade():
    def patch(a):
        A=.5*gamma+(1.-gamma)*a
        return (S*L0*(1.-A)/SIG)**.25+20.*(A-a)
    return brentq(lambda a:patch(a)-TOPT,.50,.99)

def run(job):
    cells,h,life,amp=job
    period=life/gamma
    steps=40*max(8,int(np.ceil(period/(40*h))))
    a,kernel,width=grid(cells)
    x=startshade()*cells
    i=int(x); y=np.zeros_like(a);y[i:i+2]=(1.-gamma)*np.array([i+1-x,x-i])
    v=np.zeros((40,len(a)))
    u=np.zeros(steps*46)
    assert advance(len(a),a,y,width,kernel,period,amp,steps,46,v,u)==0
    assert np.min(v)>=0 and np.min(u)>=0 and np.max(u)<=1.
    end=v.sum(axis=1)
    raw=dict(cells=cells,dt=period/steps,life=life,amp=amp,minimum=u.min(),
             late_min=end.min(),late_max=end.max(),final=y.sum(),under_site=int(u.min()<1/N))
    split=spread=meanlight=None
    if end.min()>1.e-12:
        s=[stats(a,r/r.sum()) for r in v]
        split=sum(t['split'] for t in s)
        spread=np.mean([t['sd'] for t in s])
        meanlight=np.mean([t['light'] for t in s])
    return dict(raw,n_split=split,mean_sd=spread,light=meanlight),v

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(cells,h,life,amp) for cells,h in [(100,.1),(200,.05),(400,.025)]
          for life in [1,3,10,30,100] for amp in [.15,.27,.36,.45,.54,.63]]
    out=[];profiles={}
    print(startshade())
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j,(r,v) in zip(jobs,pool.map(run,jobs)):
            out.append(r)
            if j[0]==200:
                profiles["p%d_a%d"%(j[2],round(100*j[3]))]=v
            if len(out)%6==0:
                write(folder,'cover',out)
                print(j[0],j[2],[(r["amp"],"%.3g"%r["minimum"],r["n_split"]) for r in out[-6:]],flush=True)
    np.savez_compressed(folder/'cover_profiles.npz',**profiles)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
