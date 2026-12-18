"""Vary the actual duration of a complete forcing cycle in the deterministic density model."""
import sys
import argparse
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from residual import QDIR,write
from seasonal import prepare,stats,EVOLVE,CUTOFF,L0,TOPT

def integrate(x,period,cycles,n,levels):
    a,y,kernel,width=x
    z=np.empty((n,5))
    track=np.empty((cycles,3))
    end=np.empty_like(y)
    assert levels.shape==(2*n,) and levels.flags.c_contiguous
    lost=EVOLVE(len(a),a,y,width,kernel,CUTOFF,period,0.,0.,cycles,n,end,z,track,levels.ctypes.data)
    assert lost>=0 and np.isfinite(z).all() and abs(end.sum()-1)<1.e-9
    return (a,end,kernel,width),lost,z

def phase(x,period,steps,light):
    """Sample equal phases of the final cycle. Midpoint steps are unchanged."""
    rows=[]; ylist=[]
    for j in range(40):
        v=stats(x[0],x[1])
        ylist.append(x[1])
        q=steps//40
        x,missing,z=integrate(x,period/40,1,q,light[2*j*q:2*(j+1)*q])
        rows.append((v,z,missing))
    return x,rows,np.array(ylist)

def replay(job):
    P,cells,h=job
    x=prepare(cells,"gray",7)
    n=40*max(8,int(np.ceil(P/h/40)))
    frac=np.arange(2*n)/(2*n)
    wave=.63*np.sin(2*np.pi*frac)
    lost=0
    for j in range(28):
        x,lost_i,_=integrate(x,P,1,n,L0+wave*((j+frac)/28))
        lost+=lost_i
    x,lost_i,_=integrate(x,P,17,n,L0+wave)
    lost+=lost_i
    start=x[1].copy()
    x,rows,density=phase(x,P,n,L0+wave)
    stats_i=[u[0] for u in rows]
    lost_i=sum(u[2] for u in rows)
    z=np.vstack([u[1] for u in rows])
    summary=dict(period=P,cells=cells,n=n,step=P/n,missing=lost+lost_i,late_missing=lost_i,
                 closure=np.abs(x[1]-start).sum(),n_split=sum(v["split"] for v in stats_i),
                 min_sd=min(v['sd'] for v in stats_i),max_sd=max(v['sd'] for v in stats_i),
                 mean_sd=np.mean([v['sd'] for v in stats_i]),mean_pol=np.mean([v['pol'] for v in stats_i]),
                 rms=np.sqrt(np.mean((z[:,2]-TOPT)**2)),min_A=min(z[:,1]),max_A=max(z[:,1]),
                 min_T=min(z[:,2]),max_T=max(z[:,2]),min_weight=min(z[:,3]),**stats(x[0],x[1]))
    for tag,a,d in (('flat',0.,0.),('year',.36,0.),('decade',0.,.36)):
        # After the slow oscillation ends, resolve the same rapid residual variation.
        t=np.arange(2*640)/128
        y,count,_=integrate(x,10.,360,640,L0+a*np.sin(2*np.pi*t)+d*np.sin(2*np.pi*t/10))
        result=stats(y[0],y[1])
        for k in ('sd','pol','split'):
            summary[tag+"_"+k]=result[k]
        summary[tag+"_missed"]=count
    return summary,density

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(P,cells,h) for cells,h in [(100,1.),(200,.5),(400,.25)]
          for P in [30,300,3000,30000,100000]]
    t=time.monotonic()
    rows=[]; detail={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r,v in pool.map(replay,jobs):
            print(round(time.monotonic()-t,1),*(round(float(r[k]),5) for k in
                ('period','cells','missing','closure','n_split','mean_sd','sd','rms','flat_split','year_split','decade_split')),flush=True)
            rows.append(r);write(folder,'slow',rows)
            if r['cells']==200:detail['p'+str(r['period'])]=v
    np.savez_compressed(folder/'slow_profiles.npz',**detail)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
