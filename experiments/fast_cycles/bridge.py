"""Vary the share of direct replacements while retaining the bare-ground equation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from scipy.optimize import brentq
from ablation import grid,stats,advance,write,N
from residual import TOPT,S,SIG,L0

def run(case):
    cells,steps,m,h,cutoff=case
    a,kernel,width=grid(cells)
    start_u=1.-.3*(1.-h)
    def patch(x):
        A=.5+start_u*(x-.5)
        return (S*L0*(1.-A)/SIG)**.25+20.*(A-x)
    founder=brentq(lambda x:patch(x)-TOPT,.50,.99)
    x=founder*cells
    i=int(x); y=np.zeros(len(a)+1);y[i:i+2]=[i+1-x,x-i]
    y[-1]=start_u
    v=np.zeros((40,len(y)));u=np.zeros(steps*46)
    count=advance(len(a),a,y,width,kernel,10.,m,steps,46,v,u,0,1,cutoff,h)
    assert count>=0 and np.min(v)>=0 and np.min(u)>=0 and np.max(u)<=1.
    s=[stats(a,r[:-1]) for r in v]
    L=L0+m*np.sin(2*np.pi*np.arange(40)/40)
    A=.5+v[:,-1]*(v[:,:-1]@a-.5)
    T=(S*L*(1.-A)/SIG)**.25
    fixed=(S*L*(1.-A.mean())/SIG)**.25
    row=dict(cells=cells,steps=steps,amp=m,h=h,initial=start_u,founder=founder,
             cutoff=cutoff,minimum=u.min(),late_min=v[:,-1].min(),late_max=v[:,-1].max(),
             mean_cover=v[:,-1].mean(),mean_A=A.mean(),mean_T=T.mean(),
             rmse=np.sqrt(np.mean((T-TOPT)**2)),fixed_rmse=np.sqrt(np.mean((fixed-TOPT)**2)),
             missing=count,split=sum(t['split'] for t in s),mean_sd=np.mean([t['sd'] for t in s]),
             mean_pol=np.mean([t['pol'] for t in s]))
    return row,v

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(cells,steps,m,h,1.e-9/N) for cells,steps in [(100,320),(200,640),(400,1280)]
          for m in [.15,.27,.36,.45,.54,.63] for h in np.arange(11)/10]
    jobs.extend((200,1280,amp,h,1.e-5) for amp in [.36,.45,.63] for h in np.arange(11)/10)
    rows=[]; profiles={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j,(r,v) in zip(jobs,pool.map(run,jobs)):
            rows.append(r)
            if j[0]==200 and j[-1]<1.e-8 and j[2] in (.36,.45,.63):
                profiles["a%d_h%d"%(round(100*j[2]),round(10*j[3]))]=v
            if len(rows)%11==0:
                write(folder,'bridge',rows)
                print(j[0],j[2],j[-1],*(r['split'] if r['minimum']>1/N else 'x' for r in rows[-11:]),flush=True)
    np.savez_compressed(folder/'bridge_profiles.npz',**profiles)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
