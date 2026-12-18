"""Separate changes in the optics and replacement rules, at three residence times per period."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from cover import TEMP,HERE,V,I,F,write,N,ct,subprocess,grid,stats,startshade
from residual import OPT
lib=Path(TEMP.name)/"contrast.so"
subprocess.run(["c++","-std=c++17","-fPIC","-shared","-O3","-ffp-contract=off",
                str(HERE/"ablation.cpp"),"-o",str(lib)],check=True)
advance=ct.CDLL(str(lib)).contrast
advance.argtypes=[I,V,V,I,V,F,F,I,I,V,V,I,I,F,F]
advance.restype=I
def run(job):
    cells,steps,amp,ground,vacancies,founder,cutoff=job
    a,kernel,width=grid(cells)
    x=founder*cells
    i=int(x); y=np.zeros(len(a)+1);y[i:i+2]=[i+1-x,x-i]
    y[-1]=.7
    v=np.zeros((40,len(y)));u=np.zeros(steps*46)
    count=advance(len(a),a,y,width,kernel,10.,amp,steps,46,v,u,vacancies,ground,cutoff,-1.)
    assert count>=0 and np.min(v)>=0 and np.min(u)>=0 and np.max(u)<=1.
    s=[stats(a,r[:-1]) for r in v]
    row=dict(cells=cells,steps=steps,amp=amp,ground=ground,vacancy=vacancies,founder=founder,
             cutoff=cutoff,minimum=u.min(),late_min=v[:,-1].min(),late_max=v[:,-1].max(),
             missing=count,split=sum(t['split'] for t in s),mean_sd=np.mean([t['sd'] for t in s]),
             mean_pol=np.mean([t['pol'] for t in s]))
    return row,v

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(cells,steps,amp,b,r,f,cutoff) for cells,steps in [(100,320),(200,640),(400,1280)]
          for f in [startshade(),OPT] for amp in [.15,.27,.36,.45,.54,.63]
          for b in [1,0] for r in [0,1] for cutoff in [1.e-9/N]]
    jobs.extend((200,1280,amp,b,1,startshade(),1.e-5) for amp in [.27,.36,.45,.54,.63] for b in [1,0])
    rows=[]; profiles={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j,(r,v) in zip(jobs,pool.map(run,jobs)):
            rows.append(r)
            if j[0]==200 and j[-2]==startshade() and j[-1]<1.e-8:
                profiles["a%d_ground%d_r%d"%(round(100*j[2]),j[3],j[4])]=v
                print(*(r[k] for k in ('amp','ground','vacancy','split','missing')),
                      "%.4f %.5f"%(r['mean_sd'],r['minimum']),flush=True)
    write(folder,'ablation',rows)
    np.savez_compressed(folder/'ablation_profiles.npz',**profiles)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
