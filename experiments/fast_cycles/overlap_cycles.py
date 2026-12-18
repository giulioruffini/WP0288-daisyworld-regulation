"""A slow and a fast variation coexist before the slow one ends."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import argparse
import time
from slow import prepare,stats,CUTOFF
from residual import TEMP,HERE,V,I,F
import ctypes as ct
import subprocess
lib=Path(TEMP.name)/"joint.so"
subprocess.run(["c++","-std=c++17","-fPIC","-shared","-O3","-ffp-contract=off",
                str(HERE/"joint.cpp"),"-o",str(lib)],check=True)
advance=ct.CDLL(str(lib)).joint
advance.argtypes=[I,V,V,I,V,F,F,I,V]
advance.restype=I
from residual import L0,write

P=100000
def sample(case):
    cells,steps,base,fast,peak=case
    # One slow cycle. During the second part only the fast variation survives.
    x=prepare(cells,"gray",7)
    at=0;rows=[]
    for duration in [10]*10+[100]*4+[500]*199+[10]*10+[100]*5+[500]*6:
        t=at+np.arange(duration*steps+1)/steps
        mean=L0+base*np.sin(2*np.pi*t/P) if at<P else L0
        L=mean*(1.+peak/L0*np.sin(2*np.pi*(t%fast)/fast))
        a,y,m,width=x
        count=advance(len(a),a,y,width,m,CUTOFF,1./steps,steps*duration,L)
        assert count>=0,(case,at,count)
        at+=duration
        rows.append(dict(cells=cells,resolution=steps,slow=base,period=fast,amp=peak,t=at,
                         missed=count,events=steps*duration,**stats(x[0],x[1])))
    assert at==P+3600
    return rows

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    opt=ap.parse_args()
    jobs=[(cells,steps,b,p,a) for cells,steps in [(100,32),(200,64),(400,128)] for b,p,a in
          [(.63,1,.36),(.63,10,.36),(.63,1,.15),(.63,10,.15),(.63,1,0.)]]
    t=time.monotonic()
    out=[]
    with ThreadPoolExecutor(4) as pool:
        for j,r in zip(jobs,pool.map(sample,jobs)):
            out.extend(r)
            write(opt.folder,"overlap",out)
            print("%.1f"%(time.monotonic()-t),j,sum(a["split"] for a in r if 500<=a["t"]<=P),
                  r[-20]["split"],r[-1]["split"],"missed",sum(a["missed"] for a in r)/sum(a["events"] for a in r),flush=True)
