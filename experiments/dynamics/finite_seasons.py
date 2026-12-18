"""One-at-a-time demographic check of the seasonal calculation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from seasonal import HERE, ROOT, RATE, V, I, F, first, enter, get_start, N, write_csv
from switch_period import seeds,polarization
from switch import snapshot,S,SIG,TOPT,L0
from aggregate import write

TEMP2=tempfile.TemporaryDirectory()
BIN2=Path(TEMP2.name)/"events.so"
subprocess.run(["c++","-std=c++17","-fPIC","-shared","-O3","-ffp-contract=off",
                str(HERE/"seasonal_events.cpp"),"-o",str(BIN2)],check=True)
EVENTS=ct.CDLL(str(BIN2)).events
EVENTS.argtypes=[V,I,F,I,F,I,V,V]
EVENTS.restype=I
D=int(RATE*N)
END=3600
SETTINGS=[(1.,.36,0.),(.25,.36,0.),(4.,.36,0.),(8.,.36,0.),
          (1.,.15,0.),(1.,.24,0.),(1.,.27,0.),(1.,.30,0.),(1.,.36,.25)]


def initial(s):
    return s,enter(get_start((30,s))[1],s)


def run(job,return_state=False):
    (seed,x),(p,m,tau)=job
    a=x.copy()
    per=int(p*D)
    assert D*END%(2*per)==0 and p*D==per
    profile=np.zeros((per,2))
    info=np.zeros(2)
    missed=EVENTS(a,seed,m,per,tau,END,profile,info)
    assert missed>=0
    A,T=profile.T
    light=L0+m*np.sin(2*np.pi*np.arange(per)/per)
    fixed=(S*light*(1-A.mean())/SIG)**.25
    if tau:
        z=np.exp(2j*np.pi/per)
        c=np.exp(-1/(D*tau))
        # T_j depends on the forcing of the preceding time cell.
        fixed_amp=abs((1-c)/(z-c))*first(fixed)
    else:
        fixed_amp=first(fixed)
    z=snapshot(a,END)
    values=dict(seed=seed,period=p,amp=m,tau=tau,missed=missed,
                missed_late=int(info[0]),fallback=int(info[1]),end_mean=z["mean"],sd=z["sd"],
                split=z["split"],gray=z["returned"],pol=polarization(a,.5),
                mean_A=A.mean(),mean_T=T.mean(),A_span=np.ptp(A),A_amp=first(A),
                amplitude=first(T),fixed_amplitude=fixed_amp,gain=first(T)/fixed_amp,
                phase_rmse=np.sqrt(np.mean((T-TOPT)**2)))
    return values,a if return_state else profile if seed==7 else None


def campaign(path,workers):
    path.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    rows=[]
    traces=[]
    with ThreadPoolExecutor(workers) as pool:
        starts=list(pool.map(initial,sorted(seeds(30))))
        for config in SETTINGS:
            z=list(pool.map(run,[(x,config) for x in starts]))
            block=[r for r,_ in z]
            for r,trace in z:
                if trace is None:
                    continue
                for j,(A,T) in enumerate(trace):
                    traces.append(dict(seed=7,period=r["period"],amp=r["amp"],tau=r["tau"],
                                       phase=j/len(trace),A=A,T=T))
            rows.extend(block)
            print(round(time.monotonic()-t0,1),config,*[sum(r[k] for r in block) for k in
                  ("split","gray","missed")],*[round(np.median([r[k] for r in block]),6)
                  for k in ("gain","pol")],flush=True)
    write_csv(path/"season_finite.csv",rows)
    write(path/"season_profiles.csv.gz",traces)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=ROOT)
    ap.add_argument("--workers",type=int,default=5)
    args=ap.parse_args()
    campaign(args.out,args.workers)
