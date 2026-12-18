"""Follow the 83 survivors, their controls and their copies after training."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import ctypes as ct
import subprocess
import sys
import tempfile
import time
import numpy as np

HERE = Path(__file__).resolve().parent
QDIR = HERE.parent/"dynamics"
sys.path.insert(0, str(QDIR))
from switch_period import seeds, get_start, polarization
from switch import update, N, S, SIG, L0, TOPT, OPT, distribution, snapshot
from binary import enter
from rechallenge import match_mean

D = 800
YEARS = 3600
SETTINGS = dict(flat=(0.,0.,0.),year=(.36,0.,0.),decade=(0.,.36,0.),
                weakY=(.15,0.,0.),weakD=(0.,.15,0.),
                storedY=(.36,0.,.25),storedD=(0.,.36,.25),
                smallD=(0.,.05,0.),both=(.36,.05,0.))
TEMP=tempfile.TemporaryDirectory()
BIN=Path(TEMP.name)/"residual.so"
subprocess.run(["c++","-std=c++17","-fPIC","-shared","-O3","-ffp-contract=off",
                str(HERE/"residual.cpp"),"-o",str(BIN)],check=True)
RES=ct.CDLL(str(BIN)).residual
V=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
I,F=ct.c_int,ct.c_double
RES.argtypes=[V,I,F,F,F,F,I,V,V,V,V]
RES.restype=I


def write(folder,name,rows):
    with (folder/(name+".csv")).open("w") as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def modes(h):
    pad=np.pad(h,((0,0),(1,1)),mode="edge")
    y=(pad[:,:-2]+2*pad[:,1:-1]+pad[:,2:])/4
    left=np.pad(y,((0,0),(1,1)),constant_values=-np.inf)
    peaks=(y>left[:,:-2]) & (y>=left[:,2:]) & (y>.05*y.max(axis=1,keepdims=True))
    pair=np.argsort(np.where(peaks,-y,np.inf),axis=1,kind="stable")[:,:2]
    i,j=np.sort(pair,axis=1).T
    ix=np.arange(y.shape[1])
    valley=np.min(np.where((i[:,None]<=ix)&(j[:,None]>=ix),y,np.inf),axis=1)
    r=np.arange(len(y))
    return (peaks.sum(axis=1)>=2)&(valley<.65*np.minimum(y[r,i],y[r,j]))


def step(a,seed):
    """Measure deviations after fresh increases and decreases, without mutation."""
    b,shrink=match_mean(a)
    out={"shrink":shrink}
    for adjusted,x in (("matched",b),("native",a)):
        traces=[]
        for direction in [-1,1]:
            z=x.copy()
            L=L0*(1.+direction*.12)
            rng=np.random.default_rng([288,seed,51007])
            T=[]
            for _ in range(10):
                t=update(z,L,rng,False)
                if t is None:
                    break
                T.append(t)
            if len(T)==10:
                T.append((S*L*(1.-z.mean())/SIG)**.25)
            traces.append(T)
        out[adjusted+"_directions"]=sum(len(v)==11 for v in traces)
        for j in (0,1,2,5,10):
            out[adjusted+str(j)]=float(np.sqrt(np.mean([(t[j]-TOPT)**2 for t in traces]))) if all(len(t)>j for t in traces) else None
    return out


def run(x):
    seed,a0,kind,config,phase=x
    a = a0.copy()
    if kind=="settled":
        a=enter(a,seed)
    if kind=="gray":
        a.fill(OPT)
    y,d,tau=SETTINGS[config]
    hist=np.zeros((1+YEARS//10,30))
    s=np.zeros((len(hist),4))
    profile=np.zeros((10*D,3))
    record=np.zeros(3)
    assert RES(a,seed,y,d,tau,2*np.pi*phase,YEARS,hist,s,profile,record)==0
    assert (hist.sum(axis=1)==N).all()
    multiple=modes(hist)
    mu,s2,p,light=s.T/N
    spread=np.sqrt(np.maximum(0.,s2-mu**2))
    denom=np.sqrt(p*(1-p))
    pol=np.divide(2*(light-mu*p),denom,out=np.zeros_like(p),where=denom>0)
    end=snapshot(a,YEARS)
    assert abs(polarization(a,.5)-pol[-1])<2.e-10 and end['split']==multiple[-1]
    assert abs(end['sd']-spread[-1])<1.e-10
    L,A,T=profile.T
    fixed=(S*L*(1.-A.mean())/SIG)**.25
    def harmonic(v,n):
        return 2*abs(np.fft.rfft(v)[n])/len(v)
    def damp(n):
        if not tau:
            return 1.
        c=np.exp(-1/(D*tau))
        return abs((1.-c)/(np.exp(2j*np.pi*n/len(A))-c))
    row=dict(seed=seed,kind=kind,condition=config,phase=phase,annual=y,decadal=d,tau=tau,
             skipped=int(record[0]),late=int(record[1]),split=end['split'],returned=end['returned'],
             all_checks=int(multiple.all()),last_checks=int(multiple[-181:].all()),
             fraction=multiple[1:].mean(),
             first=int(np.argmax(multiple))*10 if multiple.any() else None,
             last=int(np.nonzero(multiple)[0][-1])*10 if multiple.any() else None,
             initial=pol[0],pol=pol[-1],sd=spread[-1],end_A=mu[-1],
             mean_A=A.mean(),mean_T=T.mean(),
             annual_K=harmonic(T,10) if y else None,annual_fixed=harmonic(fixed,10)*damp(10) if y else None,
             decadal_K=harmonic(T,1) if d else None,decadal_fixed=harmonic(fixed,1)*damp(1) if d else None,
             phase_rms=np.sqrt(np.mean((T-TOPT)**2)))
    row.update(step(a,seed))
    raw=(hist,profile) if seed==7 and kind=="direct" and not phase else None
    return row,np.stack((pol,spread,mu,multiple)),raw


def main(folder,workers,limit):
    folder.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    starts=[get_start((30,i))[:2] for i in sorted(seeds(30))[:limit]]
    entries=[{"seed":i,"pol":polarization(z,.5),"sd":z.std(),"A":z.mean(),**step(z,i)} for i,z in starts]
    write(folder,"entry",entries)
    rows,summary,detail=[],[],{}
    joblist=[("direct",k,0.) for k in SETTINGS]
    joblist.extend(("settled",k,0.) for k in ("year","storedY","weakY"))
    joblist.extend(("gray",k,0.) for k in ("year","decade","weakY","flat","both"))
    joblist.extend(("direct",k,p) for k in ("year","decade") for p in (.25,.5,.75))
    with ThreadPoolExecutor(workers) as pool:
        for kind,config,ph in joblist:
            z=list(pool.map(run,[(i,a,kind,config,ph) for i,a in starts]))
            block=[v[0] for v in z]
            rows.extend(block)
            if z[0][2] is not None:
                detail[config+"_hist"],detail[config+"_profile"]=z[0][2]
            history=np.array([v[1] for v in z])
            pct=np.quantile(history,[.1,.5,.9],axis=0)
            for i in range(YEARS//10+1):
                line=dict(kind=kind,condition=config,phase=ph,year=10*i,split=int(history[:,3,i].sum()))
                for j,u in enumerate(["pol","sd","A"]):
                    for k,h in enumerate(["10","50","90"]):
                        line[u+h]=pct[k,j,i]
                summary.append(line)
            print("%.1f"%(time.monotonic()-t0),kind,config,ph,
                  *(int(sum(r[k] for r in block)) for k in ("split","all_checks","returned","skipped","late")),
                  *["%.3f"%np.median([r[k] for r in block]) for k in ("pol","matched2","matched10")],
                  *["%.4f"%np.median([r[u+"_K"]/r[u+"_fixed"] for r in block]) if block[0][u+"_fixed"] else "-" for u in ("annual","decadal")],flush=True)
            write(folder,"residual",rows)
    write(folder,"retention",summary)
    np.savez_compressed(folder/"example.npz",**detail)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--limit",type=int,default=83)
    args=parser.parse_args()
    main(args.folder,args.workers,args.limit)
