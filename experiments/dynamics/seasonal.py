"""Faster local seasons with a continuously renewed surface, and two controls."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from functools import lru_cache
import argparse
import ctypes as ct
import math
import subprocess
import tempfile
import time

import numpy as np
from scipy.special import ndtr
from switch_period import HERE,get_start
from binary import enter,BAND
from switch import K, Q, L0, N, MUT, S, SIG, TOPT, OPT, write_csv
from pairs import pairs
from aggregate import write

ROOT=HERE/"data"
RATE=.1
CUTOFF=1.e-9/N
TEMP=tempfile.TemporaryDirectory()
LIB=Path(TEMP.name)/"season.so"
subprocess.run(["c++","-std=c++17","-fPIC","-shared","-O3","-ffp-contract=off",
                str(HERE/"seasonal_kernel.cpp"),"-o",str(LIB)],check=True)
EVOLVE=ct.CDLL(str(LIB)).evolve
V=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
I,F=ct.c_int,ct.c_double
EVOLVE.argtypes=[I,V,V,I,V,F,F,F,F,I,I,V,V,V,ct.c_void_p]
EVOLVE.restype=I
LEVELS=(.15,.24,.27,.30,.33,.36)
PERIODS=(.25,.5,1.,2.,4.,8.,12.,16.)


@lru_cache(maxsize=4)
def grid(cells):
    a=np.linspace(0,1,cells+1)
    edges=np.r_[-np.inf,(a[1:]+a[:-1])/2,np.inf]
    kernel=np.diff(ndtr((edges[:,None]-a[None,:])/MUT),axis=0)
    width=math.ceil(8*MUT*cells+.5)
    ii,jj=np.indices(kernel.shape)
    kernel[abs(ii-jj)>width]=0
    kernel/=kernel.sum(axis=0)
    assert np.max(abs(kernel.sum(axis=0)-1))<2.e-15
    return a,np.ascontiguousarray(kernel),width


def prepare(cells,founder,seed):
    a,kernel,w=grid(cells)
    if founder=="exposed":
        x=enter(get_start((30,seed))[1],seed)
    elif founder=="gray":
        x=np.full(N,OPT)
    else:
        raise ValueError(founder)
    # Linear projection preserves total area and mean albedo.
    i=np.minimum((x*cells).astype(int),cells-1)
    dx=x*cells-i
    y=(np.bincount(i,weights=1-dx,minlength=cells+1)+
       np.bincount(i+1,weights=dx,minlength=cells+1))/N
    assert abs(y@a-x.mean())<1.e-12
    return a,y,kernel,w


def stats(a,y):
    mask=a>=.5
    p=y[mask].sum()
    delta=0.
    mu=y@a
    if 1.e-10<p<1-1.e-10:
        delta=y[mask]@a[mask]/p-y[~mask]@a[~mask]/(1-p)
    pol=2*np.sqrt(max(0.,p*(1-p)))*delta
    sd=np.sqrt(y@((a-mu)**2))
    # For finite grid responses use the local maxima of the density
    # after Gaussian smoothing of width .025 albedo units.
    from scipy.ndimage import gaussian_filter1d
    u=gaussian_filter1d(y,.025*(len(y)-1),mode="reflect")
    peaks=np.where((u>np.r_[-np.inf,u[:-1]])&(u>=np.r_[u[1:],-np.inf])&
                   (u>.05*u.max()))[0]
    depth=0.
    if len(peaks)>=2:
        i,j=sorted(sorted(peaks,key=lambda i:u[i])[-2:])
        depth=1.-u[i:j+1].min()/min(u[i],u[j])
    return dict(pol=pol,sd=sd,light=p,valley=depth,split=int(depth>.35),end_mean=mu)


def benchmark(levels,A,tau,P):
    forcing=(S*levels*(1-A)/SIG)**.25
    if not tau:
        return forcing
    # Same midpoint update as the climate with an unchanging surface.
    h=P/len(levels)/tau
    c=1-h+.5*h*h
    amp=(levels.max()-levels.min())/2
    mid=L0+amp*np.sin(2*np.pi*(np.arange(len(levels))+.5)/len(levels))
    source=h*((S*mid*(1-A)/SIG)**.25-.5*h*forcing)
    value=source@c**np.arange(len(levels)-1,-1,-1)/(1.-c**len(levels))
    temp=[]
    for q in source:
        temp.append(value)
        value=c*value+q
    assert abs(temp[0]-value)<1.e-7
    return np.array(temp)


def first(x):
    return abs(np.fft.rfft(x)[1])*2/len(x)


def resolve(x,P,m,tau,years,samples):
    a,y,kernel,width=x
    assert samples%4==0 and P/samples<=.25 and (not tau or P/samples/tau<.25)
    end=np.zeros_like(y)
    z=np.empty((samples,5))
    track=np.empty((years,3))
    count=EVOLVE(len(a),a,y,width,kernel,CUTOFF,P,m,tau,years,samples,end,z,track,None)
    assert count>=0 and np.isfinite(z).all() and abs(end.sum()-1)<1.e-9
    L,A,T,w,d=z.T
    fixed=benchmark(L,A.mean(),tau,P)
    row=dict(period=P,amp=m,tau=tau,years=years,samples=samples,
             initial_mean=a@y,missing=count,missed_final=track[-1,2],min_weight=w.min(),
             closure=track[-1,1]-track[-1,0],mean_A=A.mean(),mean_T=T.mean(),
             temp_span=np.ptp(T),albedo_span=np.ptp(A),A_harmonic=first(A),
             amplitude=first(T),fixed_amplitude=first(fixed),gain=first(T)/first(fixed),
             sd_gain=T.std()/fixed.std(),rmse=np.sqrt(np.mean((T-TOPT)**2)),
             fixed_rmse=np.sqrt(np.mean((fixed-TOPT)**2)),
             inband=np.mean(abs(T-TOPT)<=BAND))
    return row,end,z,track


def rare(z):
    L,A,T,w,d=z.T
    if min(w)<=CUTOFF:
        return {}
    def exponent(shade):
        wg=np.maximum(0.,1.-K*(T+Q*(A-shade)-TOPT)**2)
        return RATE*(np.mean(wg/w)-1.)
    return dict(gray_exponent=exponent(OPT),gray_barren=np.mean(abs(T+Q*(A-OPT)-TOPT)>=1./np.sqrt(K)))


def pair(job):
    datum,P,m,tau,samples=job
    shade=np.array([datum["dark"],datum["light"]])
    p=(datum["albedo"]-shade[0])/(shade[1]-shade[0])
    x=shade,np.array([1-p,p]),np.eye(2),0
    r,end,z,h=resolve(x,P,m,tau,max(16,math.ceil(60/P)),samples)
    return dict(seed=int(datum["seed"]),**r,**rare(z)),z


def population(job):
    cells,founder,seed,P,m,tau,age,samples=job
    x=prepare(cells,founder,seed)
    years=int(age/P)
    assert age==years*P
    row,end,z,track=resolve(x,P,m,tau,years,samples)
    return dict(seed=seed,founder=founder,cells=cells,**row,**stats(x[0],end)),end,z


def pair_suite(folder,workers):
    jobs=[(d,p,m,tau,128) for d in pairs() for p in PERIODS for m in LEVELS
          for tau in ([0.,.25] if p==1. else [0.])]
    jobs.extend((pairs()[0],p,m,0.,512) for p in PERIODS for m in LEVELS)
    rows=[]
    traces=[]
    with ThreadPoolExecutor(workers) as pool:
        for r,z in pool.map(pair,jobs):
            rows.append(r)
            if r["seed"]==7 and r["amp"]==.36 and r["samples"]==128:
                for j,(L,A,T,w,d) in enumerate(z):
                    traces.append(dict(period=r["period"],tau=r["tau"],index=j,L=L,A=A,T=T,w=w,dark=d))
    write_csv(folder/"season_pairs.csv",rows)
    write_csv(folder/"season_trace.csv",traces)
    print("Fixed pairs",len(rows),"cycles with missed recruitment",sum(x["missing"]>0 for x in rows))


def population_suite(folder,workers):
    jobs=[]
    # Annual periods are measured in units of one original population update.
    for p in (.25,1.,2.,4.,8.):
        for m in LEVELS:
            jobs.append((200,"exposed",7,p,m,0.,3600,64))
    for m in LEVELS:
        jobs.extend([(200,"gray",7,1.,m,0.,3600,64),
                     (200,"exposed",7,1.,m,.25,3600,64)])
    for m in (.15,.27,.30,.36):
        jobs.extend([(400,"exposed",7,1.,m,0.,3600,128),
                     (200,"exposed",7,1.,m,0.,7200,64)])
    for p in (.25,4.):
        jobs.append((400,"exposed",7,p,.36,0.,3600,128))
    output=[]
    density=[]
    with ThreadPoolExecutor(workers) as pool:
        for idx,(r,y,z) in enumerate(pool.map(population,jobs)):
            print(idx+1,"/",len(jobs),r["period"],r["amp"],r["founder"],
                  round(r["pol"],4),round(r["gain"],5),r["missing"],flush=True)
            output.append(dict(trial=idx+1,**r))
            for j,value in enumerate(y):
                density.append(dict(trial=idx+1,shade=j/r["cells"],mass=value))
    write_csv(folder/"season_population.csv",output)
    write(folder/"season_density.csv.gz",density)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=ROOT)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--only",choices=("pairs","population"))
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.only!="population":
        pair_suite(args.out,args.workers)
    if args.only!="pairs":
        population_suite(args.out,args.workers)
