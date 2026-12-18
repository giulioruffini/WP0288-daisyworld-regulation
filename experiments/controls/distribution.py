"""Iterate the distribution of inherited shades without sampling parents or deaths."""
from pathlib import Path
import argparse
import numpy as np
from scipy.special import ndtr
from replay import SEEDS, sw, LAST, run, starting

class Inheritance:
    """A clipped Gaussian on a regular grid, with an additional exact founder atom."""
    def __init__(self,n):
        self.x=np.arange(n+1)/n
        self.n=n
        scale=sw.MUT*n
        k=self.k=int(np.ceil(10*scale))
        d=np.arange(k+1)
        # Work with tail probabilities to avoid cancellation for unlikely large changes.
        q=ndtr((.5-d)/scale)-ndtr((-.5-d)/scale)
        self.kernel=np.r_[q[:0:-1],q]
        self.kernel/=self.kernel.sum()
        edges=np.r_[-np.inf,(np.arange(n)+.5)/n,np.inf]
        z=(edges-sw.OPT)/sw.MUT
        self.founder=np.where(z[:-1]>0,ndtr(-z[:-1])-ndtr(-z[1:]),np.diff(ndtr(z)))
        assert np.isclose(self.founder.sum(),1.) and self.founder.min()>=0
        self.map=np.minimum(29,(30*self.x).astype(int))
        self.base=int(sw.OPT*30)
    def offspring(self,parents,fraction):
        # All probability beyond the extreme sites goes to those sites.
        full=np.convolve(parents,self.kernel,"full")
        k=self.k
        y=full[k:-k]
        y[0]+=full[:k].sum()
        y[-1]+=full[-k:].sum()
        y+=fraction*self.founder
        return y
    def score(self,h,atom):
        a=np.bincount(self.map,h,minlength=30)
        a[self.base]+=atom
        v=np.convolve(np.pad(a,1,mode="edge"),[.25,.5,.25],"valid")
        peaks=np.nonzero((v>np.r_[-np.inf,v[:-1]])&(v>=np.r_[v[1:],-np.inf])&(v>.05*v.max()))[0]
        if len(peaks)<2:return 0.
        i,j=sorted(sorted(peaks,key=lambda a:v[a])[-2:])
        return float(1.-min(v[i:j+1])/min(v[i],v[j]))
    def iterate(self,L,channel):
        r=sw.D/sw.N
        p=np.zeros_like(self.x)
        f=1.
        t=np.zeros(len(L))
        births=miss=0
        low=1.
        for j,y in enumerate(L):
            A=float(p@self.x+f*sw.OPT)
            t[j]=(sw.S*y*(1.-A)/sw.SIG)**.25
            B=A if channel=="closed" else sw.OPT
            C=sw.OPT if channel=="separate" else A
            shared=(sw.S*y*(1.-B)/sw.SIG)**.25+sw.Q*C-sw.TOPT
            w=np.maximum(0.,1.-sw.K*(shared-sw.Q*self.x)**2)
            w0=max(0.,1.-sw.K*(shared-sw.Q*sw.OPT)**2)
            mean=float(p@w+f*w0)
            if mean*sw.N<1.e-9:
                miss+=1
                continue
            low=min(low,mean)
            births+=1
            q=self.offspring(p*w/mean,f*w0/mean)
            p=(1-r)*p+r*q
            f*=(1-r)
        assert abs(p.sum()+f-1.)<2.e-11 and np.min(p)>=0.
        A=float(p@self.x+f*sw.OPT)
        sd=np.sqrt(p@((self.x-A)**2)+f*(sw.OPT-A)**2)
        b=self.score(p,f)
        record=dict(missed=miss,active=births,lowest_mean=low,sd=sd,mean=A,
                    score=b,split=int(b>.35),rms=np.mean((t[-LAST:]-sw.TOPT)**2)**.5)
        return record,p,f

def neutral(kernel,n):
    """The same number of replacements, with no advantage of one shade over another."""
    p=np.zeros_like(kernel.x)
    f=1.
    r=sw.D/sw.N
    for _ in range(n):
        p=(1-r)*p+r*kernel.offspring(p,f)
        f*=(1-r)
    assert abs(p.sum()+f-1)<2.e-11
    A=float(p@kernel.x+f*sw.OPT)
    return kernel.score(p,f),np.sqrt(p@((kernel.x-A)**2)+f*(sw.OPT-A)**2),p

def one(job):
    s,n,random=job
    _,seq,_=starting(s,"gradual",noisy=random)
    op=Inheritance(n)
    out=[]
    for channel in ("closed","gray","separate"):
        r,h,f=op.iterate(seq,channel)
        score,sd,_=neutral(op,r["active"])
        out.append(dict(seed=s,intervals=n,noisy=int(random),channel=channel,**r,
                        neutral_score=score,neutral_split=int(score>.35),neutral_sd=sd))
    return out

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    jobs=[(s,n,True) for s in SEEDS for n in (900,1800)]
    jobs+=[(s,3600,True) for s in SEEDS[:12]]+[(7,n,False) for n in (900,1800,3600)]
    run(one,jobs,args.destination,args.workers,10)
