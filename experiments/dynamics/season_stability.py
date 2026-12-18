"""Stationary and annual solutions of the deterministic seasonal model.

The tangent calculation preserves total area. A last coordinate is present
only if heat storage makes temperature a dynamic variable.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import eigvals, solve

from seasonal import (prepare, resolve, stats, RATE, K, S, SIG, Q, TOPT, L0,
                      ROOT, write_csv)
from aggregate import write


class Surface:
    def __init__(self, cells, nodes, period, amp, tau=0., pooled=False):
        assert not (pooled and (period or tau))
        self.config=dict(cells=cells,nodes=nodes,period=period,amp=amp,tau=tau,
                         rule="pooled" if pooled else "by_phase")
        self.base=prepare(cells,"exposed",7)
        self.a,self.seed,M,_=self.base
        self.M=csr_matrix(M)
        self.n=len(self.a)
        self.P,self.tau,self.pooled=period,tau,pooled
        self.level=L0+amp*np.sin(2*np.pi*np.arange(2*nodes)/(2*nodes))
        self.h=period/nodes
        self.half=np.arange(0,2*nodes,2)

    def start(self):
        if self.pooled:
            y=self.seed.copy()
            for _ in range(3600):
                y+=self.rate(y,self.level[::2])[0]
            return y
        # Independently integrated trajectory of the earlier C++ model.
        p=self.P or 1.
        _,y,z,_=resolve(self.base,p,self.config["amp"],self.tau,int(3600/p),64)
        if self.tau:
            if not self.P:
                # The zero-period limit loses the annual temperature excursion.
                base=(S*self.level[::2]/SIG)**.25
                y=np.r_[y,base.mean()*(1.-self.a@y)**.25]
                for _ in range(5000):
                    y+=.2*self.rate(y,self.level[::2])[0]
                return y
            return np.r_[y,z[0,2]]
        return y

    def rate(self,y,levels,V=None):
        """Return the velocity and its directional derivatives along columns of V."""
        f=y[:self.n]
        A=self.a@f
        T_eq=(S*levels*(1-A)/SIG)**.25
        if self.tau:
            T_eq=np.array([T_eq.mean()])
            T=np.array([y[-1]])
        else:
            T=T_eq
        d=T[:,None]+Q*(A-self.a)-TOPT
        w=np.maximum(0.,1.-K*d*d)
        if V is not None:
            dw=np.where(w>0.,-2*K*d,0.)
            dEq=-T_eq/(4*(1-A))
            if not self.tau:
                dw*=(Q+dEq)[:,None]
        if self.pooled:
            w=w.mean(axis=0,keepdims=True)
            if V is not None:
                dw=dw.mean(axis=0,keepdims=True)
        b=w@f
        assert b.min()>1.e-6
        share=w/b[:,None]
        u=share.mean(axis=0)
        rate=RATE*(self.M@(f*u)-f)
        if self.tau:
            rate=np.r_[rate,(T_eq[0]-T[0])/self.tau]
        if V is None:
            return rate,None
        X=V[:self.n]
        dA=self.a@X
        # w varies with a common temperature offset at each phase.
        du=(dw-share*(dw@f)[:,None])/b[:,None]
        if self.tau:
            W=du.T@(Q*dA+V[-1])[None,:]
        else:
            W=np.outer(du.mean(axis=0),dA)
        # Direct change in parental mass contributes through the denominator.
        W-=(share.T@(share@X))/len(share)
        J=RATE*(self.M@(u[:,None]*X+f[:,None]*W)-X)
        if self.tau:
            J=np.vstack([J,(dEq[0]*dA-V[-1])/self.tau])
        return rate,J

    def residual(self,y,V=None,record=None):
        """Averaged velocity for P=0, change after one full year otherwise."""
        if not self.P:
            return self.rate(y,self.level[::2],V)
        x=y.copy()
        Z=None if V is None else V.copy()
        for j in self.half:
            if record is not None:
                record.append(x[:self.n].copy())
            k,J=self.rate(x,self.level[j:j+1],Z)
            mid=None if Z is None else Z+.5*self.h*J
            k,J=self.rate(x+.5*self.h*k,self.level[j+1:j+2],mid)
            x+=self.h*k
            if Z is not None:
                Z+=self.h*J
        return x-y,None if Z is None else Z-V

    def solve(self):
        y=self.start()
        y[:self.n]/=y[:self.n].sum()
        # Eliminate a component with appreciable mass by imposing sum(df)=0.
        pivot=int(y[:self.n].argmax())
        keep=np.arange(len(y))!=pivot
        B=np.eye(len(y))[:,keep]
        B[pivot]=-B[:self.n].sum(axis=0)
        assert np.all(B[:self.n].sum(axis=0)==0.)
        for step in range(12):
            r,J=self.residual(y,B)
            err=np.max(abs(r))
            if step==0:
                start_error=err
            if err<2.e-12:
                break
            y-=B@solve(J[keep],r[keep])
        assert err<2.e-12 and min(y[:self.n])>-1.e-11
        assert abs(sum(y[:self.n])-1)<1.e-11
        # Compare derivatives of the whole velocity or return map.
        tests=[]
        rng=np.random.default_rng(20261217)
        for _ in range(3):
            v=rng.normal(size=len(y))
            v[:self.n]*=y[:self.n]
            v[:self.n]-=v[:self.n].sum()*y[:self.n]
            v/=np.linalg.norm(v)
            h=1.e-7
            fd=(self.residual(y+h*v)[0]-self.residual(y-h*v)[0])/(2*h)
            analytic=J@v[keep]
            tests.append(np.linalg.norm(fd-analytic)/np.linalg.norm(analytic))
        eig=eigvals(J[keep])
        if self.P:
            modulus=np.abs(1.+eig)
            e=np.log(modulus)/self.P
            mult=modulus.max()
        else:
            e=eig.real
            mult=None
        track=[]
        self.residual(y,record=track)
        if not track:
            track=[y[:self.n]]
        by_phase=[stats(self.a,f) for f in track]
        assert max(tests)<2.e-6
        row=dict(**self.config,iterations=step,initial_error=start_error,residual=err,
                 min_mass=y[:self.n].min(),derivative_error=max(tests),
                 largest_rate=e.max(),multiplier=mult,years_to_e_fold=-1./e.max()/self.P if self.P else None,
                 min_split=min(r["split"] for r in by_phase),
                 min_valley=min(r["valley"] for r in by_phase),
                 min_pol=min(r["pol"] for r in by_phase),max_pol=max(r["pol"] for r in by_phase),
                 phase0_mean=by_phase[0]["end_mean"])
        return row,y[:self.n]


def run(folder):
    folder.mkdir(exist_ok=True,parents=True)
    results,distributions=[],[]
    for cells in (200,400):
        for P,m,tau,pooled in [(0,.36,0,False),(0,.15,0,False),(0,.36,0,True),
                               (0,.36,.25,False),(.25,.36,0,False),(1,.36,0,False),
                               (1,.15,0,False),(1,.36,.25,False)]:
            nodes=cells//200*(64 if P else 256)
            model=Surface(cells,nodes,P,m,tau,pooled)
            r,y=model.solve()
            print(cells,P,m,tau,r["rule"],r["iterations"],r["min_pol"],r["largest_rate"],
                  r["derivative_error"],r["residual"],flush=True)
            r["trial"]=len(results)+1
            results.append(r)
            distributions.extend(dict(trial=r["trial"],shade=a,mass=f) for a,f in zip(model.a,y))
    write_csv(folder/"stability.csv",results)
    write(folder/"stable_density.csv.gz",distributions)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=ROOT)
    run(ap.parse_args().out)
