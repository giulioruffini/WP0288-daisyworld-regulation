"""Check the derivative of the expected one-update albedo response to temperature."""
import argparse
from pathlib import Path
import numpy as np

from binary import load_csv
from switch import D, HERE, K, N, OPT, Q, TOPT, write_csv

R = D/N


def response(sd, mean):
    assert Q*max(mean,1-mean)<1/np.sqrt(K)
    var=sd**2
    return 2*R*K*Q*var/(1-K*Q**2*var)


def derivative(a, eps=1.e-4):
    # Compute expected abundance change directly at two nearby temperatures.
    def expected(t):
        m=a.mean()
        temp = t+Q*(m-a)
        w=np.maximum(0,1-K*(temp-TOPT)**2)
        assert w.min()>0
        return R*(np.sum(w*a)/np.sum(w)-m)
    return (expected(TOPT+eps)-expected(TOPT-eps))/(2*eps)


def check_derivative(a):
    analytic=response(a.std(), a.mean())
    numeric=derivative(a)
    err=abs(analytic-numeric)
    assert err<2.e-11
    return err


def evaluate(data,out):
    if out.exists():
        raise FileExistsError(out)
    trials=load_csv(data/"outcomes.csv")
    points=[]
    errors=[check_derivative(np.full(N,OPT))]
    with np.load(data/"trajectories.npz") as archive:
        for record in trials:
            if record["complete"]!="1":
                continue
            h,s,arm=record["history"],record["seed"],record["arm"]
            if arm=="constant":
                a=archive[f"{h}_{s}_population"]
                errors.append(check_derivative(a))
                points.append(dict(history=h, seed=s, stage="assembled",
                                   sd=float(a.std()), mean=float(a.mean()),
                                   derivative=float(response(a.std(),a.mean()))))
            mu,sd=float(record["mean"]),float(record["sd"])
            points.append(dict(history=h, seed=s, stage=arm, sd=sd, mean=mu,
                               derivative=response(sd,mu)))
    assert len(errors)==109
    # Cover all reported means and variances independently using test distributions.
    for m in (.2,.5,.63,.79):
        for sd in (0.,.03,.12,.19):
            errors.append(check_derivative(np.repeat([m-sd,m+sd],N//2)))
    print("Maximum discrepancy (per K)",max(errors))
    write_csv(out,points)
    for name in dict.fromkeys(r['stage'] for r in points):
        x=[r['derivative'] for r in points if r['stage']==name]
        print(name,len(x),np.quantile(x,[.25,.5,.75]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--data",type=Path,default=HERE/"data/gray")
    args=parser.parse_args()
    evaluate(args.data,args.out)
