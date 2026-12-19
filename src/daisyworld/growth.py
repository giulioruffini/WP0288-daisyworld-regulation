"""Record the environment of the exact-gray runs and evaluate rare fixed shades.

A rare shade is a test of the environment. It never replaces a resident or
alters the light, albedo, mean reproductive weight or demographic draws.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from pathlib import Path

import numpy as np

from switch import D, HERE, K, L0, N, OPT, PERIOD, Q, TOPT, start, update, write_csv

WINDOWS = {"early":slice(0,3*PERIOD), "seasonal":slice(28*PERIOD,46*PERIOD),
           "constant":slice(46*PERIOD,64*PERIOD)}
HALF_WIDTHS = (.1,.2,.25,.3)
GRID = np.linspace(0.,1.,1001)


def record(job):
    key, expected, temperature, final = job
    history, seed = key.split("_")
    env,scores,groups=[],[],[]
    def observe(j,a):
        if j>=28*PERIOD:
            light=a>=.5
            groups.append((light.mean(),a[~light].mean(),a[light].mean()))

    a, _, _, _, _, _ = start(int(seed),history,identical=True,observations=env,
                             season_scores=scores,observe=observe)
    np.testing.assert_array_equal(a,expected)
    observe(46*PERIOD,a)
    groups=np.array(groups)
    assert groups.shape==(18*PERIOD+1,3) and np.isfinite(groups).all()
    p,d,l=groups.T
    overall=np.r_[np.array(env)[-18*PERIOD:,0],a.mean()]
    np.testing.assert_allclose((1-p)*d+p*l,overall,rtol=0,atol=1.e-14)
    np.testing.assert_array_equal(np.array(env)[-18*PERIOD:,1],temperature)
    rng=np.random.default_rng([288,int(seed),202])
    for _ in range(18*PERIOD):
        value=update(a,L0,rng,True,observations=env)
        if value is None:
            raise RuntimeError(f"Unable to continue {key} at mean light")
    np.testing.assert_array_equal((a.mean(),a.std()),final)
    assert len(env)==64*PERIOD
    assert len(scores)==46
    return key,np.asarray(env),scores,groups


def jobs(data):
    with gzip.open(data/"trace.csv.gz","rt") as source:
        ends={r["history"]+"_"+r["seed"]:(float(r["mean"]),float(r["sd"]))
              for r in csv.DictReader(source)
              if r["arm"]=="constant" and int(r["generation"])==18*PERIOD}
    assert len(ends)==108
    with np.load(data/"trajectories.npz") as original:
        for key in ends:
            yield key,original[key+"_population"],original[key+"_T"],ends[key]


def log_growth(environment, shades):
    """Log frequency multiplier in the limit of a vanishing test lineage.

    Rows are pre-replacement environments and columns are test shades.
    The weight ratio is a derivative of offspring share at zero frequency.
    A finite parent probability must include the lineage in the denominator.
    """
    albedo, temperature, mean_weight = environment.T
    z=(temperature[:,None]-TOPT)+Q*(albedo[:,None]-np.atleast_1d(shades))
    weight=np.maximum(0.,1-K*z*z)
    # log1p avoids loss of precision near a multiplier of one.
    return np.log1p(D/N*(weight/mean_weight[:,None]-1)),weight==0


def compare(env,width):
    x,clipped=log_growth(env,OPT+np.array([-width,0.,width]))
    d,m,l=x.mean(axis=0)
    gap=x[:,1]-.5*(x[:,0]+x[:,2])
    outside=clipped[:,0]|clipped[:,2]
    # The midpoint always has the larger log multiplier inside the
    # positive part of the reproductive curve.
    assert (gap[~outside]>0).all()
    loss=gap[outside].sum()/len(env)
    gain=gap[~outside].sum()/len(env)
    np.testing.assert_allclose(loss+gain,m-.5*(d+l),atol=1e-13)
    return dict(half_width=width, dark=d,gray=m,light=l,gray_gap=gap.mean(),
                clipped=outside.sum(),steps=len(gap),clipped_gap=loss,unclipped_gap=gain,
                both_better=int(d>m and l>m), gray_better=int(m>d and m>l))


def first_streak(events,n):
    """First season of the first qualifying sequence. Seasons start at 1."""
    streak=0
    for j,event in enumerate(events,1):
        streak=streak+1 if event else 0
        if streak==n:
            return j-n+1
    return None


def onsets(env,scores,width):
    x,_=log_growth(env[:46*PERIOD],OPT+np.array([-width,0.,width]))
    d,m,l=x.reshape(46,PERIOD,3).mean(axis=1).T
    for n in (1,3,5):
        yield dict(half_width=width,consecutive=n,
                   split=first_streak(scores>.35,n),
                   gray_loss=first_streak(m<.5*(d+l),n),
                   both_better=first_streak((m<d)&(m<l),n))


def evaluate(data,out):
    tests=[]
    curves=[]
    timing=[]
    with (data/"season_scores.csv").open() as source:
        scores={r[0]:np.array(r[1:],dtype=float) for r in list(csv.reader(source))[1:]}
    with np.load(data/"growth.npz") as archive:
        assert len(archive)==108
        keys=archive.files.copy()
        assert set(keys)==set(scores)
        for key in keys:
            history,seed=key.split("_")
            env=archive[key]
            for width in HALF_WIDTHS:
                for times in onsets(env,scores[key],width):
                    timing.append(dict(history=history,seed=seed,**times))
            series=[]
            for name,interval in WINDOWS.items():
                sample=env[interval]
                for width in HALF_WIDTHS:
                    tests.append(dict(history=history,seed=seed,period=name,**compare(sample,width)))
                series.append(log_growth(sample,GRID)[0].mean(axis=0))
            curves.append(series)
    write_csv(out/"growth.csv",tests)
    write_csv(out/"onset.csv",timing)
    np.savez_compressed(out/"profiles.npz",grid=GRID,values=np.stack(curves),
                        windows=np.array(list(WINDOWS)),keys=np.array(keys))
    for name in WINDOWS:
        for width in HALF_WIDTHS:
            rows=[r for r in tests if r["half_width"]==width and r["period"]==name]
            gaps=np.array([r["gray_gap"] for r in rows])
            print(name,width,"both",sum(r["both_better"] for r in rows),"gray",
                  sum(r["gray_better"] for r in rows),"gap",np.quantile(gaps,[0,.5,1]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--data",type=Path,default=HERE/"data/gray")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    scores=args.out.with_name("season_scores.csv")
    motion=args.out.with_name('seasonal_groups.npz')
    for output in (args.out,scores,motion):
        if output.exists():
            raise FileExistsError(output)
    series,groups={},{}
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for key,env,profile,measurements in pool.map(record,jobs(args.data)):
            series[key]=env
            groups[key]=measurements
            rows.append(dict(key=key,**{f"season_{t}":s for t,s in enumerate(profile,1)}))
    assert len(series)==108
    np.savez_compressed(args.out,**series)
    write_csv(scores,rows)
    np.savez_compressed(motion,**groups)
    print("Verified",len(series),"replays at both boundaries.")


if __name__=="__main__":
    main()
