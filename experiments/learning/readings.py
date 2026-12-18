"""Repeat the longitudinal test with all ten temperature readings and age controls.

Every test uses a copy. Nothing done in a test can alter a continuing population.
The random streams are those of src/daisyworld/learning.py. The added controls
receive the random part of the light signal but never its sinusoidal component.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from io import TextIOWrapper
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CODE = ROOT/"src/daisyworld"
sys.path.insert(0, str(CODE))
from switch import AMP, D, K, LENGTH, L0, N, OPT, PERIOD, Q, TOPT, update, weather
from binary import load_csv
from rechallenge import match_mean

UNIT = N//D
END = 46*PERIOD
WITHDRAW = np.array([1, 2, 3, 6, 12, 18, 24, 36, 48, 60, 90, 120, 180, 240, 300, 360])*UNIT
EXPOSE = np.arange(2*PERIOD, END+1, 2*PERIOD)
DATES = set(np.r_[0, EXPOSE, END+WITHDRAW, END+LENGTH+EXPOSE])
assert UNIT == 10 and len(DATES) == 63


def local_response(x):
    """Check the slope and drift in the supplement directly on a prepared population."""
    center = x.mean()
    assert abs(center-OPT)<1e-12
    offset = x-center
    third = (offset**3).mean()
    variance = (offset**2).mean()
    r = D/N

    def change(dT):
        weights = 1-K*(dT-Q*offset)**2
        assert weights.min()>0
        return r*(offset*weights).sum()/weights.sum()

    drift = change(0.)
    h = 1.e-4
    slope = (change(h)-change(-h))/(2*h)
    denominator = 1-K*Q**2*variance
    assert abs(drift + r*K*Q**2*third/denominator)<1.e-14
    assert abs(slope - 2*r*K*Q*variance/denominator)<1.e-11
    return dict(test_m3=third, drift=drift, slope=slope)


def probe(a, seed, arm, t, *, paired=False):
    """Return scores at fixed deadlines under one set of 32 steps and 16 constant trials."""
    row = dict(seed=seed, arm=arm, lifetime=t//UNIT, spread=a.std(), prep=0)
    x = a.copy()
    # Each protocol uses its original preparation and independent random streams.
    prep, level, noise = (202,4711,4712) if paired else (4911,4912,4913)
    rng = np.random.default_rng([288,seed,prep])
    for i in range(3 if paired else 10):
        if update(x, L0, rng, paired) is None:
            return row
        row["prep"] += 1
    if paired:
        x, _ = match_mean(x)
        row.update(local_response(x))
    row.update(test_mean=x.mean(), test_sd=x.std())
    if (x<.5).any() and (x>=.5).any():
        row.update(dark=x[x<.5].mean(), light=x[x>=.5].mean())
    sizes = np.random.default_rng([288, seed, level]).uniform(.08, .16, 16)
    residual = np.empty((3, len(sizes), 10))
    for j, u in enumerate(sizes):
        for k, shift in enumerate((-u,u,0.)):
            y = x.copy()
            rng = np.random.default_rng([288, seed, noise, j])
            for i in range(10):
                value = update(y, L0*(1+shift), rng, False)
                if value is None:
                    raise RuntimeError(f"Trial stopped at {seed=} {arm=} {t=} {j=} {k=} {i=}")
                if i==0 and paired:
                    assert abs(value - TOPT*(1+shift)**.25)<1e-10
                residual[k,j,i] = value-TOPT
    for name, y in (("step",residual[:2].reshape(-1,10)),("steady",residual[2])):
        for i in (range(10) if paired else (0,1,2,9)):
            row[f"{name}{i}"] = np.sqrt(np.mean(y[:,i]**2))
        row[f"{name}_bias"] = y[:,9].mean()
        row[f"{name}_sd"] = y[:,9].std()
    row["dim_bias"] = residual[0,:,9].mean()
    row["bright_bias"] = residual[1,:,9].mean()
    return row


def run_one(seed):
    rows = []
    for arm, amplitude in (("cycles", AMP),("control",0.)):
        rng = np.random.default_rng(seed)
        rng.normal(OPT,.02,N)  # Identical founders, preserving the archived random stream.
        a = np.full(N,OPT)
        j = np.arange(END)
        noise = weather(rng.normal(0,1,END), None)
        ramp = amplitude*np.clip(j/(28*PERIOD),0,1)
        light = (L0+ramp*np.sin(2*np.pi*j/PERIOD))*(1+noise)
        rows.append(probe(a,seed,arm,0))
        for t,level in enumerate(np.r_[light, np.full(LENGTH,L0),light]):
            if t==END:
                rng = np.random.default_rng([288,seed,202])
            if t==END+LENGTH:
                rng = np.random.default_rng([288,seed,203])
            if update(a, level, rng, True) is None:
                assert arm=="cycles" and t>=END+LENGTH
                break
            if t+1 in DATES:
                rows.append(probe(a,seed,arm,t+1))
    return rows


def matched_dates(seed):
    """Equal initial albedo at the two exposure dates."""
    from switch import start
    rows = []
    def visit(step, a):
        if step == 26*PERIOD:
            rows.append(probe(a,seed,"cycles",step,paired=True))
    final, *_, end = start(seed,"gradual",identical=True,observe=visit)
    assert final is not None and end==END and len(rows)==1
    rows.append(probe(final,seed,"cycles",end,paired=True))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test",choices=["course","matched"])
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.test == "course":
        seeds = [int(r["seed"]) for r in load_csv(CODE/"data/gray/status.csv")
                 if r["history"]=="gradual" and r["established"]=="1"]
        assert len(set(seeds))==len(seeds)==83
        run = run_one
    else:
        source = HERE.parent/"studies/more_starts/survival.csv"
        seeds = [int(r["seed"]) for r in load_csv(source)
                 if r["history"]=="gradual" and r["complete"]=="1"]
        assert len(set(seeds))==len(seeds)==935
        run = matched_dates
    if args.out.suffix!=".gz":
        parser.error("Use a new .csv.gz output file")
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("xb") as raw, \
            gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as zipped, \
            TextIOWrapper(zipped,encoding="utf-8",newline="") as stream:
        writer = None
        for n,batch in enumerate(pool.map(run,seeds),1):
            if writer is None:
                keys = list(dict.fromkeys(k for r in batch for k in r))
                writer = csv.DictWriter(stream,fieldnames=keys,lineterminator="\n")
                writer.writeheader()
            writer.writerows(batch)
            stream.flush()
            if n==1 or n%25==0 or n==len(seeds):
                print(f"{n} of {len(seeds)} pairs",flush=True)


if __name__=="__main__":
    main()
