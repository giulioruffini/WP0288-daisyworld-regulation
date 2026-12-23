"""Follow the communication tests under the original stopping rule.

These are follow-up comparisons after inspection of the two-cycle results.
The longer tests sample six starts per archived population. The period
comparison uses independently evolved pairs at ten starts per population.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from gzip import compress
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import cohorts as archive
from tables import check_csv_bytes
import feedback_history as history

HERE = Path(__file__).parent
N, D = 8000, 800
L0, T0 = 1.26, 295.5
PERIODS = 20, 30, 40, 60, 100


def update(x, light, rng, communicate=True, mutate=True):
    """Stop before any replacement when there is no eligible parent."""
    shade = x.mean()
    T = (917.*light*(1.-shade)/5.67e-8)**.25
    A = shade if communicate else archive.GRAY
    base = T if communicate else (917.*light*(1.-A)/5.67e-8)**.25
    weights = (1.-.003265*(base+20.*(A-x)-T0)**2).clip(min=0.)
    total = weights.sum()
    if total < 1.e-9:
        assert not weights.any()
        return T, False
    empty = rng.choice(N,D,replace=False)
    parents = rng.choice(N,D,replace=True,p=weights/total)
    noise = rng.normal(0.,.008,D)
    x[empty] = np.clip(x[parents]+noise,0.,1.) if mutate else x[parents]
    return T, True


def test(a, seed, phase, mode, period, key, cycles, mutation):
    x = a.copy()
    rng = np.random.default_rng(key)
    light = L0 + .36*np.sin(2*np.pi*np.arange(period)/period)
    out = []
    for c in range(1,cycles+1):
        y = []
        for j in range(period):
            T, success = update(x, light[(phase+j)%period], rng, mutate=mutation)
            if not success:
                break
            y.append(T)
        err = np.mean((np.array(y)-T0)**2)**.5 if len(y)==period else np.nan
        out.append((seed,phase,mode,period,int(mutation),c,len(y),err,x.std()))
        if len(y)<period:
            break
    return out


def long_check(sources):
    out = []
    for src in sources:
        seed, name = src["seed"],src["signal"]
        last = []
        history.recover(src, final_cycle=last)
        assert len(last)==30
        for phase in range(1+seed%5,31,5):
            for mutation in (0,1):
                out.extend(test(last[phase-1], seed, phase, name, 30,
                                [288,seed,phase,71002],40,mutation))
    return out


def duration_check(job):
    period, seed = job
    out = []
    for mode in ("closed","separate"):
        x = np.full(N,archive.GRAY)
        rng = np.random.default_rng([288,seed,period,71003])
        for t in range(46*period):
            L = L0 + .36*min(1.,t/(28*period))*np.sin(2*np.pi*t/period)
            _, ok = update(x,L,rng,mode=="closed")
            if not ok:
                raise RuntimeError(f"Exposure interrupted at {period=} {seed=} {mode=} {t=}")
            if t>=45*period and (t+1)%(period//10)==0:
                phase=(t+1)%period
                out.extend(test(x,seed,phase,mode,period,[288,seed,period,phase,71004],1,1))
    return out


def export(rows, args, name):
    frame=pd.DataFrame(rows,columns="seed phase evolution period mutation cycle completed rms sd".split())
    raw=frame.to_csv(index=False,float_format="%.12g",lineterminator="\n").encode()
    file=args.out/(name+".csv.gz")
    if args.write:
        with file.open("xb") as stream:
            stream.write(compress(raw,mtime=0))
    check_csv_bytes(file, raw)
    print(name,len(frame),sha256(raw).hexdigest(),flush=True)
    return frame


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=archive.PROJECT)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--out",type=Path,default=HERE/"data")
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--part",choices=["both","long","periods"],default="both")
    args=parser.parse_args()
    archive.args=args
    if args.part in ("both","periods"):
        tasks=[(p,seed) for p in reversed(PERIODS) for seed in range(1,21)]
        with ProcessPoolExecutor(args.workers) as pool:
            rows=[row for block in pool.map(duration_check,tasks) for row in block]
        df=export(rows,args,"period_starts")
        print(df.rms.isna().groupby([df.period,df.evolution]).sum(),flush=True)
    if args.part in ("both","long"):
        exp=archive.experiment("temperature/data/histories.csv")
        exp=exp[exp.series.eq("sine") & exp.signal.isin(["closed","separate"])]
        jobs=[block.to_dict("records") for _,block in exp.groupby("seed")]
        assert len(jobs)==100 and all(len(g)==2 for g in jobs)
        rows=[]
        with TemporaryDirectory() as work:
            (Path(work)/"switch.py").write_bytes(archive.blob("src/daisyworld/switch.py").read())
            with ProcessPoolExecutor(args.workers,initializer=history.setup,initargs=(work,)) as pool:
                for n,block in enumerate(pool.map(long_check,jobs),1):
                    rows.extend(block)
                    if n%10==0:
                        print(n,"of 100 pairs",flush=True)
        df=export(rows,args,"long_starts")
        print(df.rms.isna().groupby([df.mutation,df.evolution]).sum())


if __name__=="__main__":
    main()
