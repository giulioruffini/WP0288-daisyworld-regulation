"""Keep the paper's simultaneous replacement and allow recruitment to resume."""
import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CODE = PROJECT/"src"/"daisyworld"
ANNEX = HERE.parent/"fast_cycles"
ARCHIVE = CODE/"data"/"gray"
sys.path[:0] = [str(ANNEX),str(CODE)]
from gray_cycles import test_copy
import switch as sw
import exposure_inputs as inputs

SEEDS = range(7,107)
STEPS = 46*sw.PERIOD
LAST = 18*sw.PERIOD
TARGET = sw.TOPT


def digest(a):
    return hashlib.sha256(a.astype("<f8").tobytes()).hexdigest()


def starting(seed, history, *, amplitude=sw.AMP, noisy=True, period=sw.PERIOD,
             n=sw.N, length=STEPS, standard_draws=False):
    """Preserve the exact random stream, even for discarded draws."""
    rng = np.random.default_rng(seed)
    rng.normal(sw.OPT,.02,sw.N)
    err = sw.weather(rng.normal(0,1,length),None)
    t = np.arange(length)
    delay = 420 if history=="late" else 0
    strength = amplitude if history=="full" else amplitude*np.clip((t-delay)/(840-delay),0,1)
    wave = inputs.sine() if period == 30 and length == inputs.STEPS else np.sin(2*np.pi*t/period)
    levels = (sw.L0+strength*wave)*(1+noisy*err)
    # Some auxiliary rules reuse seeds 7 through 106 with a different
    # number of draws. Only opt in for the original replacement schedule.
    paired = 12001 <= seed < 12101 or (standard_draws and seed in SEEDS)
    if paired and length == inputs.STEPS and n == inputs.N and sw.D == inputs.D:
        rng = inputs.Mutations(rng, seed)
    return np.full(n,sw.OPT),levels,rng


def evaluate(a,seed):
    state = sw.snapshot(a,0)
    t = test_copy(a,seed)
    return dict(mean=state["mean"],sd=state["sd"],split=state["split"],
                gray=state["returned"],measured=t["measured"],rapid=t["passed"],
                initial=t.get("initial"),one=t.get("first"),two=t.get("after"))


def simulate(a,levels,rng,seed,*,tail=LAST,update=sw.update,checkpoints=(),
             evaluate_copy=evaluate,mutation=True,period=None):
    """No births, deaths or draws on an ineligible update. Light advances."""
    n=len(levels)
    assert 0<tail<=n
    t=np.empty(n)
    missed=np.zeros(n,dtype=bool)
    report={}
    for i,level in enumerate(levels):
        v=update(a,level,rng,mutation)
        if v is None:
            missed[i]=True
            v=(sw.S*level*(1-a.mean())/sw.SIG)**.25
        t[i]=v
        if i+1 in checkpoints:
            mid=evaluate_copy(a,seed)
            for k in ("split","sd","measured","rapid","two"):
                report[k+str(i+1)]=mid[k]
            report["miss"+str(i+1)]=int(missed[:i+1].sum())
    record=evaluate_copy(a,seed)
    j=np.flatnonzero(missed)
    m=np.diff(np.r_[False,missed,False].astype(int))
    longest=int(np.max(np.flatnonzero(m==-1)-np.flatnonzero(m==1),initial=0))
    k=int(j[0]) if len(j) else n
    fixed=(sw.S*levels[-tail:]*(1-sw.OPT)/sw.SIG)**.25
    def rms(x): return float(np.mean((x-TARGET)**2)**.5)
    extra={}
    if period:
        phase=np.exp(2j*np.pi*np.arange(tail)/period)
        extra.update(swing_removed=1-abs(phase@(t[-tail:]-t[-tail:].mean()))/
                     abs(phase@(fixed-fixed.mean())))
    return dict(steps=n,first_miss=k,strict=int(k==n),missed=int(missed.sum()),
                longest=longest,last_miss=int(j[-1])+1 if len(j) else 0,
                tail=tail,tail_missed=int(missed[-tail:].sum()),
                tail_clear=int(not missed[-tail:].any()),rms=rms(t[-tail:]),
                fixed_rms=rms(fixed),sha256=digest(a),**record,**report,**extra)


def main_history(seed):
    rows=[]
    for history in ("gradual","late","full"):
        a,levels,rng=starting(seed,history,standard_draws=True)
        r=simulate(a,levels,rng,seed,checkpoints=(420,840,870,1110))
        rows.append(dict(seed=seed,history=history,arm="exposure",**r))
        if not r["strict"] or history=="full":
            continue
        rng=np.random.default_rng([288,seed,202])
        for _ in range(sw.LENGTH):
            if sw.update(a,sw.L0,rng,True) is None:
                raise RuntimeError("Unexpected interruption in steady light")
        assert sw.snapshot(a,sw.LENGTH)["returned"]==1
        for arm,seq in (("restore",levels),("abrupt",levels[-LAST:])):
            rng=np.random.default_rng([288,seed,203])
            checks=(30,90,270) if arm=="abrupt" else (420,840,870,1110)
            r=simulate(a.copy(),seq,rng,seed,checkpoints=checks)
            rows.append(dict(seed=seed,history=history,arm=arm,**r))
    return rows


def fast_history(seed):
    rows=[]
    for amp in (.28,.36,.63):
        for history in ("gradual","full"):
            for p in (5,10,30):
                if amp==.28 and history=="gradual":continue
                a,l,rng=starting(seed,history,amplitude=amp,noisy=False,period=p,standard_draws=True)
                r=simulate(a,l,rng,seed,period=p,checkpoints=(60,720))
                rows.append(dict(seed=seed,history=history,amplitude=amp,period=p,**r))
    return rows


def switches(seed):
    sys.path.insert(0,str(HERE.parent/"dynamics"))
    from history_control import starts, STREAM
    _,states=starts(seed)
    rows=[]
    for amp in (.36,.63):
        for p in (12,30):
            levels=sw.L0+amp*np.sin(2*np.pi*np.arange(sw.LENGTH)/p)
            for arm,x in states.items():
                a=x.copy()
                rng=np.random.default_rng([288,seed,STREAM])
                r=simulate(a,levels,rng,seed,period=p,tail=1800,checkpoints=(30,300,600,1380))
                rows.append(dict(seed=seed,arm=arm,amplitude=amp,period=p,**r))
    return rows


def run(fn,jobs,dest,workers,interval=10):
    start=time.monotonic()
    if dest.exists():raise FileExistsError(dest)
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,batch in enumerate(pool.map(fn,jobs),1):
            rows.extend(batch)
            if i%interval==0 or i in (1,len(jobs)):
                print(f"{time.monotonic()-start:.1f} s, {i}/{len(jobs)} jobs, {len(rows)} rows",flush=True)
    dest.parent.mkdir(exist_ok=True,parents=True)
    sw.write_csv(dest,rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("histories","fast","switches"))
    parser.add_argument("destination",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    fn={"histories":main_history,"fast":fast_history,"switches":switches}[args.study]
    seeds=list(SEEDS)
    if args.study=="switches":
        with (ARCHIVE/"status.csv").open() as f:
            seeds=[int(z["seed"]) for z in csv.DictReader(f) if z["history"]=="gradual"
                   and int(z["established"])]
        assert len(seeds)==83
    run(fn,seeds[:args.limit],args.destination,args.workers)
