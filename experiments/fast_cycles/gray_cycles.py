"""Change the cycle period from the first update of an exactly gray surface.

Use the article's simultaneous replacements, stop at zero reproductive weight,
and hold elapsed exposure, amplitude schedule and random streams fixed within
each comparison. No run inherits a shade distribution from an earlier exposure.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "src" / "daisyworld"
sys.path.insert(0, str(CODE))
from switch import N, L0, OPT, S, SIG, TOPT, weather, update, snapshot, distribution

LENGTH, RISE = 1380, 840
PERIODS = (5, 10, 30)
# Amplitude in model units, updates to full amplitude, weather.
CONDITIONS = ((.36, RISE, 0), (.36, 0, 0), (.15, 0, 0), (.30, RISE, 0),
              (.63, RISE, 0), (.63, RISE, 1))
# A follow-up isolates fast forcing at a constant amplitude near the
# gray surface's reproductive limit. No preparatory interval or rise.
CONSTANT = tuple((v/100., 0, 0) for v in range(25, 31))
REF = CODE / "data" / "gray" / "status.csv"


def test_copy(a, seed):
    """The two-update test used for the sequential runs, with no mutation."""
    b = a.copy()
    rng = np.random.default_rng([288, seed, 52088])
    for _ in range(10):
        if update(b, L0, rng, False) is None:
            return dict(measured=0, passed=0)
    traces = []
    for sign in (-1, 1):
        x = b.copy()
        level = L0*(1.+.12*sign)
        rng = np.random.default_rng([288, seed, 52089])
        readings = [(S*level*(1.-x.mean())/SIG)**.25]
        for _ in range(2):
            if update(x, level, rng, False) is None:
                return dict(measured=0, passed=0)
            readings.append((S*level*(1.-x.mean())/SIG)**.25)
        traces.append(readings)
    initial, first, after = np.sqrt(np.mean((np.array(traces)-TOPT)**2, axis=0))
    return dict(measured=1, initial=initial, first=first, after=after,
                passed=int(after <= .5*initial))


def simulate(args):
    amp, rise, noisy, period, seed = args
    rng = np.random.default_rng(seed)
    # Match the founding and weather draws even when we discard their effects.
    rng.normal(OPT, .02, N)
    a = np.full(N, OPT)
    err = weather(rng.normal(0, 1, LENGTH), None)
    t = np.arange(LENGTH)
    strength = amp*np.clip(t/rise, 0, 1) if rise else amp
    levels = (L0 + strength*np.sin(2*np.pi*t/period))*(1+noisy*err)
    row = dict(amplitude=amp, rise=rise, weather=noisy, period=period, seed=seed)
    end_scores = []
    traces = []
    for j, level in enumerate(levels):
        v = update(a, level, rng, True)
        if v is None:
            return dict(**row, steps=j, completed=0)
        if j >= LENGTH-30:
            end_scores.append(distribution(a)[0])
            traces.append(v)
    # Thirty updates span a whole number of cycles at each period. The last
    # thirty histograms include all phases and are scored after replacement.
    end = snapshot(a, LENGTH)
    fixed = (S*levels[-30:]*(1.-OPT)/SIG)**.25
    return dict(**row, steps=LENGTH, completed=1, split=end['split'],
                all30=int(min(end_scores)>.35), split_count=sum(v>.35 for v in end_scores),
                sd=end['sd'], mean=end['mean'], gray=end['returned'],
                living_rms=np.sqrt(np.mean((np.asarray(traces)-TOPT)**2)),
                fixed_rms=np.sqrt(np.mean((fixed-TOPT)**2)),
                sha256=sha256(a.astype("<f8").tobytes()).hexdigest(), **test_copy(a, seed))


def check(rows, conditions):
    assert len(rows)==len(conditions)*len(PERIODS)*100
    selected = set(rows[['amplitude','rise','weather']].itertuples(index=False,name=None))
    assert selected==set(conditions)
    assert not rows.duplicated(['amplitude','rise','weather','period','seed']).any()
    assert rows.completed.eq(rows.steps==LENGTH).all()
    assert rows['split'].isna().equals(rows.completed==0)
    assert rows.after.notna().equals(rows.measured==1)
    assert (rows.passed.fillna(0)==(rows.after<=.5*rows.initial)).all()
    assert rows.all30.fillna(0).eq(rows.split_count==30).all()
    ref = pd.read_csv(REF).query('history=="gradual"').set_index('seed').sort_index()
    old = rows.query('weather==1 and period==30').set_index('seed').sort_index()
    if conditions == CONDITIONS:
        assert old.index.equals(ref.index)
        assert old.steps.equals(ref.steps) and old.completed.equals(ref.established)
        assert old.sha256.fillna('-').equals(ref.sha256.fillna('-'))
    s5, s10 = [np.sin(2*np.pi*np.arange(10)/p) for p in (5,10)]
    np.testing.assert_allclose(np.sort(s5),np.sort(s10),atol=1.e-14)
    groups = rows.groupby(['amplitude','rise','weather','period'],sort=False)
    assert groups.size().eq(100).all()
    for col in ('completed','split','all30','measured','passed'):
        assert rows[col].dropna().isin((0,1)).all()
    tab = groups[['completed','split','all30','measured','passed','gray']].sum().astype(int)
    tab['median_error'] = groups.after.median().round(3)
    print(tab.to_string())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--constant',action='store_true',help="Test a constant amplitude from the first update.")
    args = p.parse_args()
    conditions = CONSTANT if args.constant else CONDITIONS
    if args.check:
        check(pd.read_csv(args.file,float_precision='round_trip'), conditions)
    else:
        if args.file.exists():
            raise FileExistsError("Use a new path.")
        seeds = sorted(pd.read_csv(REF).query('history=="gradual"').seed.tolist())
        jobs = [(*c,period,seed) for c in conditions for period in PERIODS for seed in seeds]
        data = []
        with ProcessPoolExecutor(args.workers) as pool:
            for i, record in enumerate(pool.map(simulate, jobs),1):
                data.append(record)
                if i%100==0:
                    b = data[-100:]
                    print(jobs[i-1][:-1], *(sum(x.get(k,0) for x in b)
                          for k in ('completed','split','all30','passed')),flush=True)
        rows = pd.DataFrame(data)
        rows.to_csv(args.file,index=False)
        check(rows, conditions)
