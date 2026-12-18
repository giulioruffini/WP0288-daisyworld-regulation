"""Follow the constant-amplitude example and vary the initial phase in new runs.

We selected 0.28 after inspecting the constant-amplitude grid. For the new
cohort the 100 phases are the midpoints of equal intervals around a cycle.
All counts use the number started, including any interrupted histories.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from gray_cycles import LENGTH, PERIODS, REF, L0, N, OPT, update, snapshot, test_copy
from switch import S, SIG, TOPT

AMPLITUDE = .28
AGES = (0, 3, 6, 12, 24, 48, 72, 96, 120, 138)


def run(job):
    seed, period, phase = job
    rng = np.random.default_rng(seed)
    rng.standard_normal(N+LENGTH)  # Stream position after founding and weather.
    a = np.full(N, OPT)
    level = L0 + AMPLITUDE*np.sin(2*np.pi*np.arange(LENGTH)/period + 2*np.pi*phase)
    times = (10*np.array(AGES)).tolist() if phase==0 and seed<=106 else [LENGTH]
    common = dict(seed=seed, period=period, phase=phase)
    observations = []
    end = []
    for j in range(LENGTH+1):
        if j in times:
            state = snapshot(a, j)
            observations.append(dict(**common, steps=j, interrupted=0,
                                     split=state['split'], sd=state['sd'], mean=state['mean'],
                                     **test_copy(a, seed)))
        if j==LENGTH:
            break
        if j>=LENGTH-30:
            end.append((a.mean(), (S*level[j]*(1.-a.mean())/SIG)**.25))
        if update(a, level[j], rng, True) is None:
            observations.append(dict(**common, steps=j, interrupted=1))
            return observations
    A, T = np.array(end).T
    fixed = (S*level[-30:]*(1.-np.mean(A))/SIG)**.25
    # Compare both temperature traces at the forcing frequency in whole cycles.
    wave = np.exp(-2j*np.pi*np.arange(30)/period)
    def swing(trace):
        return 2*abs(wave @ (trace - trace.mean()))/len(trace)
    observations[-1].update(sha256=sha256(a.astype("<f8").tobytes()).hexdigest(),
                            living=swing(T), fixed=swing(fixed), ratio=swing(T)/swing(fixed),
                            rms=np.sqrt(np.mean((T-TOPT)**2)))
    return observations


def check(data, grid):
    original = data.query('phase==0 and seed<=106')
    matched = data.query('phase==0 and seed>106')
    varied = data.query('phase!=0')
    assert len(matched)==300 and set(matched.seed)==set(varied.seed)
    assert not data.duplicated(['period','phase','steps','seed']).any()
    assert len(original)==300*len(AGES) and len(varied)==300
    assert (varied.interrupted==(varied.steps<LENGTH)).all()
    assert varied.seed.nunique()==varied.phase.nunique()==100
    assert set(original.seed).isdisjoint(set(varied.seed))
    assert (varied.groupby('seed').phase.nunique()==1).all()
    assert set(varied.period)==set(PERIODS)
    assert original.query('steps==0').split.eq(0).all()
    assert original.query('steps==0').passed.eq(0).all()
    keys = ['period','seed']
    b = original[original.steps==LENGTH].set_index(keys).sort_index()
    f = pd.read_csv(grid, float_precision='round_trip')
    ref = f.query('amplitude==0.28 and rise==0').set_index(keys).sort_index()
    assert b.index.equals(ref.index)
    for k in ('sha256','sd','mean','split','initial','after','passed'):
        np.testing.assert_array_equal(b[k],ref[k])
    np.testing.assert_allclose(b.rms,ref.living_rms,rtol=0,atol=1.e-12)
    print("Original cohort by period and date")
    print(original.groupby(['period','steps'])[['split','passed']].sum().astype(int).to_string())
    for name, frame in [('original',original.query('steps==@LENGTH')),('matched',matched),('varied',varied)]:
        print(name)
        print(frame.groupby('period').agg({'interrupted':'sum','split':'sum','passed':'sum',
              'ratio':'median','living':'median','fixed':'median','after':'median'}).to_string())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grid", type=Path)
    p.add_argument("file", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        records = pd.read_csv(args.file, float_precision='round_trip')
    else:
        if args.file.exists():
            raise FileExistsError("Use a new path.")
        seeds = sorted(pd.read_csv(REF).query('history=="gradual"').seed.tolist())
        jobs = [(s,p,0.) for p in PERIODS for s in seeds]
        jobs += [(max(seeds)+1+j,p,0.) for p in PERIODS for j in range(100)]
        jobs += [(max(seeds)+1+j,p,(j+.5)/100.) for p in PERIODS for j in range(100)]
        with ProcessPoolExecutor(args.workers) as pool:
            records = pd.DataFrame([r for block in pool.map(run,jobs) for r in block])
        records.to_csv(args.file,index=False)
    check(records, args.grid)
