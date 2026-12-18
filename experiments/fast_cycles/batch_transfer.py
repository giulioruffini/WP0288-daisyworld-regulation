"""Check the direct switch to one cycle per lifetime under the article's original birth rule.

This is a retrospective step test on the two archived batches with period ten.
The original run stops when total reproductive weight vanishes. We never test a
population that failed. For comparison, give copies ten preparatory updates at
mean irradiance with the original mutation rule before applying the same cycles.
Both arms use identical draws from the first cycle onward. The later test of
copies uses the same fixed protocol as response_time.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from response_time import HERE, CODE, L0, update, measure

HISTORY = HERE.parent/"dynamics"/"data"/"switch.csv.gz"
PERIOD = 10
STEPS = 3600


def replay(job):
    seed, amp, preparation = job
    with np.load(CODE/"data"/"gray"/"trajectories.npz") as archive:
        a = archive[f"gradual_{seed}_population"]
    at_mean = np.random.default_rng([288, seed, 202, 10])
    for _ in range(preparation):
        assert update(a,L0,at_mean,True) is not None
    rng = np.random.default_rng([288, seed, 202])
    levels = L0 + amp*np.sin(2*np.pi*np.arange(STEPS)/PERIOD)
    result = dict(seed=seed,amplitude=amp,preparation=preparation)
    for i,light in enumerate(levels):
        if update(a,light,rng,True) is None:
            return dict(**result,steps=i,survived=0)
    response = measure(a,seed,STEPS//10)
    return dict(response,**result,steps=STEPS,survived=1,end_mean=a.mean())


def verify(rows,reference):
    idx=['seed','amplitude']
    data=rows[rows.preparation==0].set_index(idx).sort_index()
    prepared=rows[rows.preparation==10].set_index(idx).sort_index()
    assert data.index.equals(prepared.index) and len(rows)==332
    assert rows.survived.eq(rows.steps==STEPS).all()
    assert rows.after.isna().equals(rows.survived.eq(0))
    old=reference.set_index(idx).sort_index()
    assert data.index.equals(old.index) and len(old)==166
    for name in ('steps','survived'):
        np.testing.assert_array_equal(data[name],old[name])
    assert data.loc[data.survived.eq(0),'after'].isna().all()
    for name,other in [('end_mean','end_mean'),('sd','end_sd'),('split','final_split')]:
        np.testing.assert_allclose(data[name],old[other].where(old.survived.eq(1)),rtol=0.,atol=1.e-12)
    assert len(rows[rows.survived==0])==24 and rows[rows.survived==0].steps.eq(1).all()
    for (prep,amp),b in rows.groupby(['preparation','amplitude']):
        successes = b.after <= .5*b.initial
        alive = b[b.survived.eq(1)]
        assert len(b)==83 and len(alive)==(59 if (prep,amp)==(0,.36) else 83)
        assert alive.split.eq(int(amp==.36)).all()
        assert successes.sum()==(0 if amp==.15 else len(alive))
        if amp==.36:
            assert alive.steps_to_half.eq(1).all()
        print('preparation',prep,'amplitude',amp,'entrants, survived, split at end, passed, median two-update error among survivors')
        print(len(b),b.survived.sum(),int(b.split.sum()),successes.sum(),b.after.median())


def main(args):
    old=pd.read_csv(HISTORY,float_precision='round_trip')
    ref=old.query("prior==30 and elapsed==3600 and period==10 and amplitude in [0.15,0.36]")
    jobs=list(ref[['seed','amplitude']].itertuples(index=False,name=None))
    assert len(set(jobs)) == 166 and ref.seed.nunique()==83
    jobs=[(seed,amp,prep) for prep in (0,10) for seed,amp in jobs]
    if args.check:
        result=pd.read_csv(args.file,float_precision='round_trip')
    else:
        if args.file.exists():
            raise FileExistsError("Choose a new file to preserve the preceding replay.")
        with ProcessPoolExecutor(args.workers) as pool:
            result=pd.DataFrame(pool.map(replay,jobs))
    verify(result,ref)
    if not args.check:
        result.to_csv(args.file,index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    main(p.parse_args())
