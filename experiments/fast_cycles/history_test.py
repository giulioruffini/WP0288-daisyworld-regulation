"""Apply the same novel step to surviving branches of the archived switch.

The exposed and withdrawn states belong to the same 83 histories. The
additional pair holds initial mean albedo fixed. All branches start the
cycle directly and use identical future random numbers within a seed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from gray_cycles import HERE, L0, update, snapshot, test_copy

OLDER = HERE.parent / "dynamics"
sys.path.insert(0,str(OLDER))
from history_control import starts, STREAM
SETTINGS = ((.36,12),(.36,30),(.63,12),(.63,30))
STEPS = 3600


def replay(seed):
    _, states = starts(seed)
    out = []
    for amp, period in SETTINGS:
        light = L0 + amp*np.sin(2*np.pi*np.arange(STEPS)/period)
        for arm, x in states.items():
            a = x.copy()
            draws = np.random.default_rng([288, seed, STREAM])
            row = dict(seed=seed, arm=arm, period=period, amplitude=amp,
                       start_mean=x.mean(),start_sd=x.std())
            for i,level in enumerate(light):
                if update(a,level,draws,True) is None:
                    row.update(steps=i,survived=0,final_split=0)
                    break
            else:
                row.update(steps=STEPS,survived=1,final_split=snapshot(a,STEPS)['split'],
                           end_mean=a.mean(), end_sd=a.std(),**test_copy(a,seed))
            out.append(row)
    return out


def verify(df, ref):
    keys = ['amplitude','period','arm','seed']
    a = df.set_index(keys).sort_index()
    b = ref.set_index(keys).sort_index()
    assert a.index.equals(b.index) and a.index.is_unique and len(a)==83*4*len(SETTINGS)
    for k in ('steps','survived','final_split'):
        np.testing.assert_array_equal(a[k],b[k])
    for k in ('start_mean','start_sd','end_mean','end_sd'):
        np.testing.assert_allclose(a[k],b[k],rtol=0.,atol=1.e-12)
    assert a.measured.isna().equals(a.survived.eq(0))
    assert a.passed.fillna(0).eq(a.after<=a.initial*.5).all()
    g = df.groupby(keys[:3])
    table = g[['survived','final_split','measured','passed']].sum().astype(int)
    table['error'] = g.after.median().round(3)
    print(table.to_string())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    ref=pd.read_csv(OLDER/"data"/"control.csv.gz",float_precision='round_trip')
    ref=ref[ref.period.isin([12,30])]
    if args.check:
        result=pd.read_csv(args.file,float_precision='round_trip')
    else:
        if args.file.exists():
            raise FileExistsError("Use a new path.")
        with ProcessPoolExecutor(args.workers) as pool:
            result=pd.DataFrame([r for group in pool.map(replay,sorted(ref.seed.unique())) for r in group])
        result.to_csv(args.file,index=False)
    verify(result,ref)
