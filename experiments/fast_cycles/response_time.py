"""Replay the 83 gradual survivors and time a new correction on copies.

Use the same preparation, paired irradiance steps and random draws as intact.probe.
Read temperature before any replacement under the new light, then after each update.
The first crossing of half the initial RMS error need not be permanent.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "src" / "daisyworld"
sys.path.insert(0, str(CODE))
from switch import update, snapshot, S, SIG, L0, TOPT, N, D

AGES = (0, 60, 360)
LIMIT = 200
if not __debug__:
    raise RuntimeError("Enable data checks.")


def peak_distance(a, bins=30):
    """Distance between the centers of the two peaks used in switch.distribution."""
    h = np.histogram(a, bins=bins, range=(0., 1.))[0].astype(float)
    smooth = np.convolve(np.pad(h, 1, mode="edge"), [.25, .5, .25], "valid")
    peaks = np.nonzero((smooth > np.r_[-np.inf, smooth[:-1]]) &
                       (smooth >= np.r_[smooth[1:], -np.inf]) &
                       (smooth > .05 * smooth.max()))[0]
    if len(peaks) < 2:
        return np.nan
    i, j = sorted(sorted(peaks, key=lambda a: smooth[a])[-2:])
    if 1-min(smooth[i:j+1])/min(smooth[i],smooth[j]) <= .35:
        return np.nan
    return (j-i)/bins


def measure(a, seed, age):
    """The original histogram is scored before preparing an independent copy."""
    stats = snapshot(a, age*10)
    distance = peak_distance(a)
    assert bool(stats['split']) == np.isfinite(distance)
    b = a.copy()
    prep = np.random.default_rng([288, seed, 52088])
    for _ in range(10):
        assert update(b, L0, prep, False) is not None
    traces = []
    moved = []
    for sign in (-1, 1):
        x = b.copy()
        rnd = np.random.default_rng([288, seed, 52089])
        light = L0*(1.+.12*sign)
        tr = []
        for j in range(LIMIT+1):
            t = (S*light*(1-x.mean())/SIG)**.25
            tr.append(t-TOPT)
            if j == 1:
                moved.append(x.mean()-b.mean())
            if j < LIMIT:
                assert update(x,light,rnd,False) is not None
        traces.append(tr)
    rms = np.sqrt(np.mean(np.square(traces),axis=0))
    def half_time(err):
        first = np.flatnonzero(err <= .5*err[0])
        return int(first[0]) if first.size else np.nan
    return dict(seed=seed, age=age, split=stats['split'], sd=stats['sd'], peak_gap=distance,
                after_preparation_sd=b.std(), after_preparation_gap=peak_distance(b),
                delta_dim=moved[0], delta_bright=moved[1], initial=rms[0],
                after_one=rms[1], after=rms[2], after_ten=rms[10],
                steps_to_half=half_time(rms), dim_steps=half_time(np.abs(traces[0])),
                bright_steps=half_time(np.abs(traces[1])))


def replay(seed):
    with np.load(CODE/"data"/"gray"/"trajectories.npz") as archive:
        a = archive[f"gradual_{seed}_population"]
        reference = archive[f"gradual_{seed}_constant"]
    rng = np.random.default_rng([288, seed, 202])
    rows = []
    for j in range(len(reference)):
        if j:
            for _ in range(30):
                assert update(a, L0, rng, True) is not None
        assert np.array_equal(np.histogram(a, bins=100, range=(0.,1.))[0], reference[j])
        if j*3 in AGES:
            rows.append(measure(a, seed, 3*j))
    return rows


def main(args):
    assert N//D == 10
    key = ["seed","age"]
    ref = pd.read_csv(HERE/"data"/"withdrawal.csv.gz",float_precision="round_trip")
    ref = ref[ref.age.isin(AGES)].set_index(key).sort_index()
    seeds = sorted(ref.index.unique('seed'))
    assert len(seeds) == 83 and ref.shape[0] == 83*len(AGES)
    if args.check:
        table = pd.read_csv(args.file,float_precision="round_trip")
    else:
        if args.file.exists():
            raise FileExistsError("Choose a new file to preserve the preceding replay.")
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [r for seq in pool.map(replay,seeds) for r in seq]
        table = pd.DataFrame(rows)
    measured = table.set_index(key).sort_index()
    assert ref.index.equals(measured.index)
    for name in ('initial','after','sd','split'):
        np.testing.assert_allclose(measured[name],ref[name],rtol=0.,atol=1.e-12)
    assert np.array_equal(measured.after<=.5*measured.initial, ref.passed)
    assert measured[['steps_to_half','dim_steps','bright_steps']].notna().all().all()
    # An independent archive kept the first ten updates before withdrawal.
    intact = pd.read_csv(HERE/'data'/'intact.csv',float_precision='round_trip')
    original = intact.query("condition=='training' and time==1380").set_index('seed').sort_index()
    entry = measured.xs(0,level='age')
    assert original.index.equals(entry.index)
    for n,key_name in [(0,'initial'),(1,'after_one'),(2,'after'),(10,'after_ten')]:
        np.testing.assert_allclose(entry[key_name],original[f'error{n}'],rtol=0.,atol=1.e-12)
    medians = measured.groupby(level='age').median()
    np.testing.assert_array_equal(medians.steps_to_half,[1,5,48])
    np.testing.assert_allclose(medians.peak_gap,[26/30,13/30,np.nan],equal_nan=True)
    for name in ('steps_to_half','dim_steps','bright_steps'):
        assert (np.diff(measured[name].unstack().to_numpy(),axis=1)>0).all()
    assert measured.groupby(level='age').split.sum().tolist() == [83,83,0]
    assert (measured.xs(60,level='age').peak_gap < entry.peak_gap).all()
    if not args.check:
        table.to_csv(args.file,index=False)
    for age in AGES:
        f=measured.xs(age,level="age")
        print("Lifetimes of steady light",age,"populations",len(f),"split",f.split.sum())
        print(f[['peak_gap','sd','after_preparation_gap','initial','after_one','after',
                 'after_ten','steps_to_half','dim_steps','bright_steps']].agg(
            ['count','min','median','max']).T.round(4).to_string())
    first,later = [measured.xs(a,level="age") for a in AGES[:2]]
    for name in ('peak_gap','after_preparation_gap','sd','steps_to_half','dim_steps','bright_steps'):
        print(name, "fewer or smaller", (later[name]<first[name]).sum(),
              "more or larger", (later[name]>first[name]).sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--check",action="store_true",help="Verify an existing table without simulating.")
    p.add_argument("--workers",type=int,default=4)
    main(p.parse_args())
