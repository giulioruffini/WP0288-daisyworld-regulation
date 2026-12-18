"""Validate the added measurements and prepare compact inputs for the article plots."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from verification import same
from check_replay import read
from replay import ARCHIVE,CODE,HERE

PEER=HERE.parent/"checks"/"denser_sampling"


def compare_dates(data, expected):
    """Compare the last observed peak pair and the last successful trial per history."""
    dates = data.pivot(index=["history", "seed"], columns="generation",
                       values=["complete", "split", "score"])
    assert dates.shape == (108, 36 * 3) and not dates.isna().any().any()
    assert data.matched.nunique() == 1
    label = "Matched mean" if data.matched.iloc[0] else "Original albedo"
    complete = dates["complete"].astype(bool)
    steps = complete.columns.to_numpy()
    updates_per_lifetime = 10  # Main experiment, r = 0.1 per update.
    np.testing.assert_array_equal(steps, [0, 3, 10, 30, *range(60, 421, 60), 450,
                                          *range(480, 1801, 60), 3600])
    # Include the copy made at withdrawal: one population succeeds only then.
    def last(mask):
        assert mask.any(axis=1).all()
        return np.where(mask.to_numpy(), steps, -1).max(axis=1)

    successful = last(complete)
    assert np.array_equal(dates["split"].astype(bool), dates["score"] > .35)
    for depth, target in expected.items():
        delta = last(dates["score"] > depth) - successful
        result = ((delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum(),
                  np.median(delta) / updates_per_lifetime)
        assert result == target, (depth, result)
        if depth == .35:
            print(f"{label}. Last sighting of two peaks after, at or before the last successful trial: "
                  f"{result[0]}, {result[1]}, {result[2]}. Median gap {result[3]:g} lifetimes.")
    return complete, successful


def tables(folder):
    h=read(folder/"separation_dense.csv")
    v=read(folder/"rechallenge_dense.csv")
    for data,filename,cols in [(h,"contrast","seed history scale"),
                               (v,"rechallenge","seed history arm matched generation")]:
        ref=read(ARCHIVE/(filename+".csv"))
        keys=cols.split()
        match=data.merge(ref[keys],on=keys,how="inner",validate="1:1")
        same(ref,match,keys," ".join(c for c in ref.columns if c not in keys))
        print(len(match),"archived",filename,"measurements agree")
    # Recompute the published summaries from the dense observations, including
    # matched copies and the two controls at 360 lifetimes.
    keys=["arm","matched","generation"]
    summed=v.assign(survived_with_split=v.split*v.complete).groupby(keys).agg(
        one_season=("one_season","sum"), complete=("complete","sum"), split=("split","sum"),
        returned=("returned","sum"), survived_with_split=("survived_with_split","sum"),
        median_sd=("sd","median"), median_factor=("factor","median"))
    reported=read(CODE/"results"/"gray"/"rechallenge_summary.csv").set_index(keys)
    assert len(reported)==32 and reported.index.is_unique
    pd.testing.assert_frame_equal(reported,summed.loc[reported.index],check_exact=True)
    print("All 32 archived summaries agree exactly.")
    unadjusted=v[(v.arm=="constant") & (v.matched==0)]
    complete, last = compare_dates(unadjusted, {
        .25: (104, 2, 2, 58.5), .35: (104, 2, 2, 54.), .45: (103, 3, 2, 48.)})
    assert (last == 0).sum() == 1
    assert (np.diff(complete.to_numpy(dtype=int), axis=1) > 0).any(axis=1).sum() == 33
    adjusted=v[(v.arm=="constant") & (v.matched==1)]
    compare_dates(adjusted, {.35: (106, 1, 1, 54.)})
    t=unadjusted[unadjusted.generation.between(3,1800)]
    g=t.groupby("generation")
    r=h.groupby("scale")
    assert len(g)==34 and len(r)==22 and g.size().eq(108).all() and r.size().eq(108).all()
    # Only strictly positive dates up to 180 lifetimes appear in Figure S6A.
    checkpoints=((450,108,68),(480,108,53),(840,106,3),(900,99,4),
                 (1020,71,1),(1080,50,0))
    for step,peaks,completed in checkpoints:
        at=g.get_group(step)
        assert (at.split.sum(),at.complete.sum())==(peaks,completed)
    # A fresh copy is tested each time. These are counts at dates, not a
    # distribution of individual first failures.
    for field,first in (("complete",480),("split",1080)):
        counts=unadjusted.groupby("generation")[field].sum()
        assert counts.index[counts < 54][0]==first
    assert r.one_season.sum()[.875]==99 and r.complete.sum()[.875]==0
    with np.load(folder/"founders_dense.npz") as inputs:
        z=dict(inputs)
    assert np.all(np.diff(z["pers"])>0) and len(z["pers"])==20
    for key in ("gray","two"):
        m=z[key]
        assert m.shape==(20,24) and np.isfinite(m).all() and (m>=0).all() and (m<=1).all()
    with np.load(CODE/"data"/"phase"/"seasonal_map.npz") as orig:
        periods,i,j=np.intersect1d(orig["pers"],z["pers"],return_indices=True)
        np.testing.assert_array_equal(periods,[4000])
        for key in ("gray","two"):
            np.testing.assert_array_equal(orig[key][i],z[key][j,:6],strict=True)
    print("All 12 shared founder scores agree at 4,000 updates.")
    z.update(time=g.size().index.to_numpy(),two_peaks=g.split.sum().to_numpy(),
             retained=g.complete.sum().to_numpy(),separation=r.size().index.to_numpy(),
             one=r.one_season.sum().to_numpy(),eighteen=r.complete.sum().to_numpy())
    return z


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for data verification")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=PEER)
    p.add_argument("--export",type=Path)
    p.add_argument("--check",type=Path)
    args=p.parse_args()
    z=tables(args.folder)
    if args.export:
        if args.export.exists():raise FileExistsError(args.export)
        np.savez_compressed(args.export,**z)
    if args.check:
        with np.load(args.check) as saved:
            assert set(saved.files)==set(z)
            for name in z:np.testing.assert_array_equal(saved[name],z[name])
        print("All plotted samples agree.")
