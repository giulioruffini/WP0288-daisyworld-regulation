"""Verify the original pilot, the staged counts and the new comparison in S1.10."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PILOT = HERE.parent/"studies/beyond"
ORIGINAL = HERE.parent/"controls/data"
NAMES = ["paper","trend","plastic","size","directed","both","bank","grazers"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def replay(data):
    keys = ["variant","seed"]
    x = read(data/"checks.csv").set_index(keys).sort_index()
    old = read(PILOT/"pilot.csv").set_index(keys).sort_index()
    expected = pd.MultiIndex.from_product([sorted(NAMES),range(7,107)],names=keys)
    assert x.index.equals(expected)
    pd.testing.assert_frame_equal(x[old.columns],old,check_exact=True)
    also = read(PILOT/"atonce.csv").set_index(keys).sort_index()
    assert len(also)==200 and also.index.is_unique
    for target,source in (("complete","complete"),("skipped","skipped"),("error","error"),
                          ("split","split"),("spread","spread")):
        np.testing.assert_array_equal(x.loc[also.index,"atonce_"+source],also[target])
    status = read(PROJECT/"src/daisyworld/data/gray/status.csv")
    status = status[status.history=="gradual"].set_index("seed").sort_index()
    base = x.loc["paper"]
    np.testing.assert_array_equal(base.gradual_complete,status.established)
    arch = read(ORIGINAL/"histories.csv").query("arm=='exposure'")
    for schedule,stage in [("gradual","gradual"),("full","atonce")]:
        study = arch[arch.history==schedule].set_index("seed").sort_index()
        for key,col in [("complete","strict"),("skipped","missed"),("error","rms"),("spread","sd")]:
            np.testing.assert_allclose(base[stage+"_"+key],study[col],rtol=0,atol=1.e-12)
    assert x.split.eq(1).all()
    assert (x.joint==((x.gradual_skipped==0)&(x.calm_skipped==0)&(x.return_skipped==0))).all()
    assert x.loc[x.calm_skipped>0,"calm_skipped"].to_dict()=={("size",97):3600,("trend",67):1}
    assert x.loc["grazers"].calm_split.sum()==0
    assert x.loc["grazers"].split_checks.sum()==82
    assert x.loc["size",97].calm_split==1
    assert x.loc["size",97].calm_error==x.calm_error.max()
    assert x.loc["size",97].calm_spread==x.loc["size",97].gradual_spread
    from replay_pilot import starting, Planet, sw
    a,levels,rng = starting(97,"gradual")
    pop = Planet("size",a,rng)
    pop.follow(levels)
    color = a.copy()
    T,ok = pop.follow(np.full(sw.LENGTH,sw.L0))
    assert not ok.any() and np.array_equal(a,color)
    np.testing.assert_allclose(T-sw.TOPT,x.loc["size",97].calm_error,rtol=0,atol=1.e-12)
    print("Interrupted under steady light:",x.loc[x.calm_skipped>0,"calm_skipped"].to_dict())
    assert (x.gradual_complete==x.gradual_skipped.eq(0)).all()
    assert (x.return_complete==x.return_skipped.eq(0)).all()
    assert (x.atonce_complete==x.atonce_skipped.eq(0)).all()
    assert x.loc["grazers"].checks.eq(360).all()
    print("All 800 original and 200 abrupt-start records match. Baseline agrees with the archive.")
    for name in NAMES:
        t = x.loc[name]
        nums = [str(int(t[k].sum())) for k in ("gradual_complete","return_complete","joint","atonce_complete")]
        nums += [f"{t.gradual_error.median():.1f}",f"{t.calm_error.median():.2f}"]
        print(name,"&"," & ".join(nums),r"\\")
    print("End of steady light. Median spread and histories with two peaks:")
    print(x.groupby("variant").agg(spread=("calm_spread","median"),two=("calm_split","sum")).round(4))
    print("Grazer histories by number of checks with two peaks:",
          x.loc["grazers"].split_checks.value_counts().sort_index().to_dict())
    print("Abrupt exposure. Baseline and combined runs with two peaks:",
          x.loc["paper"].atonce_split.sum(), x.loc["both"].atonce_split.sum())
    return x


def matched(data):
    x = read(data/"matched.csv")
    expected = {"baseline":(0.,0.),"size":(.5,0.),"shift":(0.,.002),"combined":(.5,.002)}
    assert len(x)==400 and set(x.seed)==set(range(1107,1207))
    assert not x.duplicated(["arm","seed"]).any() and set(x.arm)==set(expected)
    for name,(c,d) in expected.items():
        t = x[x.arm==name]
        assert len(t)==100 and t["size"].eq(c).all() and t["shift"].eq(d).all()
    assert x.groupby("seed").fixed_rms.nunique().eq(1).all()
    assert x.complete.eq(x.missed.eq(0)).all() and x.first_miss.isna().eq(x.complete).all()
    assert x.first_miss.dropna().between(1,1380).all() and x.tail_missed.le(x.missed).all()
    assert x.split.eq(1).all() and x.rms.lt(x.fixed_rms).all()
    scores = x.pivot(index="seed",columns="arm",values="complete")
    rms = x.pivot(index="seed",columns="arm",values="rms")
    assert scores.sum().to_dict()==dict(baseline=0,size=18,shift=0,combined=85)
    assert rms["shift"].lt(rms.drop(columns="shift").min(axis=1)).all()
    tail_counts = x["tail_missed"].eq(0).groupby(x.arm).sum().to_dict()
    assert tail_counts==dict(baseline=97,size=70,shift=100,combined=97)
    assert (scores.combined>=scores["size"]).all()
    print("Abrupt start on 100 additional histories. RMS errors in kelvin.")
    print(x.groupby("arm").agg(complete=("complete","sum"),two=("split","sum"),
          missed=("missed","median"),final_18=("rms","median"),gray=("fixed_rms","median")).round(4))
    for other in ("baseline","size","shift"):
        diff = scores.combined-scores[other]
        print("Combined vs",other,"only combined, only other:",int(diff.gt(0).sum()),int(diff.lt(0).sum()))
    print("The shift alone had the smallest late error on each history.")
    return x


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=HERE/"data")
    p.add_argument("--matched-only",action="store_true")
    args = p.parse_args()
    fresh = matched(args.data)
    if not args.matched_only:
        original = replay(args.data)
