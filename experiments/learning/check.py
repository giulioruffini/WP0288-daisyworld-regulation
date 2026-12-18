"""Verify the comparison with the archives and report paired contrasts.

Run from any directory. No simulations are launched. Each seed is one
realization. Uncertainty intervals resample paired histories, never trials.
"""
import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PAPER = PROJECT/"src/daisyworld/data/gray"
OLD = HERE.parent/"paired/data"
STUDIES = HERE.parent/"studies"
NEW = STUDIES/"more_starts"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def agree(x, y, tol=1e-10):
    assert x.index.is_unique and y.index.is_unique
    assert x.index.sort_values().equals(y.index.sort_values()), (x.index, y.index)
    np.testing.assert_allclose(x.sort_index(),y.sort_index(),rtol=0,atol=tol,equal_nan=True)


def wilson(p,n):
    z = NormalDist().inv_cdf(.975)
    mid = p+z*z/(2*n)
    half = z*np.sqrt((p*(1-p)+z*z/(4*n))/n)
    return 100*np.array([mid-half,mid+half])/(1+z*z/n)


def ci(x):
    """95% percentile interval for the median paired difference."""
    rng = np.random.default_rng(2881218)
    indices = rng.integers(len(x),size=(10000,len(x)))
    return np.percentile(np.median(np.asarray(x)[indices],axis=1),[2.5,97.5])


def replication():
    s = read(NEW/"survival.csv")
    assert len(s)==2200 and not s.duplicated(["history","seed"]).any()
    assert set(s.seed)==set(range(7,1107))
    assert (s.complete==s.steps.eq(1380)).all()
    assert s.loc[s.complete==1,"split"].eq(1).all()
    keys = ["seed","history"]
    agree(s[s.seed<107].set_index(keys).steps,read(PAPER/"status.csv").set_index(keys).steps,0)
    print("Exposure. Completion and 95% Wilson intervals by treatment.")
    for (new,h),g in s.groupby([s.seed>=107,"history"]):
        n = len(g)
        print("Additional" if new else "Original",h,int(g.complete.sum()),"/",n,
              np.round(wilson(g.complete.mean(),n),2))
    w = s[s.seed>=107].pivot(index="seed",columns="history",values="complete")
    counts = [(w.gradual.eq(a)&w.late.eq(b)).sum().item() for a,b in [(1,1),(1,0),(0,1),(0,0)]]
    assert counts==[305,547,13,135]
    print("Both schedules, gradual only, delayed only, neither:",counts)
    all_done = set(s.loc[(s.history=="gradual")&(s.complete==1),"seed"])
    pairs = read(NEW/"pairs.csv").set_index("seed")
    assert pairs.index.is_unique and set(pairs.index)==all_done-{802}
    orig = read(OLD/"seeds.csv").query("matched==1")
    for probe in ("changed","steady"):
        ref = orig[orig.probe==probe].set_index("seed")
        for arm,col in (("cycles","gradual_rms"),("control","weather_rms")):
            agree(pairs.loc[pairs.index<107,arm+"_"+probe],ref[col])
    fresh = pairs[pairs.index>=107]
    assert len(fresh)==851
    assert (fresh.cycles_changed<fresh.control_changed).all()
    assert (fresh.cycles_steady>fresh.control_steady).all()
    print("Additional pairs at cycle 46. 10th, 50th and 90th percentiles (K).")
    print(fresh.quantile([.1,.5,.9]).round(4).to_string())
    print("Largest step error after cycles and smallest control error (K):",
          fresh.cycles_changed.max(),fresh.control_changed.min())
    return pairs,all_done


def mechanism(a,b):
    """Compare direct calculations on the population with the moment formulas."""
    from readings import K, Q, N, D, OPT, TOPT
    scale = TOPT/(4*(1-OPT))
    for group in (a,b):
        var = group.test_sd**2
        coef = (D/N)*K*Q/(1-K*Q**2*var)
        np.testing.assert_allclose(group.slope,2*coef*var,atol=1.e-11,rtol=0.)
        np.testing.assert_allclose(group.drift,-Q*coef*group.test_m3,atol=1.e-14,rtol=0.)
        print("At",int(group.lifetime.iloc[0]),"lifetimes. Median direct slope and drift:",
              group.slope.median(),group.drift.median())
        print("Linearized extra cooling per kelvin and baseline cooling (K):",
              scale*group.slope.median(),scale*group.drift.median())
    assert (b.test_m3<0).all() and (b.slope>a.slope).all() and (b.drift>a.drift).all()
    assert ((b.dark<a.dark)&(b.light>a.light)).all()
    assert (OPT-b.dark>b.light-OPT).all()


def matched(data, pairs, all_done):
    df = read(data/"matched.csv.gz")
    t = df.pivot(index="seed",columns="lifetime",values="prep")
    assert set(t.index)==all_done and len(df)==2*len(all_done)
    assert t.columns.tolist()==[78,138]
    print("\nIncomplete preparations:",df[df.prep!=3][["seed","lifetime","prep"]].to_dict("records"))
    assert df.loc[df.prep!=3,["seed","lifetime","prep"]].values.tolist()==[[802,138,0]]
    end = df.query("lifetime==138 and prep==3").set_index("seed")
    for k,target in (("step9","cycles_changed"),("steady9","cycles_steady"),("test_sd","cycles_spread")):
        agree(end[k],pairs[target])
    series = read(STUDIES/"learning_curve/curve.csv").query("arm=='cycles' and lifetimes<=138")
    assert series.groupby("lifetimes").paired_changed.median().idxmin()==78
    minima = series.loc[series.groupby("seed").paired_changed.idxmin(),"lifetimes"]
    assert minima.value_counts().to_dict()=={78:81,84:2}
    print("Individual minima of the original matched test (lifetimes):",minima.value_counts().to_dict())
    dates = series.query("lifetimes in (78,138)").rename(columns={"lifetimes":"lifetime"})
    loc = ["seed","lifetime"]
    for k,ref in (("step9","paired_changed"),("steady9","paired_steady")):
        agree(df[df.seed<107].set_index(loc)[k], dates.set_index(loc)[ref])
    for additional in (False,True):
        seeds = t.index[(t.index>=107)==additional]
        seeds = seeds[(t.loc[seeds]==3).all(axis=1)]
        a,b = (df[(df.lifetime==time)&df.seed.isin(seeds)].set_index("seed").sort_index()
               for time in (78,138))
        assert not a.step9.isna().any() and not b.step9.isna().any()
        agree(a.step0,b.step0)
        print("\nMatched",("additional" if additional else "original"),len(a),"complete pairs")
        cols = [f"step{i}" for i in range(10)]+["steady9","dim_bias","steady_bias","bright_bias",
                                             "step_bias","step_sd","dark","light","test_sd"]
        print(pd.DataFrame({"cycle26":a[cols].median(),"cycle46":b[cols].median()}).round(5).to_string())
        for i in (2,9):
            diff = b[f"step{i}"]-a[f"step{i}"]
            print(i,"updates. Smaller after 46 cycles:",int((diff<0).sum()),
                  "median paired difference",round(diff.median(),5),"CI",ci(diff).round(5))
        assert len(a)==(851 if additional else 83)
        both = (b.step2<a.step2)&(b.step9>a.step9)
        assert both.all() and b.bright_bias.lt(0).all()
        print("Reversed as specified:",int(both.sum()))
        changes = [i for i in range(1,10) if b[f"step{i}"].median()>a[f"step{i}"].median()]
        assert changes==[5,6,7,8,9]
        print("Earliest sampled reversal of medians:",changes[0])
        for group in (a,b):
            np.testing.assert_allclose(group.step_bias,(group.dim_bias+group.bright_bias)/2,atol=1e-12)
            np.testing.assert_allclose(group.step9**2,group.step_bias**2+group.step_sd**2,atol=1e-12)
        print("Below target after brightening, cycle 46:",int((b.bright_bias<0).sum()))
        print("Below target after dimming, cycle 46:",int((b.dim_bias<0).sum()))
        mechanism(a,b)


def complete_cohort(df):
    """Use both arms at a date only if both completed the test preparation."""
    earlier = read(PAPER/"learning.csv").query("history=='gradual' and matched==0 and survives==1")
    ids = set(earlier.seed)
    assert len(ids)==78
    plot = df[df.seed.isin(ids)]
    assert len(plot)==78*63*2 and not plot.duplicated(["seed","arm","lifetime"]).any()
    assert plot.loc[plot.prep!=10,["seed","lifetime","arm","prep"]].values.tolist()==[[101,108,"cycles",0]]
    keep = plot.groupby(["seed","lifetime"]).prep.transform("min")==10
    plot = plot[keep].copy()
    assert len(plot)==2*(78*63-1)
    assert not plot[["step2","step9","steady9"]].isna().any().any()
    return plot


def course(data):
    df = read(data/"course.csv.gz")
    peer = read(STUDIES/"learning_curve/curve.csv").rename(columns={"lifetimes":"lifetime"})
    loc = ["seed","arm","lifetime"]
    assert len(df)==len(peer)==10414
    agree(df.set_index(loc).spread,peer.set_index(loc).spread)
    x = df[df.arm=="cycles"]
    for k, other in (("step9","single_changed"),("steady9","single_steady")):
        agree(x.set_index(loc)[k],peer[peer.arm=="cycles"].set_index(loc)[other])
    stages = {"founding":0,"seasons":138,"constant":498,"return":636}
    orig = read(PAPER/"learning.csv").query("history=='gradual' and matched==0").copy()
    orig["lifetime"] = orig.stage.map(stages)
    assert len(orig)==327
    loc = ["seed","lifetime"]
    checkpoints = x[x.lifetime.isin(stages.values())].set_index(loc)
    for k,other in (("step9","changed"),("steady9","steady")):
        agree(checkpoints[k],orig.set_index(loc)[other])
    all_dates = sorted(df.lifetime.unique())
    assert len(all_dates)==63
    plot = complete_cohort(df)
    print("\nLongitudinal failures of preparation:",df[df.prep!=10][["seed","lifetime","arm","prep"]].to_dict("records"))
    print("Omitted both members of pair 101 at 108 lifetimes only.")
    for arm,sub in plot.groupby("arm"):
        v = sub.groupby("lifetime")
        print(arm,"original dates and intermediate steps, K")
        print(v[["step0","step2","step9","steady9"]].median().loc[
            [0,54,72,78,84,108,138,150,162,174,186,198,228,498,570,576,636]].round(4).to_string())
        print(v[["step9","steady9"]].quantile(.9).max())
    native = plot[plot.arm=="cycles"]
    early = native[native.lifetime<=138]
    print("Individual minima at tested dates:",early.loc[early.groupby("seed").step9.idxmin(),
          "lifetime"].value_counts().to_dict())
    a,b,c = (native.pivot(index="seed",columns="lifetime",values=k) for k in ("step2","step9","steady9"))
    assert early.groupby("lifetime").step9.median().idxmin()==72
    warm = early[early.lifetime==48]
    from readings import OPT
    assert (warm.test_mean<OPT).all()
    assert warm.steady_bias.gt(0).all() and len(warm)==78
    print("Median initial and mean final temperature excess at unchanged light, lifetime 48:",
          warm.steady0.median(),warm.steady_bias.median())
    assert (a[174]>a[138]).all() and ((b[174]<b[138])&(c[174]<c[138])).sum()==71
    print("Compared with lifetime 138. Columns: time, both nine-update errors smaller, two-update step error larger.")
    for t in (72,78,150,162,174,186,198):
        print(t,
              int(((b[t]<b[138])&(c[t]<c[138])).sum()),int((a[t]>a[138]).sum()))
    return df


def savings(data, history):
    df = read(data/"relearning.csv")
    yes,no = (df[df.previous_cycles==s].set_index("seed").sort_index() for s in (1,0))
    assert len(yes)==len(no)==83 and yes.index.equals(no.index)
    orig = read(PAPER/"outcomes.csv").query("history=='gradual' and arm=='restore'").set_index("seed")
    agree(yes.steps,orig.steps,0)
    baseline = history.query("arm=='control' and lifetime==498").set_index("seed")
    agree(no.error_0,baseline.step9)
    agree(no.spread,baseline.spread)
    x = history[history.arm=="cycles"].pivot(index="seed",columns="lifetime",values="step9")
    times = list(range(0,61,6))
    for t in times:
        agree(yes[f"error_{t}"],x[498+t])
    print("\nRelearning under identical cycles after 360 lifetimes of steady light")
    print("Completion with and without earlier cycles:",int(yes.steps.eq(1380).sum()),int(no.steps.eq(1380).sum()))
    columns = [f"error_{t}" for t in times]
    prior,first = [r[columns].set_axis(times,axis=1) for r in (yes,no)]
    fresh = x[times]
    assert yes.steps.eq(1380).sum()==78 and no.steps.eq(1380).sum()==77
    assert all(g.notna().all().all() for g in (prior,first,fresh))
    for label,group in (("Young",fresh),("Prior",prior),("First at same age",first)):
        hits = group.le(x[0]/2,axis=0)
        reached = hits.idxmax(axis=1).where(hits.any(axis=1))
        print(label,"missing",int(group.isna().sum().sum()),"median error at 54",group[54].median(),
              "date counts",reached.value_counts(dropna=False).to_dict())
    for name,ctrl in (("same age",first),("young",fresh)):
        diff = (prior[54]-ctrl[54]).dropna()
        print("Prior minus",name,"at 54:",len(diff),"pairs,",int((diff<0).sum()),"favored prior,",
              diff.median(),"K, interval",ci(diff))
        hits = [g.le(x[0]/2,axis=0) for g in (prior,ctrl)]
        da,db = [h.idxmax(axis=1).where(h.any(axis=1)) for h in hits]
        counts = (da-db).value_counts(dropna=False).to_dict()
        if name=="same age":
            assert counts=={0:72,6:6,-6:5} and (diff<0).sum()==37
            np.testing.assert_allclose(ci(diff),[-.08422,.10956],atol=5e-6)
        else:
            assert counts=={0:73,-6:10} and (diff<0).sum()==81
        print("Difference in first sampled crossing time:",counts)
    print("Median errors by date on all paired histories")
    print(pd.DataFrame({"young":fresh.median(),"prior":prior.median(),"first_same_age":first.median()}).round(4))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=HERE/"data")
    args=p.parse_args()
    pairs,seeds=replication()
    matched(args.data,pairs,seeds)
    x=course(args.data)
    savings(args.data,x)
    print("Archive comparisons passed.")
