"""Recompute the reported comparisons from individual histories and signed trials."""
from pathlib import Path
import numpy as np
import pandas as pd
from article_actions import aggregate

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
S, SIG, T, L0 = 917., 5.67e-8, 295.5, 1.26


def read(stem):
    return pd.read_csv(DATA/(stem+".csv"), float_precision="round_trip")


def close(x, y, tol=1.e-9):
    np.testing.assert_allclose(x, y, rtol=0., atol=tol)


def first_sustained(table):
    # A true value must persist through all subsequent sampled boundaries.
    sustained = np.logical_and.accumulate(table.to_numpy()[:, ::-1], axis=1)[:, ::-1]
    assert sustained[:, -1].all()
    return table.columns.to_numpy()[sustained.argmax(axis=1)] / 10


def acquisition():
    starts = read("learning").pivot(index="seed", columns="time", values="split")
    assert starts.shape == (83, 47)
    assert np.median(first_sustained(starts)) == 48
    intact = read("intact")
    probe = intact[intact.condition == "training"].copy()
    assert len(probe) == 3901 and (probe.settling < 10).sum() == 4
    probe["halved"] = (probe.error2 <= .5*probe.error0) & (probe.complete == 2)
    trials = probe.pivot(index="seed", columns="time", values="halved")
    assert trials.index.equals(starts.index) and trials.columns.equals(starts.columns)
    close(np.quantile(first_sustained(trials), [.1, .5, .9]), [75, 75, 78])
    last = intact[intact.time >= 1380].groupby("condition")
    assert (last.size() == 83).all()
    close(last.error2.median().loc[["training", "flat", "year", "decade"]],
          [1.335, 8.614, 1.969, 1.680], .0006)
    assert (read("entry").native_directions == 2).sum() == 5
    print("Exposure and transfer agree at 3,901 training boundaries and nine continuations.")


def fast_and_slow():
    a = read("residual").query("kind=='direct' and phase==0")
    assert len(a) == 9*83
    for condition, field in (("year","annual"), ("decade","decadal")):
        z = a[a.condition == condition]
        assert z.all_checks.sum() == len(z) == 83
        attenuation = 1 - z[field+"_K"]/z[field+"_fixed"]
        close(attenuation.median(), .002909 if condition=="year" else .208352, 1.e-6)
    assert a[a.condition.isin(["flat", "weakY", "weakD", "storedY"])].returned.sum() == 4*83
    assert a[a.condition == "storedD"].split.sum() == 83
    z = read("retention").query("kind=='direct' and phase==0")
    strong = z[z.condition.isin(["year", "decade"])]
    assert len(strong) == 722 and (strong.split == 83).all()
    s = read("slow")
    assert s[s.period == 30].n_split.eq(40).all()
    assert s[s.period >= 3000].n_split.eq(0).all()
    close(s[(s.period==100000) & (s.cells==400)].rms.iloc[0], .18326, .0001)
    o = read("overlap")
    after = o[(o.t>=500) & (o.t%500==0)]
    assert after[after.amp==.36].split.eq(1).all()
    assert o[(o.t==103600) & (o.amp<=.15)].split.eq(0).all()
    b = read("below_eight").query("amplitude==.25")
    assert b[b.period==4].split.sum() == 40 and b[b.period==8].split.sum() == 0
    z = read("sample_phase").query("amplitude==.25")
    assert z[z.angle==0].split.sum()==40 and z[z.angle>0].split.sum()==0
    print("Direct switches, thermal storage, geological periods and sampling phase agree.")


def dynamics():
    c = read("classical").query("fourth==0 and light==1.15")
    v = c.query("seed==0 and thermal==0").iloc[0]
    close([v.re1,v.re2,v.im1,v.im2], [-.1531,-.7596,0,0], .0001)
    v = c.query("seed==.001 and thermal==1").iloc[0]
    close([v.re1, v.re2, abs(v.im2)], [-.186,-.702,.385], .001)
    d = read("heat")
    for name in ("relax","power"):
        cycle = d[(d.law==name) & (d.thermal==30)]
        assert len(cycle)==2
        close(cycle.crit,19.1898,.001)
        close(cycle.period,46.34 if name=="relax" else 46.61,.01)
    b = read("remove_pairing").query("amp==.36")
    assert len(b)==2*3*40 and b.survived.all()
    assert b[b.future==0].end_split.eq(0).all()
    assert b[b.future==.5].end_split.eq(1).all()
    assert b[(b.future==.5) & (b.period < 30)].n_split.eq(40).all()
    assert (b[(b.future==.5) & (b.period==30)].n_split==40).sum()==34
    print("Area, composition, thermal modes and 240 paired birth-rule continuations agree.")


def action_check(df, article):
    if article:
        a, delta, level = df.A, df.delta, L0*(1+df["shift"])
        required, names = df.target, ("hold","act","reverse")
    else:
        a, delta, level = df.A, df.delta, df.L
        required, names = df.request, ("error0","error1","opposite")
    for mult, col in zip((0,1,-1),names):
        reflectivity = a + mult*delta
        assert reflectivity.between(0.,1.).all()
        close((S*level*(1-reflectivity)/SIG)**.25 - T, df[col])
    close((S*level*(1-a-required)/SIG)**.25,T)


def regulation():
    x = read("actions")
    assert x.valid.eq(1).all() and len(x)==3320
    action_check(x,False)
    for amp, expected in ((.12,166),(.03,108)):
        s = x[(x.condition=="training") & (x.amp==amp)]
        assert (s.error1.abs()<s.error0.abs()).sum()==expected
    z = x[(x.condition=="training") & (x.amp==.12)]
    close(np.sqrt(z[["error0","error1","opposite"]].pow(2).groupby(z.seed).mean()).median(),
          [9.09963,1.95213,16.69769],.0001)
    y = read("coupling_finite")
    assert y.valid.eq(2).all() and len(y)==480
    pairs = y.pivot(index=["seed","amp","test"], columns="home",values="step2")
    assert (pairs[.7] < pairs[1]).all()
    w = read("readout")
    assert len(w)==500 and w.seed.nunique()==500
    assert np.all(w.label==np.where(w.sd<.2,"flat",np.where(w.sd<.42,"decade","year")))
    assert (w.condition==w.label).sum()==300
    assert w[w.condition.isin(["weakY","weakD"])].label.eq("flat").all()
    print("The 12% intervention, reciprocal transfer and planetary readouts agree.")


def article():
    df = pd.read_csv(DATA/"article_trials.csv.gz",float_precision="round_trip")
    action_check(df,True)
    check = aggregate(df)
    pd.testing.assert_frame_equal(check,read("article_actions"),check_exact=False,atol=1.e-10,rtol=0.)
    z = df.query("history=='gradual' and matched==0 and survives==1")
    assert len(z)==4*78*32
    # Compute direction directly. Lower error and correct direction are distinct criteria.
    assert z.target.abs().min() > .01
    for stage,total,fraction in (("founding",0,0.),("exposed",2496,.7539),
                                 ("constant",2429,.0179),("restored",2496,.7588)):
        p = z[z.stage==stage]
        ratio = p.delta/p.target
        assert (ratio>0).sum()==total
        close(ratio.groupby(p.seed).median().median(),fraction,.00006)
    ordered = ["founding","exposed","constant","restored"]
    g = (z.delta/z.target).groupby([z.seed,z.stage]).median().unstack()[ordered]
    assert np.all(np.diff(g.to_numpy(),axis=1)*[1,-1,1]>0.)
    print("The four dates, signs and sizes of all 9,984 responses in the main comparison agree.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    for check in (acquisition,fast_and_slow,dynamics,regulation,article):
        check()
