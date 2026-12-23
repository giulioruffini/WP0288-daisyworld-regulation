"""Audit clock estimates against the archived tables and report all paired contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE/"data"
CODE = HERE.parents[1]/"src/daisyworld"


def read(tag):
    return pd.read_csv(DATA/(tag+".csv.gz" if tag in
        ("rapid","longer","withdrawal","equal_age") else tag+".csv"),float_precision="round_trip")


def histories():
    intact=read("intact")
    old=intact.query("condition == 'training'").set_index(["seed","time"])
    learn=read("learning").set_index(["seed","time"])
    assert old.index.equals(learn.index) and (old.complete!=2).sum()==4
    # Panel F shows the first update. The fixed two-update test dates acquisition and loss.
    probe=old.xs(1380,level="time")
    assert len(probe)==83 and probe.complete.eq(2).all()
    assert (probe.error1<=.5*probe.error0).all() and (probe.error2<=.5*probe.error0).all()
    np.testing.assert_array_equal(probe[["error0","error1","error2"]].median().round(1),[9.1,2.0,1.3])
    a=old[["error0","error2"]].join(learn[["split"]]).reset_index()
    a["age"]=a.time//10
    a["passed"]=(a.error2<=.5*a.error0).astype(int)
    w=read("withdrawal")
    assert len(a)==83*47 and len(w)==83*121
    assert (w.complete==2).all() and (w.passed==(w.after<=.5*w.initial)).all()
    for col,new in [("error0","initial"),("error2","after"),("split","split"),("passed","passed")]:
        assert np.array_equal(a[a.age==138][col],w[w.age==0][new])
    return a,w


def times(df,key,goal):
    mat=df.pivot(index="seed",columns="age",values=key)
    assert mat.notna().all().all() and (mat.iloc[:,-1]==goal).all()
    # Read backward to the first interruption of the final run.
    mask=(mat==goal).iloc[:,::-1].cummin(axis=1).iloc[:,::-1]
    return mask.idxmax(axis=1)


def compare():
    a,w=histories()
    obs=pd.read_csv(CODE/"data/gray/outcomes.csv",float_precision="round_trip")
    orig=obs.query("history=='gradual' and arm=='constant'").set_index("seed")
    rows={}
    for table,key,goal,meaning,median in (
        (a,"split",1,"Two peaks during exposure",48),
        (a,"passed",1,"Rapid correction during exposure",75),
        (w,"passed",0,"Loss of rapid correction in steady light",36),
        (w,"split",0,"Loss of two peaks in steady light",111),
        (w,"gray",1,"Return to gray in steady light",144)):
        v=times(table,key,goal)
        assert v.median()==median
        if key=="gray":
            assert (10*v==orig.since_returned).all()
        print(meaning, "10th, median, 90th", *np.percentile(v,[10,50,90]).round(1))
        rows[meaning]=v
    assert w.query("age==60").split.sum()==83 and w.query("age==60").passed.sum()==0
    assert np.all(times(w,"passed",0)<times(w,"split",0))
    # A split in the histogram need not remain visible at every later check.
    earlier = times(a,"split",1)<times(a,"passed",1)
    assert earlier.sum()==77 and (times(a,"split",1)>times(a,"passed",1)).sum()==6
    print("Sustained split earlier in", int(earlier.sum()), "of 83 histories.")
    print("Error at end of exposure", *w[w.age==0][["initial","after"]].median().round(3))
    return pd.DataFrame(rows)


def validation(files=None):
    z=read("rapid")
    assert len(z)==20584 and (z.complete==2).all()
    assert not z.duplicated(["seed","kind","period","amplitude","age"]).any()
    assert (z.passed==(z.after<=.5*z.initial)).all()
    paths=z.query("age==360").set_index(["seed","kind","period","amplitude"]).split_history
    assert all(len(s)==362 and s.startswith("b") for s in paths)
    for x in z.itertuples():
        assert int(paths[x.seed,x.kind,x.period,x.amplitude][1+x.age])==x.split
    if files is None:
        residual, i = read("residual"), read("intact")
    else:
        residual, i = (pd.read_csv(path, float_precision="round_trip") for path in files)
    u = residual.query("kind=='direct' and phase==0")
    print("Table S10. Period (updates), amplitude (relative irradiance), n, peaks, "
          "rapid responses, median error (K), damping (%)")
    for p,m,name in [(0,0.,"flat"),(1,.15,"weakY"),(10,.15,"weakD"),(1,.36,"year"),(10,.36,"decade")]:
        base=u[u.condition==name].set_index("seed")
        probe=i[i.condition==name].set_index("seed")
        test=z.query("kind=='direct' and age==360 and amplitude==@m and period==@p").set_index("seed")
        assert len(base)==len(probe)==len(test)==83
        for field in ("skipped","late","split"):
            assert (test[field]==base[field]).all()
        assert np.allclose(test.pol,base.pol,atol=2.e-10,rtol=0.)
        assert probe.settling.eq(10).all() and probe.complete.eq(2).all()
        assert test.index.equals(base.index) and test.index.equals(probe.index)
        np.testing.assert_array_equal(test.initial, probe.error0)
        np.testing.assert_array_equal(test.after, probe.error2)
        rapid = (probe.error2 <= probe.error0 / 2)
        assert np.array_equal(test.passed, rapid)
        key="annual" if p==1 else "decadal"
        gain=(100*(1-base[key+"_K"]/base[key+"_fixed"])).median() if p else None
        print(p, m, len(test), base.split.sum(), rapid.sum(),
              round(probe.error2.median(), 3), "-" if gain is None else round(gain, 3))
        assert rapid.sum() == (83 if m == .36 else 0)
        assert base.split.sum() == rapid.sum()
        assert round(probe.error2.median(), 1) == (2.0 if name == "year" else 1.7 if name == "decade" else 8.6)
        if p and m == .15:
            assert abs(gain) < .1
        assert round(test.pol.median(),2)=={"flat":.06,"weakY":.06,"weakD":.06,"year":.92,"decade":.76}[name]
        if m==.36:
            assert (base.all_checks==1).all()
            assert round(gain,1)==(.3 if p==1 else 20.8)
        else:
            assert (test.gray==1).all()
    e=read("equal_age")
    assert len(e)==17264 and (e.complete==2).all()
    assert not e.duplicated(["seed","kind","period","phase","age"]).any()
    assert (e.passed==(e.after<=.5*e.initial)).all()
    keys=["seed","kind","period","age"]
    check=e.query("phase==0 and kind=='direct'").set_index(keys)
    match=z.query("amplitude==.36 and kind=='direct'").set_index(keys).loc[check.index]
    for key in ["initial","after","pol","split","skipped","passed","split_history"]:
        assert match[key].equals(check[key])
    for h in (z.query("amplitude==.36"),e):
        at=h[h.age==3]
        assert (at.passed==(at.kind=="direct")).all()
        assert (h[h.age==360].passed==1).all()
    assert z.query("amplitude==.36 and age==3").split.min()==1
    assert e.query("age==3 and phase==0").split.min()==1
    assert e.query("period==10 and phase==.5 and age==360").skipped.max()==0
    print("Equal age at three lifetimes, reference phase")
    print(e.query("age==3 and phase==0").groupby(["period","kind"]).agg(
        {"split":"sum","passed":"sum","after":"median","sd":"median"}).round(3).to_string())
    gap=e.query("age==3").pivot(index=["seed","period","phase"],columns="kind",values="after")
    assert gap.direct.max()<gap.weather.min()
    print("Largest exposed and smallest weather error across all phases",gap.direct.max(),gap.weather.min())
    long=read("longer")
    assert len(long)==2656
    cols=["seed","kind","period","amplitude"]
    h=long.query("age==360").set_index(cols)
    y=z.query("age==360").set_index(cols).loc[h.index]
    for k in ["initial","after","split","pol","passed","skipped"]:
        assert h[k].equals(y[k])
    assert (long.query("age==1440 and amplitude==.26").passed==0).all()
    return z,e,long


def summary(z):
    keys=["age","period","amplitude","seed"]
    pair=z.set_index(keys+["kind"])[["split","passed","after"]].unstack("kind")
    assert pair.notna().all().all()
    out=[]
    for (age,period,amp),t in pair.groupby(level=["age","period","amplitude"]):
        assert len(t)==83
        rec=dict(age=age,period=period,amplitude=amp)
        for key in ("split","passed"):
            left,right=t[key,"direct"],t[key,"gray"]
            rec.update({key+"_both":int((left*right).sum()),
                        key+"_exposed_only":int((left>right).sum()),
                        key+"_gray_only":int((left<right).sum()),
                        key+"_neither":int(((left+right)==0).sum())})
        de=t["after","gray"]-t["after","direct"]
        rec.update(exposed_error=t["after","direct"].median(),gray_error=t["after","gray"].median(),
                   median_difference=de.median(),exposed_lower=(de>0).sum())
        out.append(rec)
    return pd.DataFrame(out)


def period_map():
    with np.load(CODE/"data/phase/seasonal_map.npz") as f:
        periods=f["periods"]
        k=np.where(f["mut"]==.008)[0].item()
        for amp,wanted in ((.25,[]),(.357,[8,11,14,19,26,35,47,63,85]),(.625,[26,35,47,63,85,115])):
            counts=f["split"][k,np.where(f["amps"]==amp)[0].item()]
            assert list(periods[counts>=20])==wanted
            if amp==.25:
                assert not counts.any() and periods.min()==8
            if amp==.625:
                assert (counts[periods>=375]==0).all()
            print("Period survey at",amp,"sampled periods in lifetimes with at least half split",periods[counts>=20]/10)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--table-s10", "--table-s9", nargs=2, type=Path, metavar=("RESIDUAL", "INTACT"),
                        help="Check replayed cycles and prepared step tests against the archive.")
    opt=parser.parse_args()
    result=compare()
    data,equal,follow=validation(opt.table_s10)
    short,long=summary(data),summary(follow)
    period_map()
    if opt.out:
        opt.out.mkdir(exist_ok=True,parents=True)
        for name,table in (("loss_times",result.reset_index()),("rapid_pairs",short),("long_pairs",long)):
            table.to_csv(opt.out/(name+".csv"),index=False,float_format="%.10g")
