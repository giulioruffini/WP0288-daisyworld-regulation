"""Verify every comparable stopped history against the WP0288 records."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from replay import ANNEX,ARCHIVE,HERE,SEEDS,STEPS,LAST


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def common(r):
    assert r.strict.eq(r.missed==0).all() and r.strict.eq(r.steps==r.first_miss).all()
    assert r.missed.ge(0).all() and r.missed.le(r.steps).all()
    assert r.longest.le(r.missed).all() and r.last_miss.le(r.steps).all()
    assert r.tail_missed.le(r["tail"]).all() and r.tail_missed.le(r.missed).all()
    assert r.tail_clear.eq(r.last_miss<=r.steps-r["tail"]).all()
    assert r.tail_clear.eq(r.tail_missed==0).all()
    assert r.measured.eq(r.two.notna()).all()
    assert r.rapid.eq(r.two<=r.initial*.5).all()
    assert r.sha256.str.len().eq(64).all()


def contrast(r,group):
    r=r.copy()
    r["lost_pct"]=100*r.missed/r.steps
    r["tail_pct"]=100*r.tail_missed/r["tail"]
    g=r.groupby(group)
    counts=g[["strict","tail_clear","split","measured","rapid"]].sum()
    rates=g[["lost_pct","tail_pct","longest","rms","fixed_rms","initial","two","sd"]].median()
    print(pd.concat([g.size().rename("n"),counts,rates],axis=1).round(3).to_string())


def histories(r):
    common(r)
    assert len(r)==516
    keys=["seed","history"]
    a=r[r.arm=="exposure"]
    assert a.groupby("history").size().to_dict()==dict(full=100,gradual=100,late=100)
    assert a.steps.eq(STEPS).all() and r["tail"].eq(LAST).all()
    b=a[a.history!="full"].set_index(keys).sort_index()
    ref=read(ARCHIVE/"status.csv").set_index(keys).sort_index()
    assert b.index.equals(ref.index) and b.index.is_unique
    assert b.first_miss.eq(ref.steps).all() and b.strict.eq(ref.established).all()
    assert b.loc[b.strict==1,"sha256"].eq(ref.loc[ref.established==1,"sha256"]).all()
    keys+=["arm"]
    x=r[r.arm!="exposure"].set_index(keys).sort_index()
    z=read(ARCHIVE/"outcomes.csv").query('arm in ["abrupt","restore"]').set_index(keys).sort_index()
    assert x.index.equals(z.index) and x.index.is_unique
    assert x.first_miss.eq(z.steps).all() and x.strict.eq(z.complete).all()
    alive=x.strict.eq(1)
    for k in ("split","mean","sd"):
        np.testing.assert_allclose(x.loc[alive,k],z.loc[alive,k],atol=1.e-12,rtol=0.)
    print("All 200 initial stopping times, 108 final population hashes and 216 returns agree.")
    contrast(r,["arm","history"])
    contrast(r[r.arm!="exposure"],["arm"])
    contrast(a,["history","strict"])


def more(r,fast):
    common(r)
    if fast:
        z=pd.concat([read(ANNEX/"data"/p) for p in ("gray_constant.csv","gray_cycles.csv")])
        z=z[(z.weather==0)&(((z.amplitude==.28)&(z.rise==0))|(z.amplitude==.36)|
                             ((z.amplitude==.63)&(z.rise==840)))].copy()
        z["history"]=np.where(z.rise==0,"full","gradual")
        co=r.query("amplitude!=.63 or history!='full'")
        keys=["amplitude","period","history","seed"]
        assert len(r)==1500 and len(co)==1200 and not r.duplicated(keys).any()
    else:
        z=read(ANNEX/"data"/"history_test.csv")
        keys=["amplitude","period","arm","seed"]
        co=r
        assert len(r)==1328 and not r.duplicated(keys).any()
    a=co.set_index(keys).sort_index()
    z=z.set_index(keys).sort_index()
    assert a.index.equals(z.index) and a.index.is_unique
    assert a.first_miss.eq(z.steps).all()
    assert a.strict.eq(z.completed if fast else z.survived).all()
    j=a.strict.eq(1)
    if fast:
        assert a.loc[j,"sha256"].eq(z.loc[j,"sha256"]).all()
    else:
        for k in ("mean","sd"):
            np.testing.assert_allclose(a.loc[j,k],z.loc[j,"end_"+k],atol=1e-12,rtol=0.)
    assert a.loc[j,"rapid"].eq(z.loc[j,"passed"]).all()
    np.testing.assert_allclose(a.loc[j,"two"],z.loc[j,"after"],rtol=0.,atol=1e-12,equal_nan=True)
    print(f"All {len(a)} comparable interruption times and {j.sum()} uninterrupted histories agree.")
    contrast(r,keys[:-1])


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions.")
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"data"
    for name in (sys.argv[2:] or ["histories","fast","switches"]):
        r=read(folder/(name+".csv"))
        if name=="histories":histories(r)
        else:more(r,name=="fast")
