"""Audit thermal experiments, independent limiting cases and the interpretation of the controls."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from heat_budget import HERE, RAW, TOPT, SIG, S, PERIOD, Q, check_balance
from free_thermal import GAINS

DATA=HERE/"data"


def table(name):
    return pd.read_csv(DATA/(name+".csv.gz"),float_precision="round_trip")


def summarize(x):
    out=[]
    for (name,law,p,n,t),rows in x.groupby(["history","law","period","nodes","tau"]):
        assert len(rows)==100 and rows.seed.nunique()==100
        assert np.array_equal(rows.alive,rows.completed==1380)
        live=rows.query("alive==1")
        assert rows.error.count()==len(live)==rows.split.count()
        assert rows.passive.notna().all()
        assert ((live.split+live.gray)<=1).all()
        assert (live.sustained<=live.split).all()
        line=dict(history=name,law=law,period=p,nodes=n,tau=t,completed=len(live),split=live.split.sum(),
                  all_final=live.sustained.sum(),gray=live.gray.sum(),passive_viable=rows.passive_ok.sum(),
                  passive_all=rows.passive.median(),passive_matched=live.passive.median(),living=live.error.median(),
                  living_lower=(live.error<live.passive).sum(),median_updates=rows.completed.median())
        for test in ("transfer","own"):
            ok=live[test+"_measured"]>=3
            assert np.array_equal(live.loc[ok,test+"_living1"],live.loc[ok,test+"_fixed1"])
            passed=live.loc[ok,test+"_living3"]<=.5*live.loc[ok,test+"_fixed3"]
            assert np.array_equal(passed,live.loc[ok,test+"_halved"])
            line[test+"_attempts"]=int(ok.sum())
            line[test+"_pass"]=int(passed.sum())
            for j in (3,10,30):
                observed=live[live[test+"_measured"]>=j]
                line[f"{test}_measured{j}"]=len(observed)
                for rule in ("living","fixed"):
                    k=f"{test}_{rule}{j}"
                    line[k]=observed[k].median()
        out.append(line)
    return pd.DataFrame(out)


def check_budgets():
    check_balance()
    base=table("budget").assign(period=PERIOD,nodes=0)
    extra=table("thermal_checks")
    assert len(base)==3400 and len(extra)==5000
    data=pd.concat([base,extra],ignore_index=True)
    s=summarize(data)
    # The passive surface sees the same weather for both early histories, but a
    # different imposed envelope before the common last 18 cycles.
    status=pd.read_csv(RAW/"status.csv").set_index(["history","seed"]).sort_index()
    orig=base.query("tau==0").set_index(["history","seed"]).sort_index()
    np.testing.assert_array_equal(status.steps,orig.completed)
    refs=pd.read_csv(DATA/"intact.csv",float_precision="round_trip")
    check=refs.query("time==1380 and condition=='training'").set_index("seed").sort_index()
    live0=orig.loc["gradual"].query("alive==1")
    np.testing.assert_array_equal(live0.transfer_living3,check.error2)
    for k in ("own","transfer"):
        np.testing.assert_array_equal(live0[k+"_living3"],check.error2)
    for n in (4,8):
        for p in (30,60):
            rhs=extra.query("tau==0 and period==@p and nodes==@n").set_index("seed")
            lhs=data.query("history=='gradual' and tau==0 and law=='budget' and nodes==0 and period==@p").set_index("seed")
            for key in ["completed","split","sd","error","passive","own_living10"]:
                np.testing.assert_array_equal(lhs[key],rhs[key])
    with np.load(DATA/"budget_examples.npz") as samples:
        for r in base.query("seed==7 and law=='budget'").itertuples():
            z=samples[r.history+"_"+str(r.tau)]
            assert z.shape==(1380,4)
            assert np.isclose(np.sqrt(np.mean((z[-540:,0]-TOPT)**2)),r.passive)
            last=min(r.completed+1,1380)
            assert np.all(np.isfinite(z[:last,1:])) and np.all(np.isnan(z[last:,1:]))
            if r.alive:
                assert np.isclose(np.sqrt(np.mean((z[-540:,1]-TOPT)**2)),r.error)
            if r.tau==0.:
                np.testing.assert_allclose(z[:last,1]**4*SIG,S*z[:last,3]*(1.-z[:last,2]),atol=1.e-9,rtol=0.)
            else:
                # The exact separated solution integrates to one update.
                eq=(S*z[:last,3]*(1-z[:last,2])/SIG)**.25
                before=np.r_[TOPT,z[:last-1,1]]
                after=z[:last,1]
                F=lambda t:np.log(abs((eq+t)/(eq-t)))+2*np.arctan(t/eq)
                good=(abs(after-eq)>1.e-5)&(abs(before-eq)>1.e-5)
                ell=eq[good]
                with np.errstate(divide="ignore",invalid="ignore"):
                    dt=(F(after)-F(before))[good]/(ell/TOPT)**3*r.tau
                np.testing.assert_allclose(dt,1.,rtol=0.,atol=2.e-7)
    a=s.query("history=='gradual' and law=='budget' and nodes==0")
    agg=a.set_index(["period","tau"])
    assert agg.loc[(30,0),"completed"]==83
    assert agg.loc[(30,1),"completed"]==18
    assert all(agg.loc[(30,i),"completed"]==0 for i in [2,3,5,8])
    assert all(agg.loc[(30,i),"gray"]==100 for i in [20,30,60])
    assert all(agg.loc[(30,i),"passive_viable"]==100 for i in [20,30,60])
    # The temperature test on copies removes heat storage in both groups.
    slow=agg.loc[(60,1)]
    assert slow.completed==slow.split==slow.transfer_attempts==100 and slow.transfer_pass==0
    passive=agg.loc[(30,20)]
    assert passive.transfer_attempts==100 and passive.transfer_pass==0
    assert np.isclose(passive.passive_matched,6.2,atol=.05)
    assert np.isclose(passive.living,6.3,atol=.05)
    averaged=s.query("history=='gradual' and law=='budget'").set_index(["period","tau","nodes"])
    for n,expected in [(4,96),(8,97)]:
        assert averaged.loc[(30,1,n),"completed"]==averaged.loc[(30,3,n),"completed"]==0
        assert averaged.loc[(60,3,n),"completed"]==averaged.loc[(60,3,n),"split"]==expected
    f=agg.loc[(60,3)]
    assert f.completed==f.split==f.living_lower==f.transfer_pass==99
    assert np.isclose(f.living,11.43,atol=.005) and np.isclose(f.passive_matched,26.03,atol=.005)
    print(a[["period","tau","completed","split","gray","passive_matched","living","transfer_pass"]].round(2).to_string(index=False))
    print("Robustness at thermal time 3")
    print(s.query("history=='gradual' and tau==3")[["period","law","nodes","completed","split","living_lower"]].to_string(index=False))
    return s


def check_motion():
    g=pd.read_csv(GAINS,float_precision="round_trip").set_index("seed")
    f=table("free_pairs")
    assert len(f)==83*6 and (f.steps==6000).all()
    for tau,z in f.groupby('tau'):
        z=z.set_index("seed").sort_index()
        # Verify the roots by the characteristic polynomial in the alternative
        # clock in which temperature advances just before the replacements.
        h=np.exp(-(g.temp/TOPT)**3/tau) if tau else 0.*g.temp
        b=1.+Q*g.chi
        det=h*b
        trace=b+h-g.chi*g.c*(1.-h)
        np.testing.assert_allclose(trace,z.trace,atol=1.e-12)
        np.testing.assert_allclose(det,z.det,atol=1.e-12)
        assert np.array_equal((det<1.),z.modulus<1.)
        assert np.all(1.-trace+det>0) and np.all(1.+trace+det>0)
        if tau==12:
            assert (z.imag>0).all() and (z.rms<1.e-6).all()
        if tau==30:
            assert (z.imag>0).all() and (z.rms>9.).all() and z.period.between(46.,49.).all()
            print("Fixed pair. Threshold",z.threshold.min(),z.threshold.max(),"period",z.period.median())
    stats=table("free_population")
    assert len(stats)==83*3+100*5 and stats.query('entered==1').alive.min()==1
    s=stats.groupby(["kind","tau"]).agg({"alive":"sum","split":"sum","gray":"sum",
                                          "early_sd":"median","late_sd":"median"})
    assert s.loc[("pair",30),"split"]==s.loc[("copy",30),"split"]==83
    assert s.loc[("mutation",30),"gray"]==83
    original=table("budget").query("law=='budget' and history=='gradual'").set_index(["seed","tau"])
    for row in stats.query('kind=="throughout"').itertuples():
        prior=original.loc[(row.seed,row.tau)]
        assert prior.alive==row.entered
        if row.entered:
            assert row.A0==prior.A and row.T0==prior['T'] and row.gray==1
    with np.load(DATA/"free_examples.npz") as z:
        for r in stats.query('seed==7 and entered==1').itertuples():
            assert z[r.kind+"_"+str(r.tau)].shape==(3600,2)
            np.testing.assert_allclose(z[r.kind+"_"+str(r.tau)][-360:,0].std(),r.late_sd)
    print(s.round(3).to_string())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path)
    opt=ap.parse_args()
    check_motion()
    results=check_budgets()
    if opt.out:
        results.to_csv(opt.out,index=False,float_format="%.10g")
