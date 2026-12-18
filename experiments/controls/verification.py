"""Test counts, paired observations and all overlapping archived experiments."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from check_replay import common,read,histories,more
from replay import ANNEX,HERE,sw
from checks_feedback import all_checks
import phase


def same(a,b,idx,fields):
    a=a.set_index(idx).sort_index()
    b=b.set_index(idx).sort_index()
    assert a.index.equals(b.index) and a.index.is_unique
    for name in fields.split():
        if not pd.api.types.is_numeric_dtype(a[name]):
            assert a[name].equals(b[name]),name
        else:
            np.testing.assert_allclose(a[name],b[name],rtol=0.,atol=1.e-11,equal_nan=True,err_msg=name)


def repeats(d):
    noise=read(d/"noise.csv")
    common(noise)
    entry=read(d/"entry.csv")
    assert len(noise)==len(entry)==400
    same(noise,entry,["seed","setting","noisy"],"phase sha256 measured split initial one two rapid")
    assert entry.early_rapid.eq(entry.early_two<=.5*entry.early_initial).all()
    spread=entry[entry.setting=="spread"]
    assert abs(spread.phase*30+spread["head"]-1380).max()<=.50000001
    print("New phase and light controls agree at 400 final distributions.")
    size=read(d/"size.csv")
    common(size)
    assert len(size)==1200 and not size.duplicated(["seed","n","history","mixture"]).any()
    assert np.isclose(.99*(.75/.99)+.01*5**2,1.)
    same(size.query("n==8000 and mixture==0"),read(d/"histories.csv").query(
         "arm=='exposure' and history!='full'"),["seed","history"],
         "sha256 first_miss missed longest last_miss tail_clear rms mean sd initial one two measured rapid")
    print("Independent variable-size simulator matches all 200 trajectories at 8,000 sites.")
    long=read(d/"long.csv")
    assert len(long)==240 and long.stopped.eq(long.updates).all()
    assert ((long.updates-8000)//long.period>=20).all()
    assert long.extended_split.eq(long.extended_score>.35).all()
    with np.load(phase.ARCHIVE) as x:
        for period in (35,115,375):
            cell=phase.cell_index(x,(.008,.625,period))
            block=long[long.period==period]
            assert len(block)==40 and x["failed"][cell]==0
            assert block.original_split.sum()==x["split"][cell]
    assert not long[long.period>=300].extended_split.any()
    print("The 8,000-update survey scores reproduce three archived counts. All 240 extensions completed.")


def groups(d):
    confirm=read(d/"confirm.csv")
    ref=read(HERE.parent/"checks"/"dwell_states"/"confirm.csv")
    assert len(confirm)==384
    same(confirm,ref,["levels","ramp","hold","total","q","seed"],"ratio skipped usual exact reading")
    np.testing.assert_allclose(confirm.correct/confirm.n_test,confirm.reading,rtol=0.,atol=1.e-15)
    assert confirm.late_missed.le(confirm.missed_updates).all()
    print("All 384 held-out random histories agree with the reported readout and group scores.")
    g=read(d/"groups.csv")
    assert len(g)==304 and not g.duplicated(["seed","levels","amplitude","noisy"]).any()
    assert g.strict.eq(g.missed==0).all()
    z=g.query("original==1 and amplitude==.63 and noisy==0 and strict==1")
    assert z.groupby(["levels","mode40"]).size().to_dict()=={(2,3):16,(3,3):12,(3,4):3}
    fresh=g.query("original==0 and strict==1")
    assert fresh.groupby("levels").size().to_dict()=={2:23,3:24}
    assert fresh.query("levels==2")[["mode30","mode40","mode60"]].eq(3).all().all()
    a=read(d/"removal.csv")
    b=read(d/"fitness.csv")
    k=["levels","seed","phase"]
    assert len(a)==len(b)==1236 and a.groupby(k).arm.nunique().eq(3).all()
    assert a.groupby(k).mu.agg(np.ptp).max()<1.e-12
    assert a.loc[a.arm!="outer"].groupby(k).variance.agg(np.ptp).max()<1.e-12
    assert a.query('arm=="intact"').groups.eq(3).all()
    means=g[g.strict.eq(1)&g.noisy.eq(0)&g.amplitude.eq(.63)].groupby("levels").size()
    assert means.to_dict()=={2:39,3:39}
    assert a.groupby("levels").seed.nunique().to_dict()=={2:39,3:38}
    # One uninterrupted three-level history had no eligible three-group phase.
    available=g.query("strict==1 and noisy==0 and amplitude==.63")
    assert set(map(tuple,available[["levels","seed"]].values))-set(map(tuple,a[["levels","seed"]].values))=={(3,24)}
    assert b.groupby(k).arm.nunique().eq(3).all()
    assert b.query('arm=="rare"').begin.eq(80).all()
    assert b.query('arm=="outer"').count12.eq(0).all()
    assert b.miss12.eq(0).all()
    same(a.query("arm!='pair'"),b.query("arm!='rare'").rename(
        columns={"rms1":"rms","miss1":"missed"}),k+["arm"],"rms missed")
    np.testing.assert_allclose(b.log_holds+b.log_ramps,b.log1,rtol=0.,atol=1.e-11)
    agg=b.groupby(["levels","seed","arm"]).mean(numeric_only=True)
    assert (agg.rms1.unstack().intact>agg.rms1.unstack().outer).all()
    assert (agg.count1.unstack().rare>80).all()
    assert (agg.count12.unstack().rare>80).all()
    print("The 412 mean-preserving interventions agree with all 824 independent first-cycle replays.")


def sensitivity(d):
    sample=read(d/"sampling.csv")
    assert len(sample)==480
    assert sample.strict.eq(sample.missed.eq(0)).all()
    assert sample.rapid.eq(sample.two<=sample.initial/2).all()
    same(sample.query("rule=='one' and period>4"),
         read(d/"fast.csv").query("amplitude==.28 and period in [5,10] and seed<47"),
         ["seed","period"],"sha256 missed strict two rapid")
    ground=read(d/"ground.csv")
    assert len(ground)==880
    old=read(ANNEX/"data"/"sites.csv")
    same(ground[ground.h.isin([0.,.5,1.])],old,["seed","h","amp"],
         "n_split end_split sd survived minimum final direct births rmse fixed")
    print("Eighty single-reading runs and 240 experiments with variable cover reproduce the original results.")
    heat=read(d/"budget.csv")
    assert len(heat)==2904 and not heat.duplicated(["period","tau","seed"]).any()
    assert heat.alive.eq(heat.completed==1380).all()
    assert heat.transfer_prepared.isna().equals(heat.alive.eq(0))
    assert heat.transfer_halved.notna().equals(heat.transfer_measured.ge(3))
    assert heat.transfer_halved.eq(1).equals(heat.transfer_living3<=heat.transfer_fixed3/2)
    for p,file in ((30,"budget"),(60,"thermal_checks")):
        old=read(ANNEX/"data"/(file+".csv.gz")).query("seed<31 and history=='gradual' and law=='budget'")
        if p==60:old=old.query("nodes==0 and period==60")
        old=old[old.tau.isin(heat.tau)]
        assert len(old)==(264 if p==30 else 240)
        same(heat[(heat.period==p)&(heat.tau.isin(old.tau))],old,["seed","tau"],
             "completed alive split gray sd error passive transfer_halved")
    tele=read(d/"telegraph.csv")
    common(tele)
    assert len(tele)==1200 and not tele.duplicated(["seed","kind","dwell","amplitude"]).any()
    assert (tele.query("kind=='fixed'").changes==(1379//tele.query("kind=='fixed'").dwell)).all()
    print("The storage map recovers 504 prior runs. All 1,200 switching histories have valid records.")


def drivers(d):
    z=read(d/"drivers.csv")
    assert len(z)==664 and not z.duplicated(["seed","sign","kind"]).any()
    main=z[z.kind!="cancel"]
    assert main.groupby(["seed","sign"]).first_hash.nunique().eq(1).all()
    assert main.groupby(["seed","sign"]).T0.nunique().eq(1).all()
    for i in [0,1,2,10]:
        rhs=sw.S*sw.L0*(1+z.ell)*(1-z["A"+str(i)])+z.flux
        np.testing.assert_allclose(sw.SIG*z["T"+str(i)]**4,rhs,rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(main.flux_est,main.flux,rtol=0.,atol=1.e-9)
    np.testing.assert_allclose(main.ell_est,main.ell,rtol=0.,atol=1.e-10)
    errors=np.sqrt(((main[["T0","T1","T2"]]-sw.TOPT)**2).groupby([main.kind,main.seed]).mean())
    assert errors.T2.le(.5*errors.T0).all()
    obs=read(d/"histories.csv").query("arm=='exposure' and history=='gradual' and strict==1")
    x=errors.loc["light"]
    np.testing.assert_allclose(x.T2,obs.two,rtol=0.,atol=1.e-10)
    print("All 83 response curves agree with the baseline. Equal starting power gave identical first replacements.")


def duration(d):
    z=read(d/"duration.csv")
    k=["seed","amplitude","period","arm"]
    assert len(z)==539*2*9 and not z.duplicated(k+["updates"]).any()
    assert z.groupby(k).size().eq(9).all() and z.rapid.eq(z.two<=z.initial*.5).all()
    assert z.sort_values("updates").groupby(k).missed.diff().dropna().ge(0).all()
    old=read(d/"switches.csv").query("arm in ['exposed','founder']")
    later=z[z.updates==3600].set_index(k).sort_index()
    commonkeys=later.index.intersection(old.set_index(k).index)
    assert len(commonkeys)==2*(83+24*2)
    same(later.loc[commonkeys].reset_index(),old.set_index(k).loc[commonkeys].reset_index(),k,
         "sha256 missed two rapid")
    print("All repeated histories agree at 360 lifetimes, including the 83 pairs given the faster cycle.")


def offsets(d):
    z=read(d/"offsets.csv")
    k=["seed","amplitude","period","arm","offset"]
    assert len(z)==216*2*9 and not z.duplicated(k+["updates"]).any()
    assert z.groupby(k).size().eq(9).all() and z.rapid.eq(z.two<=z.initial*.5).all()
    assert z.sort_values("updates").groupby(k).missed.diff().dropna().ge(0).all()
    orig=read(d/"duration.csv")
    base=orig[orig.seed.isin(z.seed) & orig.amplitude.isin(z.amplitude) & (orig.period==12)].copy()
    base["offset"]=0.
    paired=pd.concat([base,z])
    assert paired[paired.updates==0].groupby(["seed","arm"]).sha256.nunique().eq(1).all()
    a=paired[paired.updates==1380]
    q=a[a.arm=="founder"].groupby(["amplitude","offset"]).rapid.sum().unstack()
    assert q[0.].tolist()==[24,4,0] and q.iloc[:,1:].eq(24).all().all()
    assert a[a.arm=="exposed"].rapid.eq(1).all()
    print("All 216 shifted pairs start from the same populations as their unshifted controls.")


def limits(d):
    from bounds import boundary, starting, AMPLITUDES
    from replay import ARCHIVE, SEEDS
    for m in ("clip","reflect"):
        y=np.array([.1,.3,.9])
        np.testing.assert_array_equal(boundary(y.copy(),m,.1,.9),y)
    x=np.array([-2.2,-.25,1.02,2.1,3.8])
    np.testing.assert_allclose(boundary(x,"reflect",0.,1.),[.2,.25,.98,.1,.2],atol=1.e-14)
    z=pd.concat([read(d/"bounds.csv"),read(d/"moderate.csv")])
    k=["seed","amplitude","lo","hi","mode"]
    assert len(z)==3800 and not z.duplicated(k).any()
    assert z.groupby(k[1:]).size().eq(100).all()
    assert (z.top_bin>=z.at_high).all() and (z.bottom_bin>=z.at_low).all()
    assert z[z["mode"]=="reflect"][["at_low","at_high"]].eq(0).all().all()
    assert z.Amin.ge(z.lo).all() and z.Amax.le(z.hi).all()
    assert z.rapid.eq(z.two<=.5*z.initial).all()
    reference=read(d/"histories.csv").query('history=="gradual" and arm=="exposure"')
    archived=z.query("amplitude==.63 and mode=='clip' and hi==1")
    same(archived,reference,["seed"],"sha256 first_miss missed longest split rapid two rms")
    r=read(d/"recovery.csv")
    key=["seed","amplitude","mode"]
    p=r.query('part=="initial"')
    sel=z.query("hi==1 and amplitude in [.504,.63]")
    same(p,sel,key,"strict")
    good=p.query('strict==1')
    same(good,sel.query("strict==1"),key,"sha256 rapid split sd at_high high_count top_bin two")
    assert len(r)==len(p)+2*len(good)
    assert r.query('part=="constant"').gray.eq(1).all()
    new=read(d/"challenge.csv")
    assert len(new)==1200 and not new.duplicated(k+["history"]).any()
    u=new.query('history=="gradual"')
    v=z.merge(u[k],on=k,how="inner",validate="1:1")
    same(v,u,k,"sha256 missed rapid split")
    assert new.status.eq("interrupted").eq(new.missed>0).all()
    base=new.query('history=="gradual" and amplitude==.63 and hi==1 and mode=="clip" and status=="complete"')
    assert len(base)==83
    same(base,read(ARCHIVE/"binary.csv").query("history=='gradual'"),["seed"],
         "hits end class_errors initial_hits")
    with np.load(ARCHIVE/"trajectories.npz") as a, np.load(d/"profiles.npz") as b:
        h=np.vstack([a["gradual_7_initial"],a["gradual_7_constant"][1:],a["gradual_7_restore"][1:]])
        np.testing.assert_array_equal(h,b["630_clip"])
        assert b["630_clip"].shape==(213,100)
        for key in b.files:
            if key.endswith("_path"):continue
            assert b[key].sum(axis=1).tolist()==[sw.N]*213
        seed7=a["gradual_7_population"]
        np.testing.assert_array_equal([(seed7>=.5).sum(),(seed7==1).sum(),(seed7>=.99).sum()],[3592,349,819])
        assert all((a[f"gradual_{i}_population"]==1).sum()==n for i,n in
                   archived.query("strict==1")[["seed","at_high"]].itertuples(index=False))
    delta=1/np.sqrt(sw.K)
    bound=((sw.TOPT+delta)/(sw.TOPT-delta-sw.Q))**4
    assert 2.166<bound<2.167
    for amp in AMPLITUDES:
        light=np.array([starting(s,"gradual",amplitude=amp)[1][-540:] for s in SEEDS])
        ratio=light.max(axis=1)/light.min(axis=1)
        assert np.all((ratio>bound)==(amp>=.441))
        if amp==.504:
            assert 2.478<min(ratio)<2.479 and 2.756<max(ratio)<2.757
    print("All 3,800 shade-limit histories are consistent. The binary baseline and all 213 histograms agree.")


def coupling(d):
    z=pd.concat([read(d/"coupled.csv"),read(d/"shared_only.csv")],ignore_index=True)
    k=["seed","amplitude","signal"]
    assert len(z)==1500 and not z.duplicated(k).any()
    assert z.groupby(k[1:]).size().eq(100).all()
    for x in ("nn","rn","nr","rr"):
        assert z[x+"_rapid"].eq(z[x+"_two"]<=z[x+"_initial"]*.5).all()
        assert z[x+"_measured"].eq(z[x+"_two"].notna()).all()
    original=read(d/"bounds.csv").query('mode=="clip" and hi==1 and amplitude in [.36,.504,.63]')
    same(z[z.signal=="closed"],original,["amplitude","seed"],"sha256 split rms fixed_rms rapid")
    # The paper stops at the first missed reproduction. All three interrupted
    # comparisons must recover the same stopping update before allowing adults to wait.
    founders=read(sw.HERE/"data"/"founders.csv").query('founder=="identical"')
    for signal,arm in [("closed","gradual"),("gray","clamped"),("shared","no_local")]:
        trial=z[(z.signal==signal)&(z.amplitude==.63)]
        ref=founders[founders.arm==arm].rename(columns={"steps":"first_miss","complete":"strict"})
        same(trial,ref,["seed"],"first_miss strict")
    shared=z[z.signal=="shared"]
    assert len(shared)==300 and shared.split.sum()==0 and shared.strict.sum()==0
    assert shared.rr_rapid.sum()==0 and shared.nn_rapid.sum()==0
    main=z[z.amplitude==.63]
    for kind,continuous,split in (("closed",83,100),("shared",0,0),("gray",0,100),
                                  ("separate",0,100),("constant",100,0)):
        part=main[main.signal==kind]
        assert (part.strict.sum(),part.split.sum())==(continuous,split)
    # Independent reference, with all adults allowed to wait through an interruption.
    reported={(a,s):e for a,row in [(.36,[11.5,40.2,31.1,15.5,15.5]),(.63,[13.8,32.2,29.9,27.9,27.8])]
              for s,e in zip(["closed","gray","separate","constant","shared"],row)}
    for (a,kind),e in reported.items():
        cell=z[(z.amplitude==a)&(z.signal==kind)]
        assert round(cell.rms.median(),1)==e
    assert z[z.signal=="gray"].nn_rapid.sum()==0
    assert z[z.signal=="gray"].split.sum()==300
    print("Recovered 300 ordinary exposures, 300 archived stopping times and all ten independent reference errors.")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=HERE/"data")
    p.add_argument("tests",nargs="*")
    args=p.parse_args()
    for test in (args.tests or ["histories","fast","switches","repeats","groups","sensitivity","drivers","duration","offsets","limits","coupling","feedback"]):
        if test in ("histories","fast","switches"):
            r=read(args.data/(test+".csv"))
            if test=="histories":histories(r)
            else:more(r,test=="fast")
        else:{"groups":groups,"repeats":repeats,"sensitivity":sensitivity,
              "drivers":drivers,"duration":duration,"offsets":offsets,"limits":limits,"coupling":coupling,"feedback":all_checks}[test](args.data)
