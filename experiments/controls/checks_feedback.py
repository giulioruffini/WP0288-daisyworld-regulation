"""Verify the paired interventions, distributions of shades and bright/dim comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from distribution import Inheritance
from replay import sw, LAST, STEPS

def check_switch(d):
    z=pd.read_csv(d/"disconnect.csv",float_precision="round_trip")
    assert len(z)==83*3*2*2 and not z.duplicated(["seed","signal","mutate","block"]).any()
    assert z.split_steps.le(LAST).all()
    assert z["split"].eq(1).all()
    for key,r in z.groupby(["signal","mutate","block"]):
        s,m,b=key
        assert len(r)==83 and r.no_parent.eq(0).all()
        assert r.rms.lt(r.gray).eq((s=="closed") or b==2).all()
        if s!="closed" and b==1:
            assert r.missed.gt(0).all() and r.split_steps.eq(LAST).all()
            assert r.depth_min.gt(.35).all()
        assert r.E1.lt(r.E0).all() and r.E10.lt(r.E0).eq(s=="closed").all()
    x=z.query("mutate==1").groupby(["signal","block"]).median(numeric_only=True)
    for k,target in {"closed":[13.3,13.3],"gray":[31.9,15.2],"separate":[29.7,15.3]}.items():
        np.testing.assert_array_equal(x.loc[k,"rms"].round(1),target)
    print("Paired cycles: all 83 populations in each intervention and both inheritance conditions.")
    return z

def check_action(d):
    z=check_switch(d)
    m=pd.read_csv(d/"consequence.csv",float_precision="round_trip")
    assert len(m)==83*4*2*11 and not m.duplicated(["seed","signal","sign","step"]).any()
    assert m.mean_weight.gt(1e-9/sw.N).all()
    # The observer's one-bit readout and the accuracy of regulation can diverge.
    assert (np.sign(m.loc[m.step>0,"A"]-sw.OPT)==m.loc[m.step>0,"sign"]).all()
    for j in (9,10):
        end=m[m.step==j]
        assert len(end)==4*166
        assert (abs(end["T"]-sw.TOPT)<=.5/np.sqrt(sw.K)).eq(
            end.signal.isin(["closed","return"])).all()
    assert m.query("step<=1").groupby(["seed","sign","step"]).fingerprint.nunique().eq(1).all()
    assert m.query("step<=2 and signal in ['return','held']").groupby(["seed","sign","step"]).fingerprint.nunique().eq(1).all()
    np.testing.assert_allclose(m["T"],(sw.S*sw.L0*(1.+.12*m.sign)*(1.-m.A)/sw.SIG)**.25,atol=2e-12,rtol=0.)
    A=m.groupby(["seed","signal","sign"]).A.transform("first")
    live=(m.signal=="closed")|((m.signal=="return")&(m.step>=2))
    np.testing.assert_allclose(m.T_growth,(sw.S*sw.L0*(1.+.12*m.sign)*(1.-np.where(live,m.A,A))/sw.SIG)**.25,atol=2e-12,rtol=0.)
    E=np.sqrt(((m["T"]-sw.TOPT)**2).groupby([m.signal,m.seed,m.step]).mean().unstack())
    z0=z.query('signal=="closed" and mutate==1 and block==1').sort_values("seed")
    np.testing.assert_allclose(E.loc["closed"],z0[["E"+str(i) for i in range(11)]],atol=2.e-12,rtol=0.)
    assert (E[1]<E[0]).all()
    assert (E[10]<E[0]).eq(E.index.get_level_values("signal").isin(["closed","return"])).all()
    assert ((m.query('step==10 and signal=="held"').eval('(T-295.5)*sign'))<0).all()
    med=E.groupby(level=0).median()
    for k,final in {"closed":1.9,"held":43.8,"local":40.0,"return":1.9}.items():
        np.testing.assert_array_equal(med.loc[k,[0,1,10]].round(1),[9.1,2.0,final])
    print("Shared first replacement and all 913 reference errors match. Every step had eligible parents.")

def check_selection(d):
    # Independent Gaussian calculation from the boundaries of each destination bin.
    rng=np.random.default_rng(42)
    op=Inheritance(900)
    edges=np.r_[-np.inf,(np.arange(op.n)+.5)/op.n,np.inf]
    probs=np.diff(ndtr((edges[:,None]-np.r_[op.x,sw.OPT])/sw.MUT),axis=0)
    for v in [rng.dirichlet(np.ones(op.n+2)),np.eye(op.n+2)[[0,-2,-1]].mean(axis=0)]:
        np.testing.assert_allclose(op.offspring(v[:-1],v[-1]),probs@v,rtol=0.,atol=3e-15)
    p=pd.read_csv(d/"distribution.csv")
    assert len(p)==645 and not p.duplicated(["seed","intervals","channel","noisy"]).any()
    assert (p["active"]+p.missed).eq(STEPS).all() and p["split"].eq(1).all()
    assert p.neutral_split.eq(0).all() and p["score"].gt(.35).all()
    assert p["neutral_score"].le(.35).all()
    assert p.query("noisy==0 and channel=='closed'").missed.eq(0).all()
    assert p.query("noisy==1 and intervals==1800").groupby("channel").size().eq(100).all()
    # Survival without selection is tested on the same calendar of replacement dates.
    expected=np.sqrt(p.active*(sw.D/sw.N))*sw.MUT
    assert (p.neutral_sd-expected).abs().max()<1.e-4
    print("Selected and neutral distributions: Gaussian matrix matches, 645 comparisons at three resolutions.")

def check_swing(d):
    p=pd.read_csv(d/"asymmetric.csv")
    assert len(p)==1400 and not p.duplicated(["seed","bright","dim","hi","law"]).any()
    assert p.groupby(["bright","dim","hi","law"]).size().eq(100).all()
    assert p.strict.eq(p.first_failure.eq("none")).all()
    b=pd.concat([pd.read_csv(d/f) for f in ("bounds.csv","moderate.csv")])
    b=b.query("lo==0 and hi in [1,.90] and mode=='clip'")
    q=p.query("bright==dim").copy()
    q["amplitude"]=(q.bright*1.26).round(3)
    pairs=q.merge(b,on=["seed","amplitude","hi"])
    assert len(pairs)==500 and pairs.sha256_x.eq(pairs.sha256_y).all()
    for law,counts in [("halves",[86,100]),("harmonic",[68,100])]:
        v=p.query("hi==1 and bright!=dim and law==@law")
        assert list(v.groupby("bright").strict.sum())==counts
        a=v.query("strict==1").groupby("bright").at_high.median()
        assert a.loc[.4]>a.loc[.5]
    print("Bright and dim excursions: 1,400 histories. All 500 overlapping bounds experiments match.")

def check_sequence(d):
    z=pd.read_csv(d/"sequence.csv")
    idx=["history","seed","fraction"]
    assert len(z)==108*5 and not z.duplicated(idx).any()
    assert z.seed.nunique()==84 and z["complete"].eq(1).all()
    assert z.wrong_inside.eq(0).all() and (z.decoded_outside==z.decoded-z.in_band).all()
    assert z.ends.eq(256).all() and z.steps.eq(2560).all()
    summary=z.assign(ok=z.in_band==256,bits=z.decoded==256).groupby("fraction")
    total=summary[["in_band","decoded","ok","bits"]].sum()
    assert total.index.tolist()==[0.,.25,.5,.75,1.]
    assert total.values.tolist()==[[297,14070,0,0],[12272,19869,0,0],[16837,24881,0,0],
                                   [27317,27536,72,87],[27648,27648,108,108]]
    print("All 138,240 binary endpoints checked. The light signal at every in-band endpoint was recovered.")


def check_return(d):
    from replay import ARCHIVE
    z=pd.read_csv(d/"reexposure.csv")
    assert len(z)==183*9*2 and not z.duplicated(["seed","exposure","updates","amplitude"]).any()
    assert z.groupby(["seed","exposure","updates"]).sha256.nunique().eq(1).all()
    assert z.complete.eq(z.steps==540).all()
    assert z.one_cycle.eq(z.steps>=30).all()
    assert z.measured.eq(1).all() and z.rapid.eq(z.two<=z.initial*.5).all()
    w=z[z.exposure==z.amplitude]
    old=pd.read_csv(ARCHIVE/"rechallenge.csv")
    original=old.query('history=="gradual" and arm=="constant" and matched==0')
    t=w[w.exposure==.63].merge(original,left_on=["seed","updates"],right_on=["seed","generation"])
    assert len(t)==664 and t.steps_x.eq(t.steps_y).all() and t.split_x.eq(t.split_y).all()
    other=pd.read_csv(d.parent.parent/"checks"/"asymmetric_swing"/"abrupt.csv")
    t=w.merge(other[other.up==other.down],left_on=["seed","updates","exposure"],right_on=["seed","generation","up"])
    assert len(t)==1464 and t.steps_x.eq(t.steps_y).all() and t.split_x.eq(t.split_y).all()
    pair=z[z.seed.isin(z[z.exposure==.63].seed)]
    tab=pair.groupby(["exposure","amplitude","updates"]).complete.sum().unstack()
    assert tab[600].tolist()==[80,3,82,31] and tab[1200].tolist()==[45,0,74,1]
    assert w.query("updates==600 and exposure==.63").split.sum()==83
    assert w.query("updates==600").rapid.sum()==0
    assert w.query("updates==1200 and exposure==.504").split.sum()==0
    print("Both return amplitudes used identical populations. Matched 664 original and 1,464 independent follow-ups.")


def all_checks(d):
    check_return(d)
    check_sequence(d)
    check_action(d)
    check_selection(d)
    check_swing(d)

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    all_checks(Path(__file__).parent/"data")
