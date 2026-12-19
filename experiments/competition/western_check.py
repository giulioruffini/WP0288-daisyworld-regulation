"""Audit the archived comparisons and report changes in competition and temperature."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from cooperation import HERE, REGIONS, SEEDS, p, sw

def read(path):
    return pd.read_csv(path, float_precision='round_trip')

def count(f):
    return f.groupby(level='stage').sum()

def analyze(path):
    frame=read(path)
    assert len(frame)==len(SEEDS)*27*2 and not frame.isna().any().any()
    assert set(frame.seed)==set(SEEDS)
    stages = [f'cycle{n:02d}' for n in range(0,47,2)] + ['steady','later','mixed']
    rows=frame.set_index(['stage','seed','sign']).sort_index()
    index=pd.MultiIndex.from_product([stages, SEEDS, [-1,1]], names=rows.index.names)
    assert rows.index.equals(index.sort_values())
    dark, light = [rows.xs(sign,level='sign') for sign in (-1,1)]
    for key in ['E_start','E_sd','E_range','missed_prior','missed_prep','E_masked','E_uniform']:
        assert (dark[key]==light[key]).all()
    np.testing.assert_allclose(light.W_start-dark.W_start,.276,rtol=0,atol=1e-14)
    # The worst case for the gap gives the west arbitrary offspring.
    assert ((light.W_end-dark.W_end)*5/8 >= .09275-1e-14).all()
    for a,b in [(dark,light),(light,dark)]:
        np.testing.assert_allclose(p.temperature(p.combined(a.W_end,b.E_live)),a.T_other,
                                   rtol=0,atol=2e-12)
    # Reuse the measurements from the two earlier batches, with all starts.
    old=read(REGIONS/'data'/'responses.csv').query("climate=='shared' and seed < 507")
    for date,stage,rule,k,n in [('cycles','cycle46','both','live',400),
                               ('cycles','cycle46','masked','masked',200),
                               ('cycles','cycle46','west','held',200),
                               ('steady','later','both','live',200)]:
        past=old[(old.date==date)&(old.rule==rule)].set_index(['seed','sign'])
        assert len(past)==n
        new=rows.loc[stage].loc[past.index]
        for col,target in [('temp0','T_start'),('east0','E_start'),('temp1','T_'+k)]:
            np.testing.assert_allclose(past[col],new[target],atol=2e-12,rtol=0)
        if k=='live':
            assert np.array_equal(new.pause_west+new.pause_live,past.wait1)
    # Shared random draws define a demanding paired test. An independently
    # chosen temperature has its original marginal law across the two signs.
    fields=['live','binary','masked','other','uniform','held']
    error=(rows[['T_'+k for k in fields]]-sw.TOPT).abs()
    error.columns=fields
    trial=error<=p.BAND
    passed=trial.groupby(level=['stage','seed']).all()
    rms=error.pow(2).groupby(level=['stage','seed']).mean().pow(.5)
    rms['independent']=np.sqrt((rms.live**2+rms.other**2)/2)
    assert not passed[['masked','held','uniform']].any().any()
    assert (passed.loc['cycle46','live']==passed.loc['cycle46','binary']).all()
    assert set(passed.loc['cycle46'].query('not live').index)=={401,452}
    # All trials with unaltered competition use the same eastern losses.
    delta=(dark.E_live-light.E_live)/.10
    assert (delta[passed.live] > 8/75).all()
    assert (delta<=dark.E_range+1e-13).all()
    sign=rows.index.get_level_values('sign').to_numpy()
    right=(rows.E_live-rows.E_start)*sign<0
    hot=(rows.T_start-sw.TOPT)*sign<0
    for stage in ['cycle46','steady']:
        assert right.loc[stage].all() and hot.loc[stage].all()
        assert rows.loc[stage,['pause_west','pause_live','pause_masked','pause_binary']].sum().sum()==0
    # Dose of differential recruitment, not just the sign.
    assert not passed.loc['steady','live'].any()
    assert not passed.loc['cycle00','live'].any()
    assert not passed.loc['later','live'].any()
    assert trial.loc['cycle46','live'].sum()==398
    assert trial.loc['cycle46','other'].sum()==0
    assert trial.loc['steady','live'].sum()==0
    out=count(passed).join(count(trial).add_suffix('_singles'))
    out['E_sign_trials']=count(right)
    out['T_sign_trials']=count(hot)
    out['E_sd_median']=dark.E_sd.groupby(level='stage').median()
    out['E_birth_gap_median']=delta.groupby(level='stage').median()
    out['E_gain_live_median_K']=((rows.T_held-sw.TOPT).abs()-
                                (rows.T_live-sw.TOPT).abs()).groupby(level='stage').median()
    out['E_absolute_change_median']=(rows.E_live-rows.E_start).abs().groupby(level='stage').median()
    out['E_reproduces_twice']=count((dark.pause_live+light.pause_live)==0)
    out['no_pause_training']=count(dark.missed_prior==0)
    out['no_pause_preparation']=count(dark.missed_prep==0)
    out['live_both_regions_reproduce']=count((dark.pause_live+light.pause_live+dark.pause_west+light.pause_west)==0)
    out=out.join(rms.groupby(level='stage').median().add_suffix('_median_RMS_K')).loc[stages]
    print(out[['live','binary','masked','E_sign_trials','E_birth_gap_median','E_absolute_change_median','E_gain_live_median_K','live_median_RMS_K','no_pause_training']].round(5).to_string())
    print(out.loc[['cycle00','cycle10','steady','cycle46','later']].T.round(5))
    print('Maximum eastern newborn contrast in steady light, minimum after cycles',
          delta.loc['steady'].max(),delta.loc['cycle46'].min())
    print('Smallest absolute shift', {s:float((rows.E_live-rows.E_start).abs().loc[s].min()) for s in ['cycle46','steady']})
    print('Median contribution to cooling or warming under each sign')
    print((rows.T_held-rows.T_live).groupby(level=['stage','sign']).median().loc[['cycle46','steady']])
    # For equal eastern responses, 1,800 altered survivors remain and even
    # a full albedo point per western birth can close only 500 / N of the gap.
    def width(b):
        return sw.SIG*((sw.TOPT+b)**4-(sw.TOPT-b)**4)/(sw.S*sw.L0)
    gap=(1800*2*p.PAINT-500)/sw.N
    assert gap-width(p.BAND) > .004 and width(9.147)<gap<width(9.1475)
    assert .6720 < (sw.N*width(p.BAND)+500)/1800 < .6721
    print('Maximum albedo width from radiation law',width(p.BAND))
    print('Minimum gap before the eastern response',gap,'Half-width at equality rounds to 9.147 K.')
    ci = read(HERE/'data'/'magnitudes.csv').set_index(['seed','sign']).sort_index()
    assert ci.index.equals(rows.loc['cycle46'].index)
    prior = rows.loc['cycle46']
    np.testing.assert_allclose(ci.full_T,prior.T_binary,atol=6e-10,rtol=0)
    for label, good, signs in [('one',0,247),('half',77,400),('full',198,400)]:
        tv = ci[label+'_T']
        ev = ci[label+'_E']
        assert not ci[label+'_pause'].any()
        assert tv.sub(sw.TOPT).abs().le(p.BAND).unstack().all(axis=1).sum()==good
        assert ((ev-prior.E_start)*ci.index.get_level_values('sign') < 0).sum()==signs
        # Independently reapply Stefan-Boltzmann balance at every post-test albedo.
        np.testing.assert_allclose((1-(5*prior.W_end+3*ev)/8)*sw.L0*sw.S,sw.SIG*tv**4,atol=1e-8,rtol=0)
    assert (rows.loc['cycle46'].missed_prior.eq(0).unstack().all(axis=1) &
            passed.loc['cycle46','live']).sum()==131
    assert out.loc["cycle46", ["live","masked","uniform","other"]].tolist()==[198,0,0,0]
    assert out.loc[["cycle10","steady"],"live"].sum()==0
    assert (out.loc[["cycle10","steady","cycle46"],"E_sign_trials"]==400).all()
    return out

if __name__ == '__main__':
    data=analyze(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'data'/'trials.csv.gz')
    if len(sys.argv)>2:
        data.to_csv(sys.argv[2], mode='x',float_format='%.10g')
