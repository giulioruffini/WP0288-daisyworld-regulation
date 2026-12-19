"""Checks for the analytic results and the archived evidence used in WP0288."""
import collections
from itertools import combinations, product
from statistics import NormalDist
import unittest
from unittest.mock import Mock, patch

import numpy as np

import switch
from binary import BAND, BLOCK, HIGH, LOW, classes, decode, enter, load_csv, temperature
from coding import check_code, decode_kelvin, lz78_decode, lz78_encode
from growth import WINDOWS, compare, first_streak, log_growth
from response import check_derivative
from switch import D, HERE, K, L0, N, OPT, Q, S, SIG, TOPT, distribution, snapshot

DATA=HERE/"data/gray"


class FormulaTests(unittest.TestCase):
    def test_equal_gray_planets(self):
        # The constructed pair in Section 1 uses the same offsets as the rare-shade test.
        shades=OPT+np.array([-.25,.25])
        self.assertAlmostEqual(shades.mean(),OPT)
        self.assertAlmostEqual(temperature(shades.mean(),L0),TOPT)
        for dt,expected in ((-5.,[1.,.6735]), (0.,[.918375,.918375]), (5.,[.6735,1.])):
            light=SIG*(TOPT+dt)**4/(S*(1-OPT))
            T=temperature(shades.mean(),light)
            self.assertAlmostEqual(T,temperature(OPT,light))
            local=T+Q*(shades.mean()-shades)
            weights=np.maximum(0.,1-K*(local-TOPT)**2)
            np.testing.assert_allclose(weights,expected,rtol=0,atol=5.e-14)
            F=D/N*(weights@shades/weights.sum()-shades.mean())
            self.assertAlmostEqual(F,np.sign(dt)*.00487750224081267)
            env=np.array([[shades.mean(),T,weights.mean()]])
            g=np.exp(log_growth(env,shades)[0][0])
            np.testing.assert_allclose(g,1-D/N+D/N*weights/weights.mean(),atol=5.e-14)
            self.assertAlmostEqual(.5*(g[1]-1)*(shades[1]-shades[0]),F)

    def test_classical_cover_and_fixed_replacement(self):
        # The total birth rate changes under the constraint. Parent shares do not.
        ad,ag,al=.1,.5,.9
        gamma=.30
        for c,p,wd,wl in product((.25,.78,1.),(0.,.3,.5,1.),(0.,.4,1.),(0.,.55,1.)):
            u,v,g=c*(1-p),c*p,1-c
            bd,bl=g*u*wd,g*v*wl
            du,dv=bd-gamma*u,bl-gamma*v
            bright=(al-ag)*bl+(ag-ad)*gamma*u
            dark=(ag-ad)*bd+(al-ag)*gamma*v
            self.assertAlmostEqual((ad-ag)*du+(al-ag)*dv,bright-dark)
            w=(1-p)*wd+p*wl
            b=g*w
            self.assertAlmostEqual(du+dv,c*(b-gamma))
            if w==0:
                self.assertEqual(bl+bd,0.)
                continue
            pi=p*wl/w
            self.assertAlmostEqual((dv-p*(du+dv))/c,b*(pi-p))
            if b>0:
                self.assertAlmostEqual(bl/(bl+bd),pi)
            dlight=gamma*(pi-p)
            ddark=gamma*((1-pi)-(1-p))
            self.assertAlmostEqual(ddark+dlight,0.)
            self.assertAlmostEqual((D/N)*(pi-p),(D/N)*p*(1-p)*(wl-wd)/w)
        self.assertAlmostEqual(.01*(.8-.5),.003)
        self.assertAlmostEqual((D/N)*(2/3-.5),1/60)

    def test_continuous_seeding_changes_cover_and_share(self):
        # S3.3 adds the same source per unit of bare ground for each type.
        for cover,light,seed in product((.25,.78,1.),(0.,.3,.5,1.),(0.,.001)):
            bare=1-cover
            dark_weight,light_weight,death=.4,.8,.3
            dark_rate=cover*(1-light)*(bare*dark_weight-death)+seed*bare
            light_rate=cover*light*(bare*light_weight-death)+seed*bare
            cover_rate=dark_rate+light_rate
            mean=(1-light)*dark_weight+light*light_weight
            self.assertAlmostEqual(cover_rate,cover*(bare*mean-death)+2*seed*bare)
            selection=bare*light*(1-light)*(light_weight-dark_weight)
            self.assertAlmostEqual((light_rate-light*cover_rate)/cover,
                                   selection+seed*bare*(1-2*light)/cover)

    def test_surface_and_replacement_flows(self):
        # Compare cover, local contrast and the expected change for unequal weights.
        bare,dark,light=.5,.25,.75
        for c1,c2 in ((0.,0.),(.25,.55),(.8,.2)):
            A=(1-c1-c2)*bare+c1*dark+c2*light
            self.assertAlmostEqual(A,bare+c1*(dark-bare)+c2*(light-bare))
        for p in (.2,.5,.75):
            A=(1-p)*dark+p*light
            eps=1.e-6
            dT=(temperature(A+eps*(light-dark),L0)-temperature(A-eps*(light-dark),L0))/(2*eps)
            self.assertAlmostEqual(dT,-temperature(A,L0)*(light-dark)/(4*(1-A)),places=6)
            for T in (TOPT-4,TOPT,TOPT+4):
                wd,wl=1-K*(T+Q*(A-np.array([dark,light]))-TOPT)**2
                self.assertGreater(min(wd,wl),0)
                self.assertAlmostEqual(wl-wd,2*K*Q*(light-dark)*(T-TOPT+Q*(A-(dark+light)/2)))
                avg=(1-p)*wd+p*wl
                gains=D/N*(1-p)*p*wl/avg
                losses=D/N*p*(1-p)*wd/avg
                self.assertAlmostEqual(gains-losses,D/N*(p*wl/avg-p))
                self.assertAlmostEqual(gains-losses,D/N*p*(1-p)*(wl-wd)/avg)

    def test_histogram_transition(self):
        # Exhaust the vacancy and parent choices in a four-site world. Integrate
        # each Gaussian over the bins, including the atoms clipped to 0 and 1.
        a=np.array([0.,.49,.50,1.])
        edges=np.array([0.,.494,.497,1.])
        hist=lambda x: np.histogram(x,edges)[0]/len(x)
        light=SIG*TOPT**4/(S*(1-a.mean()))
        w=1-K*(Q*(a.mean()-a))**2
        pi=w/w.sum()
        cdf=np.array([[NormalDist(v,switch.MUT).cdf(z) for z in edges[1:-1]] for v in a])
        M=np.diff(np.column_stack([np.zeros(4),cdf,np.ones(4)]),axis=1)
        expected=.5*hist(a)+.5*pi@M
        actual=np.zeros(3)
        # One representative offspring per bin suffices. Values outside
        # [0,1] also test that update clips both tails before counting.
        representatives=np.array([-.01,.495,1.01])
        with patch.multiple(switch,N=4,D=2):
            for deaths in combinations(range(4),2):
                for i,j in product(range(4),repeat=2):
                    for u,v in product(range(3),repeat=2):
                        prob=pi[i]*pi[j]*M[i,u]*M[j,v]/6
                        if not prob:
                            continue
                        x=a.copy()
                        draws=Mock()
                        draws.choice.side_effect=[np.array(deaths),np.array([i,j])]
                        draws.normal.return_value=representatives[[u,v]]-a[[i,j]]
                        self.assertAlmostEqual(switch.update(x,light,draws,True),TOPT)
                        np.testing.assert_allclose(draws.choice.call_args.kwargs['p'],pi)
                        actual+=prob*hist(x)
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-15)
        self.assertAlmostEqual(actual.sum(),1.)
        self.assertEqual(hist(a)[1],0.)
        self.assertGreater(actual[1],0.)

    def test_simultaneous_replacement(self):
        # Algorithm 1. Two parents exchange sites in the same update.
        # A sequential overwrite would lose one of their original shades.
        a=np.array([.25,.75,.35,.65])
        level=SIG*TOPT**4/(S*(1-a.mean()))
        draws=Mock()
        draws.choice.side_effect=[np.array([0,1]),np.array([1,0])]
        draws.normal.return_value=np.zeros(2)
        with patch.multiple(switch,N=4,D=2):
            self.assertAlmostEqual(switch.update(a,level,draws,True),TOPT)
        np.testing.assert_array_equal(a,[.75,.25,.35,.65])
        sites,parents=draws.choice.call_args_list
        self.assertFalse(sites.kwargs.get("replace",True))
        self.assertTrue(parents.kwargs.get("replace",True))

    def test_record_only_completed_updates(self):
        # A forced replacement changes the mean albedo from 0.5 to 0.7.
        # The next attempt is too cold for any parent to reproduce.
        a = np.array([.25, .75, .35, .65])
        level = SIG*TOPT**4/(S*(1-a.mean()))
        draws = Mock()
        draws.choice.side_effect = [np.array([0, 2]), np.array([1, 3])]
        draws.normal.return_value = np.zeros(2)
        readings = []
        with patch.multiple(switch, N=4, D=2):
            first = switch.update(a, level, draws, True, observations=readings)
            self.assertAlmostEqual(first, TOPT)
            self.assertAlmostEqual(a.mean(), .7)
            after = a.copy()
            draws.reset_mock()
            self.assertIsNone(switch.update(a, level, draws, True, observations=readings))
        self.assertEqual(len(readings), 1)
        self.assertAlmostEqual(readings[0][0], .5)
        self.assertAlmostEqual(readings[0][1], TOPT)
        draws.choice.assert_not_called()
        draws.normal.assert_not_called()
        np.testing.assert_array_equal(a, after)

    def test_onset_date(self):
        x=[False,True,True,False,True,True,True]
        self.assertEqual(first_streak(x,1),2)
        self.assertEqual(first_streak(x,2),2)
        self.assertEqual(first_streak(x,3),5)
        self.assertIsNone(first_streak(x,4))

    def test_log_multiplier_and_midpoint(self):
        x=np.array([.1,.4,.7])
        environments=np.array([[.4,TOPT,.8],[.4,TOPT+20,.1]])
        logs,zeros=log_growth(environments,x)
        expected=np.array([[1-K*36,1.,1-K*36],[0.,0.,1-K*196]])
        np.testing.assert_array_equal(zeros,expected==0)
        np.testing.assert_allclose(np.exp(logs),1-D/N+D/N*expected/environments[:,2,None])
        # A clipped growth curve can reverse the midpoint inequality.
        contrast=logs[:,1]-.5*(logs[:,0]+logs[:,2])
        self.assertGreater(contrast[0],0)
        self.assertLess(contrast[1],0)

    def test_reference_and_limits(self):
        self.assertAlmostEqual(temperature(OPT,L0), TOPT)
        ref=temperature(OPT,np.array([LOW,HIGH]))
        np.testing.assert_array_equal(classes(ref),[0,2])
        self.assertTrue(abs(ref-TOPT).min()>BAND)
        for level in [LOW,HIGH]:
            a=np.linspace(0,1,10001)
            hit=classes(temperature(a,level))==1
            self.assertTrue(np.all((a[hit]>OPT)==(level==HIGH)))

    def test_response_with_asymmetric_distributions(self):
        rng=np.random.default_rng(42)
        for x,y in [(2,3),(3,2),(.5,.4),(4,.9)]:
            check_derivative(rng.beta(x,y,N))
        self.assertAlmostEqual(check_derivative(np.full(N,OPT)),0,places=11)

    def test_frequency_update_and_fitness_contrast(self):
        rng=np.random.default_rng(210)
        for _ in range(1000):
            dark,light=np.sort(rng.uniform(0,1,2))
            p=rng.random()
            a=(1-p)*dark+p*light
            temp=TOPT+rng.uniform(-7,7)
            w=1-K*(temp+Q*(a-np.array([dark,light]))-TOPT)**2
            d,l=np.maximum(0,w)
            denom=(1-p)*d+p*l
            self.assertGreater(denom,0)
            drift=D/N*(p*l/denom-p)
            self.assertAlmostEqual(drift,D/N*p*(1-p)*(l-d)/denom)
            if w.min()>0:
                diff=2*K*Q*(light-dark)*(temp-TOPT+Q*(a-(dark+light)/2))
                self.assertAlmostEqual(l-d,diff,places=12)

    def test_histogram_and_coding(self):
        self.assertEqual(distribution(np.repeat([0.,1.],N//2))[0],1.)
        self.assertEqual(snapshot(np.full(N,OPT),0)["returned"],1)
        self.assertEqual(snapshot(np.zeros(N),0)["returned"],0)
        check_code()
        for alphabet in (3,512):
            for x in ([0], [1]*256, [0,1,2]*180, [0,1,0,1,0,1,0,0]):
                self.assertEqual(lz78_decode(lz78_encode(x,alphabet)[0]),x)


class EvidenceTests(unittest.TestCase):
    def test_illustration_matches_main_history_at_main_settings(self):
        history = switch.illustrative_history(7, mean=L0, swing=.50)
        with np.load(DATA/"trajectories.npz") as archive:
            for name, counts in zip(("initial", "constant", "restore"), history):
                np.testing.assert_array_equal(counts, archive["gradual_7_"+name], strict=True)

    def test_lower_irradiance_illustration(self):
        gray = switch.gray_albedo(1.05)
        self.assertAlmostEqual(temperature(gray, 1.05), TOPT)
        self.assertAlmostEqual(gray, .551, places=3)
        start, hold, replay = switch.illustrative_history(7, mean=1.05, swing=.40)
        self.assertEqual((len(start),len(hold),len(replay)), (47,121,47))
        np.testing.assert_array_equal(start[-1], hold[0])
        np.testing.assert_array_equal(hold[-1], replay[0])
        counts = np.vstack((start, hold[1:], replay[1:]))
        self.assertEqual(counts.shape, (213,100))
        np.testing.assert_array_equal(counts.sum(axis=1), np.full(213,N))
        self.assertEqual(start[0,55], N)
        self.assertGreater(hold[-1,45:65].sum() / N, .70)
        # Check both tails, including every daisy in the uppermost bin.
        self.assertEqual(counts[:,-1].max(), 94)
        for row, high_count in ((start[-1],74),(replay[-1],52)):
            self.assertEqual(row[-1], high_count)
            self.assertTrue(10 <= row[:50].argmax() < 20)
            self.assertTrue(75 <= 50+row[50:].argmax() < 90)

    def test_seasonal_groups(self):
        # These groups refer to current shades, not the inherited labels of
        # the later binary experiment. Half seasons are delimited by phase.
        with np.load(DATA/"seasonal_groups.npz") as groups, np.load(DATA/"growth.npz") as env, \
                np.load(DATA/"trajectories.npz") as states:
            self.assertEqual(set(groups.files),set(env.files))
            self.assertEqual(len(groups.files),108)
            clipped=[]
            for key in groups:
                p,d,l=groups[key].T
                a=states[key+"_population"]
                np.testing.assert_allclose((1-p)*d+p*l,np.r_[env[key][840:1380,0],a.mean()],
                                           rtol=0.,atol=1.e-14)
                np.testing.assert_array_equal(groups[key][-1],
                                              [(a>=.5).mean(),a[a<.5].mean(),a[a>=.5].mean()])
                clipped.append((a==1).mean())
            p,d,l=np.stack([groups[key] for key in groups]).transpose(2,0,1)
        self.assertEqual(p.shape,(108,541))
        self.assertTrue(((p>0)&(p<1)).all())
        A=(1-p)*d+p*l
        direction=np.tile([1,-1],18)
        for series in (p,A):
            self.assertTrue((np.diff(series[:,::15])*direction>0).all())
        np.testing.assert_allclose([np.median(p[:,:540:30]),np.median(p[:,15::30])],
                                   [.44175,.6515625])
        np.testing.assert_allclose([np.median(d[:,-1]),np.median(l[:,-1])],[.1354,.9564],atol=.00005)
        np.testing.assert_allclose([np.median(A[:,:540].min(1)),np.median(A[:,:540].max(1))],
                                   [.3151,.7733],atol=.00005)
        self.assertEqual(round(100*np.median(clipped),1),3.6)
        self.assertEqual(round(np.median(temperature(A[:,-1],HIGH))),327)
        self.assertEqual(np.count_nonzero(temperature(A[:,-1],HIGH)+Q*(A[:,-1]-1)>TOPT+2*BAND),107)

    def test_two_shade_balance(self):
        # A pair constructed immediately after the final season.
        with np.load(DATA/"seasonal_groups.npz") as z:
            _,d,l=np.stack([z[k][-1] for k in z]).T
        self._check_two_shade_balance(d, l)

    def test_binary_entry_balance(self):
        # The binary intervention uses the shades present after the transition
        # at mean light. Reconstruct them from the last seasonal population.
        self.assertEqual(BLOCK, 10)
        pairs = []
        with np.load(DATA/"trajectories.npz") as states, np.load(DATA/"binary.npz") as archive:
            for row in load_csv(DATA/"binary.csv"):
                key = row["history"]+"_"+row["seed"]+"_"
                a = states[key+"population"]
                bright = temperature(a.mean(), HIGH)
                local = bright+Q*(a.mean()-a)
                reproductive = np.maximum(0, 1-K*(local-TOPT)**2).sum() >= 1e-9
                self.assertEqual(int(reproductive), int(row["immediate_bright"]))
                x = enter(a, int(row["seed"]))
                light = x >= .5
                d, l = x[~light].mean(), x[light].mean()
                np.testing.assert_array_equal(archive[key+"lineages"][0, 0],
                                              [light.mean(), d, l])
                self.assertEqual(x.mean(), archive[key+"A"][0, 0])
                pairs.append((d, l))
        self.assertEqual(len(pairs), 108)
        self._check_two_shade_balance(*np.array(pairs).T)

    def _check_two_shade_balance(self, d, l):
        # At fixed light both positive weights agree at an interior equilibrium.
        s=l-d
        self.assertLess((Q*s/2).max(),BAND)
        for level in (LOW,HIGH):
            gap=lambda p: temperature(d+s*p,level)-TOPT+Q*s*(p-.5)
            lo,hi=np.zeros_like(d),np.ones_like(d)
            self.assertTrue((gap(lo)>0).all() and (gap(hi)<0).all())
            for _ in range(55):
                middle=(lo+hi)/2
                above=gap(middle)>0
                lo,hi=np.where(above,middle,lo),np.where(above,hi,middle)
            A=d+s*lo
            T=temperature(A,level)
            np.testing.assert_allclose(T,TOPT-Q*s*(lo-.5),rtol=0,atol=1.e-12)
            self.assertTrue((T/(4*(1-A))>Q).all())
            wd,wl=1-K*(T+Q*(A-np.stack([d,l]))-TOPT)**2
            np.testing.assert_allclose(wd,wl,rtol=0,atol=1.e-13)
            self.assertTrue((wd>0).all())
            # Derivative of the deterministic, discrete expected map.
            slope=1+(D/N)*lo*(1-lo)*2*K*Q*s*s*(Q-T/(4*(1-A)))/wd
            self.assertTrue((abs(slope)<1).all())
            def expected(p):
                mean = d+s*p
                t = temperature(mean, level)
                dark, light = 1-K*(t+Q*(mean-np.stack([d,l]))-TOPT)**2
                return (1-D/N)*p+D/N*p*light/((1-p)*dark+p*light)
            step = 1e-6
            numeric = (expected(lo+step)-expected(lo-step))/(2*step)
            np.testing.assert_allclose(slope, numeric, atol=1e-8, rtol=0.)
            self.assertTrue((abs(T-TOPT)<BAND).all())

    def test_albedo_response_in_temperature_units(self):
        rows=load_csv(HERE/"results/gray/response.csv")
        for stage,sd,target in [('assembled',.412,.428),('constant',.070,.013)]:
            selected=[r for r in rows if r['stage']==stage]
            self.assertEqual(len(selected),108)
            self.assertEqual(round(np.median([float(r['sd']) for r in selected]),3),sd)
            slopes=[float(r['derivative'])*TOPT/(4*(1-float(r['mean']))) for r in selected]
            self.assertEqual(round(np.median(slopes),3),target)

    def test_seasonal_information_contrasts(self):
        # A statement about each trajectory needs a paired check. A claim
        # about mean code length applies to the survivor cohort as a whole.
        savings = collections.defaultdict(list)
        with np.load(DATA/"trajectories.npz") as archive:
            for row in load_csv(HERE/"results/gray/information.csv"):
                if row["episode"] != "seasonal" or row["grid"] not in ("1K", "classes"):
                    continue
                key = row["history"]+"_"+row["seed"]+"_"
                reference = temperature(OPT, archive[key+"L"])
                binned = row["grid"] == "1K"
                for which, temps in (("fixed", reference), ("living", archive[key+"T"])):
                    y = temps.astype(int) if binned else classes(temps)
                    freq = np.unique(y, return_counts=True)[1]/len(y)
                    h = -np.sum(freq*np.log2(freq))
                    bits, _ = lz78_encode(y, 512 if binned else 3)
                    self.assertAlmostEqual(h, float(row[which+"_H"]))
                    self.assertEqual(len(bits), int(row[which+"_bits"]))
                diff = float(row["fixed_H"])-float(row["living_H"])
                self.assertGreater(diff if binned else -diff, 0)
                savings[row["history"],row["grid"]].append(
                    int(row["fixed_bits"])-int(row["living_bits"]))
        for history, n, mean in (("gradual",83,603),("late",25,579)):
            self.assertEqual(len(savings[history,"1K"]), n)
            self.assertEqual(len(savings[history,"classes"]), n)
            self.assertEqual(round(np.mean(savings[history,"1K"])), mean)
            self.assertLess(np.mean(savings[history,"classes"]), 0)

    def test_timing_of_selection_and_split(self):
        # Cross-check the archived dates by direct products of expected
        # multipliers. Recompute the three-season events by convolution.
        score={r["key"]:np.array([float(r[f"season_{t}"]) for t in range(1,47)])
               for r in load_csv(DATA/"season_scores.csv")}
        def date(x):
            return 1+np.flatnonzero(np.convolve(x,np.ones(3),"valid")==3)[0]
        delays=[]
        onsets=collections.defaultdict(list)
        first_fail=collections.defaultdict(list)
        with np.load(DATA/"growth.npz") as archive:
            for name in archive.files:
                a,t,b=archive[name][:46*30].T
                x=np.array([OPT-.25,OPT,OPT+.25])
                w=np.maximum(0,1-K*(t[:,None]+Q*(a[:,None]-x)-TOPT)**2)
                g=1-D/N+D/N*w/b[:,None]
                d,m,l=g.reshape(46,30,3).prod(axis=1).T
                onset=date((d>m)&(l>m))
                history=name.split("_")[0]
                onsets[history].append(onset)
                first_fail[history].append(np.flatnonzero(w[:,1]==0)[0]//30+1)
                delays.append(date(score[name]>.35)-onset)
        distance=[]
        for history,median in (("gradual",13),("late",21)):
            self.assertEqual(np.median(onsets[history]),median)
            self.assertEqual(np.median(first_fail[history]),median)
            distance.extend(np.abs(np.subtract(onsets[history],first_fail[history])))
        self.assertEqual(distance.count(0),61)
        self.assertEqual(sum(v<=1 for v in distance),85)
        self.assertEqual(collections.Counter(delays),
                         {0:1,1:7,2:30,3:35,4:23,5:9,6:2,8:1})
        self.assertEqual(np.median(delays),3)

    def test_rare_lineage_is_a_frequency_derivative(self):
        # The linearization can fail even at 1/N when resident weight is low.
        with np.load(DATA/"growth.npz") as archive:
            env=archive["gradual_95"][440:441]
        a=OPT-.25
        albedo, temp, resident=env[0]
        w=max(0.,1-K*(temp-TOPT+Q*(albedo-a))**2)
        r=D/N
        def births(x):
            return x*w/((1-x)*resident+x*w)
        self.assertGreater(w/(N*resident),1.)
        self.assertTrue(0 < births(1/N) < 1)
        # Differentiate the one-update map for exact inheritance by a complex step.
        x=1e-20j
        derivative=((1-r)*x+r*births(x)).imag/x.imag
        self.assertAlmostEqual(np.log(derivative),log_growth(env,a)[0].item(),places=12)

    def test_rare_shades_in_actual_environments(self):
        with np.load(DATA/"growth.npz") as z:
            self.assertEqual(len(z.files),108)
            for key in z.files:
                env=z[key]
                self.assertEqual(env.shape,(1920,3))
                for phase,interval in WINDOWS.items():
                    tested=compare(env[interval],.25)
                    self.assertGreater(tested["unclipped_gap"],0)
                    if phase=="seasonal":
                        self.assertEqual(tested["both_better"],1)
                        for shade in ("dark","gray","light"):
                            self.assertLess(tested[shade],0)
                        self.assertLess(tested["gray_gap"],0)
                    else:
                        self.assertGreater(tested["gray_gap"],0)
                        if phase=="constant":
                            self.assertEqual(tested["gray_better"],1)

    def test_founders_and_seasons(self):
        rows=load_csv(HERE/"data/founders.csv")
        runs=[r for r in rows if r["founder"]=="identical" and int(r["complete"])]
        counts=collections.Counter(r["arm"] for r in runs)
        self.assertEqual(counts,{"gradual":83,"late":25,"weather":100})
        alive=[r for r in runs if r["arm"]!="weather"]
        self.assertEqual(sum(int(r["all_split"]) for r in alive),91)
        self.assertEqual(min(int(r["above"]) for r in alive),527)
        self.assertTrue(all(int(r["split"]) for r in alive))
        with np.load(DATA/"trajectories.npz") as arrays:
            extended=[arrays[k] for k in arrays.files if k.endswith("_extended")
                      and len(arrays[k])==3601]
            self.assertEqual(len(extended),98)
            e=np.stack(extended)
            self.assertGreaterEqual(e[:,:,1:3].min(),.199)
            self.assertEqual(int((e[:,:,0]>.35).sum()),351589)

    def test_return_and_reexposure(self):
        rows=load_csv(DATA/"outcomes.csv")
        c=collections.Counter(r["arm"] for r in rows if int(r["complete"]))
        self.assertEqual(c,{"constant":108,"seasonal":98,"restore":98,"weather":108,
                            "no_mutation":108,"two_shades":108})
        for row in rows:
            if not int(row["complete"]):
                continue
            self.assertTrue(all((float(row[k])>.35)==bool(int(row["split"]))
                                for k in ("score20","score40","score60")))
            if row["arm"] in ("constant","weather"):
                self.assertEqual(int(row["returned"]),1)
        z=[r for r in load_csv(DATA/"contrast.csv") if r["scale"] in ("0.875","1.0")]
        original=[float(r["distance"]) for r in z if r["scale"]=="1.0"]
        self.assertEqual(round(np.median(original),2),.82)
        for s,one,all_seasons in (("0.875",99,0),("1.0",108,89)):
            self.assertEqual(sum(int(r["one_season"]) for r in z if r["scale"]==s),one)
            self.assertEqual(sum(int(r["complete"]) for r in z if r["scale"]==s),all_seasons)

    def test_light_step_before_and_after_return_to_gray(self):
        survivors = {(r["seed"], r["history"]) for r in load_csv(DATA/"binary.csv")}
        ranges = {("split", -.12): (1, 2), ("split", .12): (1, 1),
                  ("two_fixed", -.12): (1, 2), ("two_fixed", .12): (1, 1),
                  ("gray", -.12): (53, 121), ("gray", .12): (45, 93),
                  ("gray_fixed", -.12): (58, 112), ("gray_fixed", .12): (44, 107)}
        times = collections.defaultdict(dict)
        for r in load_csv(DATA/"response_times.csv"):
            group = r["condition"], float(r["change"])
            key = r["seed"], r["history"]
            self.assertNotIn(key, times[group])
            t50, t63, t80 = (int(r[k]) for k in ("t50", "t63", "t80"))
            self.assertTrue(1 <= t50 <= t63 <= t80 <= 600)
            early = group[0] in ("split", "two_fixed")
            self.assertTrue(t80 <= 5 if early else t50 >= 31)
            self.assertEqual(r["at30"], str(early))
            times[group][key] = t63
        self.assertEqual(len(survivors), 108)
        self.assertEqual(times.keys(), ranges.keys())
        for group, values in times.items():
            self.assertEqual(values.keys(), survivors)
            self.assertEqual((min(values.values()), max(values.values())), ranges[group])

    def test_learning_along_one_history(self):
        dates = ("founding", "seasons", "constant", "return")
        rows = load_csv(DATA/"learning.csv")
        self.assertEqual(len(rows), 844)
        participants = {(r["history"],r["seed"]):int(r["complete"])
                        for r in load_csv(DATA/"outcomes.csv") if r["arm"]=="restore"}
        self.assertEqual((len(participants),sum(participants.values())),(108,98))
        lookup = {}
        for r in rows:
            path = (r["history"],r["seed"])
            self.assertEqual(int(r["survives"]), participants[path])
            self.assertEqual(int(r["missing"]), 0)
            if int(r["matched"]):
                self.assertLess(float(r["max_first_difference"]),1.e-10)
            self.assertAlmostEqual(float(r["changed"])**2,
                                   (float(r["dim"])**2+float(r["bright"])**2)/2)
            lookup[path, int(r["matched"]), r["stage"]] = r
        self.assertEqual(len(lookup), len(rows))
        for match in (0,1):
            for path,survived in participants.items():
                tested = dates if survived else dates[:3]
                group = [lookup[path,match,t] for t in tested]
                for field,sign in (("changed",1),("steady",-1)):
                    changes = np.diff([float(r[field]) for r in group])
                    self.assertTrue(np.all(changes*sign*np.array([-1,1,-1])[:len(changes)] > 0),
                                    (field, path, match, changes))
        for schedule,n,expected in (("gradual",78,[8.99,1.95,7.73,1.96]),
                                    ("late",20,[9.22,1.90,7.88,1.92])):
            tracks = [[float(lookup[path,0,t]["changed"]) for t in dates]
                      for path,ok in participants.items() if ok and path[0]==schedule]
            self.assertEqual(len(tracks), n)
            np.testing.assert_allclose(np.median(tracks,axis=0), expected, atol=.005,rtol=0)

    def test_exposure_order_and_duration(self):
        """The exposure-order experiment compares siblings. A stopped test has no temperature score."""
        source = HERE/"data/ordering"
        seeds = range(1931101,1931201)
        histories = load_csv(source/"histories.csv")
        tests = load_csv(source/"tests.csv")
        past = {(int(r["seed"]),r["arm"]):r for r in histories}
        trials = {(int(r["seed"]),r["arm"],r["test"],float(r["amplitude"])):r for r in tests}
        self.assertEqual(len(histories),len(past))
        self.assertEqual(len(tests),len(trials))
        self.assertEqual((len(past),len(trials)),(600,3600))
        for row in past.values():
            self.assertEqual((row["steps"],row["prep_steps"]),("1380","10"))
        for row in trials.values():
            complete = row["pos_steps"] == row["neg_steps"] == "240"
            self.assertEqual(complete,bool(row["rmse_K"]))
            if float(row["amplitude"])==.12:
                self.assertTrue(complete)
                self.assertEqual(round(float(row["fixed_K"]),2),6.29)

        # The last 18 cycles of exposure and the tests have different amplitudes.
        light = L0*(1+.24*np.sin(2*np.pi*np.arange(30)/30))
        gray = np.sqrt(np.mean((temperature(OPT,light)-TOPT)**2))
        gray_sd = np.std(temperature(OPT,light))
        self.assertEqual(round(gray_sd,2),12.67)
        self.assertEqual(round(gray,2),12.70)
        for arm, spread, correction, total in (("S",.145,1.04,100),("A",.384,6.19,61)):
            trained = [past[i,arm] for i in seeds]
            self.assertEqual(round(np.median([float(r["spread"]) for r in trained]),3),spread)
            self.assertEqual(round(np.median([float(r["cooling_K"]) for r in trained]),2),correction)
            self.assertEqual(sum(bool(trials[i,arm,"A",.24]["rmse_K"]) for i in seeds),total)
        for test, expected in (
                (None,[295.60,11.38,11.38,295.90,15.44,15.45]),
                ("S", [296.13,6.33,6.36,295.06,3.24,3.27]),
                ("A", [296.13,6.49,6.52,295.61,9.03,9.03]),
                ("A8",[296.20,6.43,6.47,295.10,5.29,5.30])):
            records = [past[i,arm] if test is None else trials[i,arm,test,.12]
                       for arm in ("S","A") for i in seeds]
            values = np.array([[float(r[k]) for k in ("mean_K","sd_K","rmse_K")]
                               for r in records]).reshape(2,100,3)
            mean, sd, error = values.transpose(2,0,1)
            np.testing.assert_allclose(error**2,sd**2+(mean-TOPT)**2,rtol=0,atol=2e-11)
            np.testing.assert_array_equal(np.median(values,axis=1).ravel().round(2),expected)
            if test is None:
                self.assertTrue(np.all(sd[1]>gray_sd))
                self.assertTrue(np.all(error[1]>gray))
            elif test == "A":
                self.assertTrue(np.all(error[1]>error[0]))
            else:
                self.assertTrue(np.all(error[1]<error[0]))

    def test_transition_to_rapid_cycles(self):
        # Exposure ends before these switches. Error is measured on separate
        # copies, after returning to the simultaneous replacement rule.
        folder = HERE.parents[1]/"experiments/fast_cycles/data"
        paths = {(r["condition"], r["seed"]):r for r in load_csv(folder/"residual.csv")
                 if r["kind"]=="direct" and float(r["phase"])==0.}
        tests = {(r["condition"], r["seed"]):r for r in load_csv(folder/"intact.csv")
                 if r["time"]=="3600"}
        seeds = {r["seed"] for r in load_csv(DATA/"status.csv")
                 if r["history"]=="gradual" and r["established"]=="1"}
        self.assertEqual(len(seeds),83)
        for tag, freq, amplitude, expected_error, damping in (
                ("flat",None,0.,8.6,None), ("weakY","annual",.15,8.6,0.),
                ("weakD","decadal",.15,8.6,0.), ("year","annual",.36,2.,.3),
                ("decade","decadal",.36,1.7,20.8)):
            strong = amplitude==.36
            errors, reductions = [], []
            for seed in seeds:
                run, test = paths[tag,seed], tests[tag,seed]
                self.assertEqual(int(run["split"]),strong)
                self.assertEqual(int(run["all_checks"]),strong)
                self.assertEqual(int(run["returned"]),not strong)
                self.assertEqual(int(run["late"]),0)
                self.assertEqual(int(test["complete"]),2)
                self.assertEqual(float(test["error2"])<=float(test["error0"])/2,strong)
                errors.append(float(test["error2"]))
                if freq:
                    self.assertEqual(float(run[freq]),amplitude)
                    reductions.append(100*(1-float(run[freq+"_K"])/float(run[freq+"_fixed"])))
            self.assertEqual(round(np.median(errors),1),expected_error)
            if freq:
                self.assertEqual(round(np.median(reductions),1),damping)

    def test_measurements_of_the_matched_pairs(self):
        rows = load_csv(HERE.parents[1]/"experiments/paired/data/seeds.csv")
        for matched, test, medians, better in (("1","changed",[1.8,7.8],83),
                                              ("1","steady",[1.7,.2],0),
                                              ("0","changed",[2.,7.8],83),
                                              ("0","steady",[1.8,.6],5)):
            scores = {r["seed"]:[float(r["gradual_rms"]),float(r["weather_rms"])]
                      for r in rows if r["matched"]==matched and r["probe"]==test}
            self.assertEqual(len(scores),83)
            y = np.array(list(scores.values()))
            np.testing.assert_array_equal(np.median(y,axis=0).round(1),medians)
            self.assertEqual((y[:,0]<y[:,1]).sum(),better)
            self.assertEqual((y[:,0]>y[:,1]).sum(),83-better)

    def test_label_return_at_both_sampling_times(self):
        # An interval ends at reading ten. The next first reading follows update ten.
        with np.load(DATA/"binary.npz") as z:
            keys = [k[:-5] for k in z if k.endswith("_bits")]
            bits = np.stack([z[k+"_bits"] for k in keys]).astype(bool)
            a = np.stack([z[k+"_A"] for k in keys])
            example = z["gradual_7_A"][11:14, -1]
            np.testing.assert_array_equal(np.rint(100*example), [68, 57, 69])
            np.testing.assert_array_equal(example > OPT, [1, 0, 1])
        self.assertEqual(a.shape, (108, 256, 10))
        for b, albedos, expected in ((bits, a[:, :, -1], (3360, 3292)),
                                     (bits[:, :-1], a[:, 1:, 0], (3349, 3276))):
            np.testing.assert_array_equal(albedos > OPT, b)
            alternating = (b[:, 2:] == b[:, :-2]) & (b[:, 1:-1] != b[:, :-2])
            first = b[:, :-2][alternating]
            self.assertEqual((int((~first).sum()), int(first.sum())), expected)
            delta = (albedos[:, 2:]-albedos[:, :-2])[alternating]
            self.assertTrue(np.all(np.abs(delta) > 0))
            if b.shape[1] == 256:
                self.assertEqual(f"{np.median(np.abs(delta)):.4f}", "0.0040")
                self.assertEqual(int(alternating[:, -1].sum()), 27)

    def test_radiation_and_response_record(self):
        # The two outgoing fluxes determine the class and albedo without a light meter.
        with np.load(DATA/"binary.npz") as z:
            keys = [k[:-5] for k in z if k.endswith("_bits")]
            bright = np.stack([z[k+"_bits"] for k in keys]).astype(bool)
            a = np.stack([z[k+"_A"] for k in keys])
            t = np.stack([z[k+"_T"] for k in keys])
        self.assertEqual(a.shape, (108, 256, 10))
        incoming = S*np.where(bright, HIGH, LOW)
        reflected = a*incoming[..., None]
        infrared = SIG*t**4
        total = reflected + infrared
        np.testing.assert_allclose(total, np.broadcast_to(incoming[..., None], t.shape),
                                   rtol=0, atol=1e-10)
        recovered = reflected/total
        np.testing.assert_allclose(recovered, a, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(classes((infrared/SIG)**0.25), classes(t))
        np.testing.assert_array_equal(recovered[..., -1] > OPT, bright)

        # S5.2 compares differences of means at reading ten, before replacement ten.
        def difference(flux):
            return flux[bright].mean() - flux[~bright].mean()

        change = difference(incoming)
        self.assertAlmostEqual(change, 330.12)
        for out, heat, expected in ((reflected[..., -1], infrared[..., -1], (98, 2)),
                                    (OPT*incoming, (1-OPT)*incoming, (63, 37))):
            shares = [difference(f)/change for f in (out, heat)]
            self.assertAlmostEqual(sum(shares), 1)
            self.assertEqual(tuple(round(100*s) for s in shares), expected)

    def test_two_directions_and_endpoint_margin(self):
        # The dim and bright admissible intervals lie on opposite sides of gray.
        dim_max = 1 - SIG*(TOPT-BAND)**4/(S*LOW)
        bright_min = 1 - SIG*(TOPT+BAND)**4/(S*HIGH)
        self.assertLess(dim_max, OPT)
        self.assertLess(OPT, bright_min)
        margin = bright_min - dim_max
        self.assertAlmostEqual(margin, 0.01914132477346, places=12)
        with np.load(DATA/"binary.npz") as arrays:
            for row in load_csv(DATA/"binary.csv"):
                key = row["history"]+"_"+row["seed"]+"_"
                b = arrays[key+"bits"].astype(int)
                a = arrays[key+"A"][:, -1]
                self.assertEqual(set(np.diff(b)), {-1, 0, 1})
                self.assertTrue(np.all(a[b == 0] <= dim_max))
                self.assertTrue(np.all(a[b == 1] >= bright_min))
                changed = np.diff(b) != 0
                self.assertTrue(np.all((np.diff(b)*np.diff(a))[changed] >= margin))
                self.assertEqual(int(row["two_means_end"]), len(b))

    def test_additional_histories(self):
        # The transient rule is empirical. Endpoint signs are forced only in band.
        totals = collections.Counter()
        with np.load(DATA.parent/"binary.npz") as arrays:
            for row in load_csv(DATA.parent/"binary.csv"):
                if row["cohort"] != "validation" or not int(row["complete"]):
                    continue
                key = row["history"]+"_"+row["seed"]+"_"
                b = arrays[key+"bits"]
                c = classes(arrays[key+"T"])
                np.testing.assert_array_equal(decode(c[:, 0], b[0]), b)
                failed = c[:, -1] != 1
                errors = (arrays[key+"A"][:, -1] > OPT) != b
                self.assertFalse(np.any(errors & ~failed))
                totals["survivors"] += 1
                if row["history"] == "standard":
                    totals["long"] += 1
                    totals["endpoints"] += len(b)
                    totals["populations"] += int(failed.any())
                    totals["misses"] += int(failed.sum())
                    totals["errors"] += int(errors.sum())
                else:
                    self.assertFalse(failed.any())
        self.assertEqual(totals, dict(survivors=87, long=39, endpoints=9984,
                                      populations=5, misses=289, errors=82))

    def test_binary_decoders_and_signs(self):
        records=load_csv(DATA/"binary.csv")
        initial=total=ends=changes=0
        with np.load(DATA/"binary.npz") as arrays:
            for row in records:
                key=row["history"]+"_"+row["seed"]+"_"
                b=arrays[key+"bits"]
                y=arrays[key+"T"]
                q=arrays[key+"A"][:,-1]>OPT
                thermal=classes(y)
                np.testing.assert_array_equal(q,b)
                np.testing.assert_array_equal(decode(thermal[:,0],b[0]),b)
                np.testing.assert_array_equal(decode_kelvin(y[:,0].astype(int)),b)
                p=arrays[key+"lineages"][:,:,0]
                switched=b[1:]!=b[:-1]
                sign=2*b.astype(int)[1:]-1
                self.assertTrue(np.all(((p[1:,1]-p[1:,0])*sign)[switched]>0))
                changes+=int(switched.sum())
                initial+=int((thermal[:,0]==1).sum())
                total+=int((thermal==1).sum())
                ends+=int((thermal[:,-1]==1).sum())
        self.assertEqual((initial,total,ends,changes),(14048,237701,27648,13534))


class SeasonalMapTests(unittest.TestCase):
    def test_histograms(self):
        from phase import BINS, load_map
        z = load_map()
        self.assertEqual(len(BINS), 61)
        self.assertEqual(z["scores"].shape, (8,))
        self.assertAlmostEqual(float(z["scores"].min()), .87055, places=5)
        self.assertGreater(float(z["scores"].min()), .35)
        self.assertEqual(int(z["outside"]), 155943)
        self.assertAlmostEqual(z["outside"]/z["pooled"].sum(), .487321875)
        self.assertEqual(int(z["slow"].argmax()), 35)
        self.assertEqual([int(z["fast"][:30].argmax()), 30+int(z["fast"][30:].argmax())], [8, 51])
        self.assertEqual(z["pers"].tolist(), [4000, 1500, 600, 250, 150, 100, 60, 40])
        for group, ends in (("gray", [0., .920]), ("two", [.121, .916])):
            np.testing.assert_allclose(z[group].mean(1)[[0,-1]], ends, rtol=0, atol=.0005)

    def test_outcome_interpolation(self):
        from figures import map_frequencies
        from phase import SEEDS, load_map
        z = load_map()
        x, y = np.log(z["periods"]), z["amps"]
        for s, f in zip(z["split"], z["failed"]):
            p = np.stack((SEEDS-s-f, s, f), axis=-1)/SEEDS
            np.testing.assert_array_equal(map_frequencies(x, y, p, x, y), p)
            mid = map_frequencies(x, y, p, (x[:-1]+x[1:])/2, (y[:-1]+y[1:])/2)
            expected = (p[:-1, :-1]+p[1:, :-1]+p[:-1, 1:]+p[1:, 1:])/4
            np.testing.assert_allclose(mid, expected, rtol=0, atol=1e-14)
            with self.assertRaises(ValueError):
                map_frequencies(x, y, p, x, y+1)

    def test_outcome_counts(self):
        from phase import CHECKS, SEEDS, cell_index, load_map
        z = load_map()
        self.assertEqual(z["split"].size * SEEDS, 39600)
        # 0.304 / L0 is about 24% of mean irradiance. Eight steps = 0.8 lifetime.
        i,j,k = (np.flatnonzero(z[key]==val).item() for key,val in
                 (("mut",.008),("amps",.304),("periods",8)))
        self.assertEqual(z["split"][i,j,k],SEEDS)
        actual = [(z["split"][cell_index(z, k)], z["failed"][cell_index(z, k)]) for k in CHECKS]
        self.assertEqual(actual, [(0,0), (40,0), (0,40), (40,0), (31,0), (6,0)])

    def test_boundary_peaks(self):
        # The earlier panel E excluded edge bins. The corrected score counts both.
        a = np.repeat([0., 1.], 3000)
        self.assertEqual(distribution(a)[0], 1.)
        self.assertEqual(distribution(a[:3000])[0], 0.)


if __name__=="__main__":
    unittest.main()
