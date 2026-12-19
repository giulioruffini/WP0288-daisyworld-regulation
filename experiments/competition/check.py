"""Verify the slow controls, reordered cycles and the selection potential."""
from pathlib import Path
import numpy as np
import pandas as pd

from exposure import BLOCK, FREQUENCIES, NSEED, sequence
from slow import ARMS, levels, s, temperature

DATA = Path(__file__).resolve().parent/"data"


def check_cycles():
    frame = pd.read_csv(DATA/"slow.csv")
    assert len(frame) == len(ARMS)*NSEED == 112 and frame.complete.min() == 1
    assert (frame.updates == 12000).all()
    assert frame[frame.arm.isin(["coupled", "reference", "constant", "isolated", "private"])].split.sum() == 0
    metrics = frame.groupby("arm").median(numeric_only=True).loc[list(ARMS)]
    assert metrics.rms.round(1).tolist() == [2.8, 32.5, 8.5, 13., 6.8, 2.7, 13.6]
    assert metrics.end_A.round(2).tolist() == [.61, .30, .62, .61, .61, .61, .52]
    assert metrics.end_sd.round(3).tolist() == [.069, .060, .070, .223, .239, .023, .068]
    assert metrics.at["reference", "error_end"].round() == 50.
    fixed = np.mean((temperature(s.OPT, levels()[-4001:-1])-s.TOPT)**2)**.5
    assert round(fixed, 1) == 6.3
    with np.load(DATA/"slow.npz") as z:
        assert len(z.files) == 2*len(frame)
        for row in frame.itertuples():
            key = f"{row.arm}_{row.seed}"
            states, counts = z[key+"_trace"], z[key+"_hist"]
            assert states.shape == (1201, 2) and counts.shape == (241, 50)
            assert np.all(counts.sum(1)==s.N)
            np.testing.assert_allclose(states[-1], [row.end_A, row.end_sd**2], atol=1e-14)
            # A bin center differs from a shade in its bin by at most half the width.
            assert abs((counts @ ((np.arange(50)+.5)/50)/s.N)-states[::5,0]).max() <= .01000001
    print(metrics[["rms","end_A","end_sd"]])

    runs = pd.read_csv(DATA/"exposure.csv")
    counts = pd.read_csv(DATA/"counts.csv").query("bins==40")
    common = np.sort(sequence(1).reshape(-1,BLOCK),axis=1)
    for f, m, rms, survive in zip(FREQUENCIES,(1,3,2),(13.1,11.1,11.8),(1,16,16),strict=True):
        np.testing.assert_array_equal(np.sort(sequence(f).reshape(-1,BLOCK),axis=1), common)
        fixed = np.mean((temperature(s.OPT,sequence(f)[-2*BLOCK:])-s.TOPT)**2)**.5
        assert round(fixed,1)==21.7
        part = runs[runs.cycles == f]
        states = counts[counts.cycles == f]
        assert len(part)==NSEED and len(states)==2*NSEED
        assert part.steps.min()==30*BLOCK and part.rms.max()<fixed
        assert part.rms.median().round(1) == rms
        assert (part.exact_steps==BLOCK).sum()==survive and (part.mutation_steps==BLOCK).all()
        assert (states.usual==m).all()
        assert (states[["one","two","three"][m-1]]>BLOCK).all()
        print(f, "cycles in", BLOCK, "readings, usual groups", m, "complete without mutation", survive)


def check_rates():
    rates = pd.read_csv(DATA / "rates.csv").set_index(["seed", "period", "arm"])
    assert rates.index.is_unique and len(rates) == 4*NSEED
    assert (rates.updates == 8000).all() and (rates.scored == 4000).all()
    assert (rates.fixed.round(1) == 27.7).all()
    errors = rates.rms.unstack(["period","arm"])
    assert len(errors) == NSEED and not errors.isna().any().any()
    for period, shared, isolated in [(1000, 11.5, 9.1), (40, 12.3, 26.8)]:
        pair = errors[period]
        assert list(pair[["coupled", "isolated"]].median().round(1)) == [shared, isolated]
        assert ((pair.coupled < pair.isolated) == (period == 40)).all()
    print("All 16 pairs reversed rank when the period changed from 100 to 4 lifetimes.")


def check_response():
    """Compute eastern sensitivity from the starting shades in the western trials."""
    table = pd.read_csv(DATA/"slopes.csv").set_index(["seed","stage"])
    eyes = pd.read_csv(DATA/"trials.csv.gz").query("sign < 0").set_index(["seed","stage"])
    assert table.index.is_unique and len(table)==1000 and eyes.index.is_unique
    first = eyes.loc[table.index]
    np.testing.assert_allclose(first.E_sd, table.E_sd, atol=1e-10, rtol=0.)
    V = first.E_sd**2
    c = s.TOPT/(4*(1-s.OPT))
    d = -5/8*c*2*s.D/s.N*s.K*s.Q*V/(1-s.K*s.Q**2*V)
    np.testing.assert_allclose(d, table["copy"], atol=1e-10, rtol=0.)
    for field in ("copy","mutate"):
        np.testing.assert_allclose(table[field], table[field+"_direct"], atol=2e-8, rtol=0.)
        rows = -table[field].unstack()
        assert (rows.cycle46>rows.steady).all() and (rows.cycle00==0).all()
        print(field, "western effect on eastern albedo, medians",rows.median().to_dict())


def check_potential():
    """Differentiate the integral at fixed composition. Test continuous selection through cutoffs."""
    rng = np.random.default_rng(20261219)
    L = rng.uniform(.7,1.8,1000)
    A = rng.uniform(.05,.95,1000)
    nodes, weights = np.polynomial.legendre.leggauss(40)

    def integral(level):
        target = 1 - s.SIG*s.TOPT**4/(s.S*level)
        z = ((A-target)[:,None]*nodes+A[:,None]+target[:,None])/2.
        return -s.K*s.Q*(A-target)*((temperature(z, level[:,None])-s.TOPT) @ weights)

    h = 2.e-5
    numeric = (integral(L+h)-integral(L-h))/(2*h)
    slope = 2*s.K*s.Q*s.SIG/(5*s.S*L**2)*(temperature(A,L)**5-s.TOPT**5)
    np.testing.assert_allclose(numeric,slope,rtol=1.e-8,atol=1.e-8)
    a = rng.uniform(size=(1000,9))
    freq = rng.dirichlet(np.ones(9),1000)
    avg = lambda v: np.sum(freq*v,axis=1,keepdims=True)
    A = avg(a)
    err = rng.uniform(-20,20,size=A.shape)
    g = 1-s.K*(err+s.Q*(A-a))**2
    w = np.maximum(0.,g)
    live = avg(w)>1.e-9
    rel = w/np.where(live,avg(w),1.)-1.
    dA = avg(a*rel)
    dV = avg((a-A)**2*rel)
    dPhi = -2*s.K*s.Q*err*dA + s.K*s.Q**2*dV
    cost = avg((w-avg(w))**2)/np.where(live,avg(w),1.)+avg(np.maximum(0.,-g))
    assert np.any(live & (w.min(axis=1,keepdims=True)==0))
    np.testing.assert_allclose(dPhi[live],-cost[live],atol=1.e-12,rtol=0.)
    print("Checked the light derivative and the selection term on",live.sum(),"viable populations.")


if __name__ == "__main__":
    check_cycles()
    check_rates()
    check_response()
    check_potential()
