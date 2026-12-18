"""Replay each test from the stored founders, without importing manuscript code."""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import math
import statistics
import numpy as np
from verify_history import DATA, replace, rng, adjusted, A0

HERE = Path(__file__).resolve().parent
P = (8,10,12,15,20,24,30,40,60,80,120,240)


def check(job):
    seed, row, states = job
    last = []
    for name in ("cycled","weather"):
        initial = states[name]
        r = rng([288, seed, 202])
        for _ in range(3):
            assert replace(initial, 1.26, r) is not None
        a0 = adjusted(initial)
        assert abs(a0.mean() - A0)<1.e-12
        for period in P:
            errors, fixed, half = [], [], []
            for direction in (1, -1):
                a = a0.copy()
                stream = rng([288, seed, 5011])
                for i in range(240):
                    light = 1.26*(1 + direction*.12*math.sin(2*math.pi*i/period))
                    t = replace(a, light, stream, False)
                    assert t is not None
                    errors.append((t-295.5)**2)
                    if i>=120:
                        half.append((t-295.5)**2)
                    fixed.append(((917.*light*(1-A0)/5.67e-8)**.25 - 295.5)**2)
            for record, values in ((name, errors), ("fixed", fixed)):
                assert len(values)==int(row[period][record+"_count"])==480
                assert math.isclose(math.sqrt(statistics.fmean(values)),
                                    float(row[period][record]), rel_tol=0, abs_tol=1e-10)
            last.append(math.sqrt(statistics.fmean(half)))
    return np.reshape(last,(2,len(P)))


def main():
    with (HERE/"data/rhythms.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (DATA.parent/"founders.csv").open() as f:
        survivors = {int(r["seed"]) for r in csv.DictReader(f)
                     if (r["founder"],r["arm"],r["complete"])==("identical","gradual","1")}
    assert len(survivors)==83 and len(rows)==len(P)*len(survivors)
    with np.load(DATA.parent/"founders.npz") as archive:
        jobs=[]
        for seed in sorted(survivors):
            records = {int(r["period"]):r for r in rows if int(r["seed"])==seed}
            assert sorted(records)==list(P)
            states={name:archive[f"identical_{arm}_{seed}_population"].copy()
                    for name,arm in (("cycled","gradual"),("weather","weather"))}
            jobs.append((seed,records,states))
    with ProcessPoolExecutor(5) as pool:
        result=np.array(list(pool.map(check,jobs)))
    print("Verified",len(rows),"pairs at specified periods and",len(rows)*2*480,"temperature readings in the RMS calculations.")
    print("If the initial 120 readings of each test are omitted, counts favoring exposure:")
    print(dict(zip(P, np.sum(result[:,0] < result[:,1],axis=0).tolist())))


if __name__=="__main__":
    assert __debug__
    main()
