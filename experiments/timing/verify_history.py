"""Independent replay of all four dates and tests, without the WP0288 simulation code."""
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from pathlib import Path
import math
import statistics
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "src/daisyworld/data/gray"
A0 = 1 - 5.67e-8 * 295.5**4/(917 * 1.26)
rng = np.random.default_rng


def replace(a, level, r, mutate=True):
    mean = np.mean(a)
    globe = (917.*level*(1.-mean)/5.67e-8)**.25
    d = globe + 20.*(mean-a) - 295.5
    w = np.clip(1.-.003265*np.square(d), 0., None)
    if w.sum() < 1.e-9:
        return None
    gone = r.choice(8000, 800, replace=False)
    parents = r.choice(8000, 800, p=w/w.sum())
    z = r.normal(0., .008, 800)
    a[gone] = (a[parents]+z).clip(0,1) if mutate else a[parents]
    return globe


def noise(z):
    u = np.zeros_like(z)
    for t in range(1,len(z)):
        u[t] = u[t-1] - (1./15.)*u[t-1] + .03*np.sqrt(2./15.)*z[t]
    return u


def adjusted(a):
    mean = a.mean()
    return a*(A0/mean) if mean>A0 else 1-(1-a)*((1-A0)/(1-mean))


def test_at(seed, state, records):
    x = state.copy()
    prep = rng([288,seed,4911])
    for _ in range(10):
        assert replace(x, 1.26, prep, False) is not None
    sizes = rng([288,seed,4912]).uniform(.08,.16,16)
    for match, start in enumerate((x,adjusted(x))):
        observed = records[match]
        assert int(observed["missing"]) == 0
        assert float(observed["start_mean"]) == start.mean()
        assert float(observed["start_sd"]) == start.std()
        errors = {}
        for direction, multiplier in (("steady",0),("bright",1),("dim",-1)):
            losses = []
            for j, size in enumerate(sizes):
                y = start.copy()
                r = rng([288,seed,4913,j])
                light = 1.26*(1+multiplier*size)
                readings = [replace(y,light,r,False) for _ in range(10)]
                assert None not in readings
                if match:
                    assert abs(readings[0]-295.5*(light/1.26)**.25) < 1.e-10
                losses.append((readings[9]-295.5)**2)
            errors[direction] = losses
        errors["changed"] = errors["bright"]+errors["dim"]
        for condition, losses in errors.items():
            value = math.sqrt(statistics.fmean(losses))
            assert abs(float(observed[condition])-value) < 1.e-10


def verify(args):
    record, results, table = args
    seed = int(record["seed"])
    r = rng(seed)
    r.normal(size=8000)
    z = r.normal(size=1380)
    delay = 420 if record["history"]=="late" else 0
    ticks = np.arange(1380)
    wave = .63*np.clip((ticks-delay)/(840-delay),0,1)*np.sin(2*np.pi*ticks/30)
    forcing = (1.26+wave)*(1.+noise(z))
    a = np.repeat(A0,8000)
    total = 0
    for date, levels, stream, expected in (
        ("founding", [], None, 0), ("seasons", forcing, r, int(record["steps"])),
        ("constant", [1.26]*3600, rng([288,seed,202]), 3600),
        ("return", forcing, rng([288,seed,203]), int(results["steps"]) if results else 0)):
        steps = 0
        for L in levels:
            if replace(a,L,stream) is None:
                break
            steps += 1
        assert steps == expected
        if steps < len(levels):
            assert not table
            break
        if date=="seasons":
            assert hashlib.sha256(a.astype("<f8").tobytes()).hexdigest()==record["sha256"]
        if int(record["established"]):
            pair = [table.pop((date,i)) for i in range(2)]
            test_at(seed,a,pair)
            total += 2
    assert not table
    return total


def jobs():
    with (DATA/"learning.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (DATA/"outcomes.csv").open() as f:
        restore = {(s["seed"],s["history"]):s for s in csv.DictReader(f) if s["arm"]=="restore"}
    with (DATA/"status.csv").open() as f:
        for record in csv.DictReader(f):
            key = record["seed"],record["history"]
            table = {(s["stage"], int(s["matched"])):s for s in rows if (s["seed"],s["history"])==key}
            yield record, restore.get(key), table


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run the verification without -O.")
    with ProcessPoolExecutor(4) as pool:
        counts = list(pool.map(verify,jobs()))
    assert len(counts)==200 and counts.count(8)==98 and counts.count(6)==10 and counts.count(0)==92
    print(len(counts),"starts,",sum(counts),"rows,",48*sum(counts),"trials verified.")
