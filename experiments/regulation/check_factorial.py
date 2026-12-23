"""Verify the communication tests by following ancestry at every site.

This implementation never imports factorial.py, feedback_history.py or
the simulator. It draws categorical parents with NumPy, keeps only ancestral
indices after the switch, and checks the physical temperature using ratios.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from check_feedback_history import A0, history, physical, digest
import cohorts as archive
from exposure_inputs import sine


def trace(z, seed, phase, mode, length, factor=None, counts=None):
    rng = np.random.default_rng([288, seed, phase, 60221 if factor is None else 60222])
    alive = np.arange(8000)
    temperatures = []
    skipped = []
    ends = []
    for k in range(length):
        if factor is None:
            sunlight = 1.26 + .36 * sine()[(phase+k) % 30]
        else:
            sunlight = 1.26 * factor
        a = z[alive]
        temperatures.append(physical(a, sunlight))
        v = rng.choice(8000, size=800, replace=False)
        B = A0 if mode == "separate" else a.mean()
        A = a.mean() if mode == "closed" else A0
        T = (917.*sunlight*(1.-B)/5.67e-8)**.25
        diff = T + 20.*(A-a) - 295.5
        w = (1.-.003265*diff**2).clip(min=0.)
        if counts is not None:
            assert np.count_nonzero(w) == counts[k]
            assert (counts[k] == 0) == (w.sum() < 1.e-9)
        skipped.append(w.sum() < 1.e-9)
        if skipped[-1]:
            rng.random(800)
        else:
            p = rng.choice(8000, size=800, replace=True, p=w/w.sum())
            alive[v] = alive[p]
        if (k+1) % 30 == 0:
            ends.append(digest(z[alive]))
    if factor is not None:
        temperatures.append(physical(z[alive], sunlight))
        ends.append(digest(z[alive]))
    return np.array(temperatures), np.array(skipped), ends


def verify(job):
    row, cycles, steps, register = job
    source, seed = row["signal"], row["seed"]
    last = []
    samples = np.zeros((46,100),dtype=np.int64)
    def observe(j, a):
        # Rebin the same 30 pre-replacement readings with NumPy's histogram.
        samples[j//30] += np.histogram(a, bins=100, range=(0.,1.))[0]
    end, _ = history(seed, source, row["sha256"], final_cycle=last,
                     observe=observe if source != "thermal" else None)
    assert len(last) == 30 and np.array_equal(last[-1], end)
    assert len(cycles) == (90 if source == "separate" else 60)
    assert len(steps) == (0 if source == "thermal" else 30)
    err = []
    for r in cycles + steps:
        q = r["phase"]
        z = last[q-1]
        assert digest(z) == r["start"]
        assert abs(z.mean()-r["mean"]) < 1e-11 and abs(z.std()-r["sd"]) < 1e-11
        if "test" in r:
            counts = register[(q, r["test"])]
            temps, skipped, hashes = trace(z, seed, q, r["test"], 60, counts=counts)
            for i, block in enumerate((slice(0,30), slice(30,60)), 1):
                rms = np.linalg.norm(temps[block]-295.5)/np.sqrt(30.)
                err.append(abs(rms-r[f"rms{i}"]))
                mask = r[f"miss{i}"]
                assert all(bool(mask & 2**k) == v for k,v in enumerate(skipped[block]))
                assert hashes[i-1] == r[f"end{i}"]
        else:
            for name, mult in (("dim", .88), ("bright", 1.12)):
                temps, skipped, hashes = trace(z, seed, q, "closed", 9, mult)
                for k in (0, 1, 2, 9):
                    err.append(abs(temps[k]-r[name+str(k)]))
                assert skipped.sum() == 9-r[name+"_completed"]
                assert hashes[0] == r[name+"_end"]
    assert max(err) < 6e-10
    return len(err), max(err), source, samples


def groups(path):
    frame = pd.read_csv(path)
    assert not frame.duplicated(["seed","phase","evolution"] + (["test"] if "test" in frame else [])).any()
    assert set(frame.phase) == set(range(1,31))
    return {k:d.to_dict("records") for k,d in frame.groupby(["seed","evolution"])}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=archive.PROJECT)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    archive.args = args
    h = archive.experiment("temperature/data/histories.csv")
    h = h.query("series=='sine' and signal in ['closed','separate','thermal']")
    cycles = groups(args.data/"feedback_cycles.csv.gz")
    steps = groups(args.data/"feedback_steps.csv.gz")
    assert len(h) == len(cycles) == 300 and len(steps) == 200
    records = pd.read_csv(args.data/"eligibility.csv.gz")
    records.sort_values(["seed","evolution","phase","test","cycle"], inplace=True)
    keys = ["seed","evolution","phase","test","cycle"]
    assert len(records) == 42000 and not records.duplicated(keys).any()
    assert records.cycle.tolist() == [1,2]*21000
    fields = [f"n{i:02d}" for i in range(1,31)]
    matrix = records[fields].to_numpy(dtype=np.int16).reshape((-1,60))
    index = records[keys[:-1]].iloc[::2].itertuples(index=False,name=None)
    register = {}
    for (seed, rule, phase, mode), counts in zip(index,matrix,strict=True):
        register.setdefault((seed,rule),{})[phase,mode] = counts
    jobs = []
    for r in h.to_dict("records"):
        key = (r["seed"], r["signal"])
        jobs.append((r, cycles[key], steps.get(key, []), register[key]))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(verify, jobs))
    h = pd.read_csv(args.data/"shade_cycles.csv")
    assert len(h)==92
    for name in ("closed","separate"):
        rows = h[h.evolution==name].sort_values("cycle")
        np.testing.assert_array_equal(rows.cycle, np.arange(1,47))
        total = sum(samples for _,_,mode,samples in results if mode==name)
        np.testing.assert_array_equal(rows.iloc[:,2:].to_numpy(), total)
    print("All 9,200 counts for the two shade distributions matched.")
    count = sum(x[0] for x in results)
    assert count == 90000
    print(count, "errors and temperatures. Maximum absolute discrepancy in K",
          max(x[1] for x in results))
    print("All 1,260,000 parent counts matched the independent weights.")
    print("All 54,000 terminal shade hashes and all interruption records matched.")


if __name__ == "__main__":
    main()
