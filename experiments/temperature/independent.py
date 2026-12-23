"""Recompute the paired sinusoid without importing the simulation or its constants."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np

# Share only the external random draws and light wave, keeping the model below independent.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "daisyworld"))
from exposure_inputs import Mutations, sine


def hash_vector(values):
    return hashlib.sha256(values.astype("<f8").tobytes()).hexdigest()


EDGES = {count: np.linspace(0, 1, count+1)[1:-1] for count in (20, 30, 40, 60)}


def split(shades, count):
    # Independent implementation of the smoothed peak criterion in S1.3.
    bins = np.searchsorted(EDGES[count], shades, side="right")
    n = np.bincount(bins, minlength=count)
    p = np.pad(n, 1, mode="edge")
    y = p[:-2] + p[2:] + 2*n
    peaks = [i for i in range(count)
             if (i == 0 or y[i] > y[i-1]) and (i == count-1 or y[i] >= y[i+1])
             and 20*y[i] > max(y)]
    if len(peaks) < 2:
        return False, False

    def classify(direction):
        # The archive selects the last two after a stable sort by height.
        # Ties for second place therefore favor the higher albedo.
        lo, hi = sorted(sorted(peaks, key=lambda i: (-y[i], direction*i))[:2])
        return bool(1 - min(y[lo:hi+1]) / min(y[lo], y[hi]) > .35)

    return classify(-1), classify(1)


def replay(row):
    # Common streams for the model with feedback and the one with light alone.
    a0 = 1 - 295.5**4 * 5.67e-8 / (917. * 1.26)
    rng = np.random.default_rng(int(row["seed"]))
    rng.normal(a0, .02, 8000)
    rng.normal(size=1380)
    rng = Mutations(rng, int(row['seed']))
    a = np.full(8000, a0)
    t = np.arange(1380)
    L = 1.26 + .36 * np.minimum(1., t / 840) * sine()
    assert hash_vector(L) == row["light_sha256"]
    live = row["signal"] == "thermal"
    assert live or row["signal"] == "separate"
    fixed = (917. * L * (1 - a0) / 5.67e-8)**.25
    mean = np.empty(1380)
    flags = {n: [] for n in EDGES}
    spreads = []

    def observe():
        spreads.append(a.std())
        for n in EDGES:
            flags[n].append(split(a, n))

    for j in range(1380):
        mean[j] = a.mean()
        common = (917. * L[j] * (1 - mean[j]) / 5.67e-8)**.25 if live else fixed[j]
        patch = common + 20. * (a0 - a)
        w = (1 - .003265 * (patch - 295.5)**2).clip(min=0.)
        total = w.sum()
        assert total >= 1.e-9, (row["seed"], j)
        if j >= 840:
            observe()
        sites = rng.choice(8000, 800, replace=False)
        parents = rng.choice(8000, 800, p=w / total)
        a[sites] = (a[parents] + rng.normal(0., .008, 800)).clip(0, 1)
    assert hash_vector(a) == row["sha256"]
    assert hash_vector(rng.random(8)) == row["draws_sha256"]
    observe()
    preferred, alternate = np.array(flags[30]).T
    metrics = dict(signal=row["signal"], seed=row["seed"], median_sd=np.median(spreads))
    for n in EDGES:
        selected = np.array(flags[n])[:, 0]
        metrics[f"checks_{n}"] = selected.sum()
        metrics[f"final_{n}"] = int(selected[-1])
    assert preferred[-1] == int(row["split"])
    assert preferred.sum() == int(row["split_checks"])
    assert preferred[-1] == alternate[-1] and preferred.all() == alternate.all()
    changed = np.count_nonzero(preferred != alternate)
    temperature = (917. * L * (1 - mean) / 5.67e-8)**.25
    err = np.linalg.norm(temperature[840:] - 295.5) / np.sqrt(540)
    err0 = np.linalg.norm(fixed[840:] - 295.5) / np.sqrt(540)
    assert abs(err - float(row["rms"])) < 1.e-11
    assert abs(err0 - float(row["fixed_rms"])) < 1.e-11
    assert (err < err0) == live
    return np.stack([L, fixed, mean, temperature])[:, 840:].reshape(4, 18, 30), changed, metrics


def check(inputs, out, workers, sensitivity):
    with inputs.open() as f:
        rows = [r for r in csv.DictReader(f) if r["series"] == "sine"
                and r["signal"] in ("separate", "thermal")]
    rows.sort(key=lambda r: (r["signal"], int(r["seed"])))
    assert [int(r["seed"]) for r in rows] == list(range(12001, 12101))*2
    assert [r["signal"] for r in rows] == ["separate"]*100 + ["thermal"]*100
    with ProcessPoolExecutor(workers) as pool:
        trajectories, differences, metrics = zip(*pool.map(replay, rows))
    if sensitivity is not None:
        with sensitivity.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=metrics[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(metrics)
    for n in EDGES:
        counts = np.array([m[f"checks_{n}"] for m in metrics]).reshape(2, 100)
        print(n, "bins. Counts split throughout, without and with feedback:",
              (counts == 541).sum(axis=1), "Median share of observations:", np.median(counts, axis=1)/541)
    x = np.stack(trajectories).reshape(2, 100, 4, 18, 30)
    assert sum(differences) == 2
    print("Reversing the tie rule changed", sum(differences), "of", 541 * len(rows), "observations.")
    np.testing.assert_array_equal(x[0, :, :2], x[1, :, :2])
    print("Both independent replays matched all 200 populations, split counts, light sequences and errors.")
    # Phase summaries are descriptive. The 18 cycles within a population are repeated measures.
    L = np.median(x[0, :, 0], axis=(0, 1))
    gray = np.median(x[0, :, 1], axis=(0, 1))
    goal = 1 - 5.67e-8 * 295.5**4 / (917. * L)
    fields = dict(update=np.arange(30), light=L, gray=gray, required=goal)
    for i, label in enumerate(("separate", "thermal")):
        for j, name in enumerate(("albedo", "temperature"), 2):
            for q in (10, 50, 90):
                fields[f"{label}_{name}_{q}"] = np.percentile(x[i, :, j], q, axis=(0, 1))
        z = x[i, :, 3]
        print(label, "median temperatures at mean irradiance on the rising and falling halves",
              np.median(z[:, :, 0]), np.median(z[:, :, 15]))
    if out is not None:
        with out.open("x", newline="") as f:
            table = csv.writer(f, lineterminator="\n")
            table.writerow(fields)
            table.writerows(zip(*fields.values()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the independent check")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sensitivity", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    check(args.inputs, args.out, args.workers, args.sensitivity)
