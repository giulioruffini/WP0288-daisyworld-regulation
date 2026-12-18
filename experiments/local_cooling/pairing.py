"""Test how assigning albedos to local cooling effects changes the response."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "src/daisyworld"
sys.path.insert(0, str(CODE))
import switch as sw

FIG5 = HERE.parent / "controls/data/consequence.csv"
DATA = CODE / "data/gray"
R = sw.D / sw.N
A0 = sw.OPT
DRAWS = 400
COUNTS = np.arange(DRAWS + 1)
CHOOSE = np.array([math.comb(DRAWS, i) for i in COUNTS], dtype=float)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def prepared(population, seed, stream):
    state = population.copy()
    rng = np.random.default_rng([288, seed, stream])
    for _ in range(10):
        if sw.update(state, sw.L0, rng, False) is None:
            raise ValueError("No eligible parent during preparation")
    return state


def temperature(mean_a, level):
    return (sw.S * level * (1 - mean_a) / sw.SIG) ** 0.25


def probabilities(t, u, mean_u):
    w = np.maximum(0, 1 - sw.K * (t + sw.Q * (mean_u - u) - sw.TOPT) ** 2)
    if w.sum() < 1e-9:
        raise ValueError("No eligible parent")
    return w / w.sum()


def assignments(u, seed, stream):
    """Permute optical albedo. The local cooling traits u stay at their sites."""
    yield -2, "original", u.copy()
    order = np.argsort(u)
    reverse = np.empty_like(u)
    reverse[order] = u[order[::-1]]
    yield -1, "reversed", reverse
    rng = np.random.default_rng([288, seed, stream])
    for trial in range(24):
        yield trial, "random", rng.permutation(u)


def sensitivity(a, u):
    """Compare the covariance formula with differentiation of the full response."""
    z = u - u.mean()
    assert np.max(sw.K * (sw.Q * z) ** 2) < 1
    cov = np.mean((a - a.mean()) * z)
    slope = 2 * R * sw.K * sw.Q * cov / (1 - sw.K * sw.Q**2 * np.mean(z**2))
    h = 1e-4
    plus, minus = [probabilities(sw.TOPT + d, u, u.mean()) for d in (h, -h)]
    numeric = R * ((plus - minus) @ a) / (2 * h)
    assert abs(slope - numeric) < 1e-10
    return slope


def steps(seed, u0, reference):
    first = {}
    ranked = np.sort(u0)
    for trial, mode, a0 in assignments(u0, seed, 4401):
        assert np.array_equal(np.sort(a0), ranked)
        slope = sensitivity(a0, u0)
        errors = []
        for sign in (-1, 1):
            level = sw.L0 * (1 + 0.12 * sign)
            rng = np.random.default_rng([288, seed, 52089])
            a, u = a0.copy(), u0.copy()
            trace = []
            for t in range(3):
                temp = temperature(a.mean(), level)
                trace.append(temp - sw.TOPT)
                if mode == "original":
                    expected = reference[seed, sign, t]
                    assert hashlib.sha256(a.astype("<f8").tobytes()).hexdigest() == expected["fingerprint"]
                    assert temp == float(expected["T"])
                if t == 2:
                    break
                prob = probabilities(temp, u, u.mean())
                vacancies = rng.choice(sw.N, sw.D, replace=False)
                parents = rng.choice(sw.N, sw.D, p=prob)
                rng.normal(0, sw.MUT, sw.D)  # Keep the original stream, suppress mutation.
                if t == 0:
                    if mode == "original":
                        first[sign] = prob, vacancies, parents
                    p, sites, indices = first[sign]
                    assert np.max(abs(p - prob)) < 1e-14
                    assert np.array_equal(sites, vacancies) and np.array_equal(indices, parents)
                a[vacancies], u[vacancies] = a[parents], u[parents]
            errors.append(trace)
        rms = np.sqrt(np.mean(np.square(errors), axis=0))
        yield dict(seed=seed, trial=trial, pairing=mode, slope=slope, initial=rms[0],
                   after_one=rms[1], after_two=rms[2])


def count_information(p):
    """Shannon information in the binomial count about a fair binary input, in bits."""
    assert min(p) > 0 and max(p) < 1
    law = np.array([CHOOSE * x**COUNTS * (1 - x)**(DRAWS - COUNTS) for x in p])
    assert np.max(abs(law.sum(axis=1) - 1)) < 1e-12
    mid = law.mean(axis=0)
    return sum(np.dot(v[v > 0], np.log2(v[v > 0] / mid[v > 0])) for v in law) / 2


def signal(seed, state):
    """Set 80 sites to either shade. Condition parent choice on the other 7,920."""
    u = np.random.default_rng([288, seed, 18217]).permutation(state)[80:]
    m = u.mean()
    u = u * (A0 / m) if m > A0 else 1 - (1 - u) * ((1 - A0) / (1 - m))
    assert abs(u.mean() - A0) < 1e-14
    labels = u > A0
    for mode in ("full", "temperature", "offset", "neither"):
        weights = []
        for sign in (-1, 1):
            mean = A0 + sign * 0.25 * 80 / sw.N
            t = temperature(mean, sw.L0) if mode in ("full", "temperature") else sw.TOPT
            local_mean = mean if mode in ("full", "offset") else A0
            weights.append(probabilities(t, u, local_mean))
        dark, light = [row[labels].sum() for row in weights]
        info = count_information((dark, light))
        if mode == "neither":
            assert info == 0 and dark == light
        else:
            assert (dark < light if mode == "offset" else dark > light)
        # Reassign only the receiver albedos. T depends on their sum. The cutoff
        # and the count depend on u, which stays at the same sites. For each sign
        # the complete law of the receiving parent therefore stays fixed.
        group = assignments(u, seed, 4402) if mode == "full" else [(-2, "original", u)]
        for trial, pairing, a in group:
            assert abs(a.mean() - A0) < 1e-14
            action = weights[0] @ a - weights[1] @ a
            yield dict(seed=seed, mode=mode, trial=trial, pairing=pairing,
                       p_dark=dark, p_light=light, bits=info, albedo_difference=action)


def save(folder, name, rows):
    with (folder / name).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(tests, signals):
    for mode in ("original", "random", "reversed"):
        medians = []
        for seed in sorted({r["seed"] for r in tests}):
            x = [r for r in tests if r["seed"] == seed and r["pairing"] == mode]
            s = [r for r in signals if r["seed"] == seed and r["mode"] == "full" and r["pairing"] == mode]
            assert len(x) == len(s) == (24 if mode == "random" else 1)
            cols = ["initial", "after_one", "after_two", "slope"]
            medians.append([np.median([r[c] for r in x]) for c in cols] +
                           [np.median([r["albedo_difference"] for r in s])])
        err0, err1, err2, slope, action = np.array(medians).T
        print(mode, "median errors (K), slope (/K), 1% albedo response", np.median(medians, axis=0))
        print("  halved", sum(err2 <= err0 / 2), "worsened", sum(err2 > err0))
        if mode == "original":
            assert np.all((slope > 0) & (action > 0) & (err2 <= err0 / 2))
        if mode == "reversed":
            assert np.all((slope < 0) & (action < 0) & (err2 > err0))
    for mode in ("full", "temperature", "offset", "neither"):
        rows = [r for r in signals if r["trial"] == -2 and r["mode"] == mode]
        assert len(rows) == 83
        print(mode, "median probabilities and information (bits)",
              np.median([[r[k] for k in ("p_dark", "p_light", "bits")] for r in rows], axis=0))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="a new directory")
    folder = parser.parse_args().output
    reference = {(int(r["seed"]), int(r["sign"]), int(r["step"])): r
                 for r in read(FIG5) if r["signal"] == "closed" and int(r["step"]) <= 2}
    seeds = sorted({s for s, _, _ in reference})
    assert len(seeds) == 83 and len(reference) == 83 * 2 * 3
    tests, signals = [], []
    with np.load(DATA / "trajectories.npz") as archive:
        for seed in seeds:
            original = archive[f"gradual_{seed}_population"]
            tests.extend(steps(seed, prepared(original, seed, 52088), reference))
            signals.extend(signal(seed, prepared(original, seed, 4911)))
    summarize(tests, signals)
    folder.mkdir()
    save(folder, "steps.csv", tests)
    save(folder, "sites.csv", signals)


if __name__ == "__main__":
    main()
