"""Replay the exposure and test schedules in the ordering experiment.

Each of 100 gray populations first experiences the same type of smooth
irradiance cycles. Sibling populations then encounter different permutations
of the same irradiances. Test both initial directions of each signal, without
mutation, after ten updates at mean light. Output goes to a new directory.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from exposure_inputs import Mutations, sine
from switch import K, L0 as L, N, OPT as GRAY, Q, S, SIG, TOPT as T, update

SEEDS = range(1931101, 1931201)
ARMS = {"S": ("S", 0), "P": ("S", 5), "D": ("S2", 0), "W": ("S2", 20), "A": ("A", 0)}
PROBES = ("A", "A2", "A4", "A8", "S")


def score(a, bins=30):
    counts = np.bincount(np.minimum((a * bins).astype(int), bins - 1), minlength=bins)
    c = np.convolve(np.pad(counts, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    peaks = np.flatnonzero(
        (c > np.r_[-np.inf, c[:-1]])
        & (c >= np.r_[c[1:], -np.inf])
        & (c > 0.05 * c.max())
    )
    if len(peaks) < 2:
        return 0.0, 0.0
    lo, hi = sorted(sorted(peaks, key=lambda i: c[i])[-2:])
    return 1 - c[lo : hi + 1].min() / min(c[lo], c[hi]), (hi - lo) / bins


def irradiances(amp, block):
    idx = np.arange(30)
    swap = np.array([j for j in range(1, 15) if ((j - 1) // block) % 2], dtype=int)
    idx[swap], idx[swap + 15] = idx[swap + 15].copy(), idx[swap].copy()
    wave = sine()[:30].copy()
    wave[15] = 0.0
    deviations = amp * np.tile(wave, 46) * np.minimum(1, np.arange(1380) / 840)
    original = (L * (1 + deviations)).reshape(46, 30)
    ordered = original[:, idx]
    assert np.array_equal(np.sort(ordered, axis=1), np.sort(original, axis=1))
    assert np.allclose(
        abs(original[28:] - L), abs(ordered[28:] - L), rtol=0, atol=1.0e-14
    )
    return ordered.ravel()


def decompose(name):
    if name.startswith("B"):
        return int(name[1:]), 1
    return (14 if name[0] == "S" else 1), int(name[1:] or "1")


def train_light(name):
    block, d = decompose(name)
    x = irradiances(0.24, block).reshape(-1, d, 30)
    ordered = x.transpose(0, 2, 1).ravel()
    original = irradiances(0.24, 14).reshape(-1, 60)
    assert np.array_equal(np.sort(ordered.reshape(-1, 60)), np.sort(original))
    return ordered


def challenge(name, amp=0.12):
    b, d = decompose(name)
    single = irradiances(amp, b)[-30:] - L
    out = np.tile(np.repeat(single, d), 8 // d)
    assert np.array_equal(
        np.sort(out), np.sort(np.tile(irradiances(amp, 14)[-30:] - L, 8))
    )
    return out


def temperature_stats(temps):
    a = np.asarray(temps)
    error = np.sqrt(np.mean((a - T) ** 2))
    assert np.isclose(error**2, a.var() + (a.mean() - T) ** 2, atol=2e-11, rtol=0.0)
    return dict(mean_K=a.mean(), sd_K=a.std(), rmse_K=error)


def response(a):
    # Positive in the direction that corrects a sustained change.
    d = []
    temp = []
    for sign in (-1, 1):
        m = a.mean()
        baseline = (S * (L * (1 + sign * 0.12)) * (1 - m) / SIG) ** 0.25
        w = np.maximum(0.0, 1 - K * (baseline + Q * (m - a) - T) ** 2)
        inc = 0.1 * (np.average(a, weights=w) - m)
        d.append(sign * inc)
        after = (S * (L * (1 + sign * 0.12)) * (1 - (m + inc)) / SIG) ** 0.25
        temp.append(sign * (baseline - after))
    return dict(dA=np.mean(d), cooling_K=np.mean(temp))


def test(a, seed, wave, *, diagnostic=False):
    results = []
    for sign in (-1, 1):
        b = a.copy()
        rng = np.random.default_rng([seed, 18026, 4])
        temps = []
        for light in L + sign * wave:
            t = update(b, light, rng, False)
            if t is None:
                break
            temps.append(t)
        results.append(temps)
    rec = dict(neg_steps=len(results[0]), pos_steps=len(results[1]))
    if min(map(len, results)) == len(wave):
        aT = np.asarray(results)
        sq = (aT - T) ** 2
        fixed = (S * (L + np.outer([-1, 1], wave)) * (1 - GRAY) / SIG) ** 0.25
        rec.update(
            **temperature_stats(aT),
            early_K=np.sqrt(sq[:, :30].mean()),
            late_K=np.sqrt(sq[:, 120:].mean()),
            fixed_K=np.sqrt(((fixed - T) ** 2).mean()),
        )
        if diagnostic:
            # At the same next light, omit only the replacement just made.
            light = L + np.outer([-1, 1], wave)
            before = aT[:, :-1] * (light[:, 1:] / light[:, :-1]) ** 0.25 - T
            after = aT[:, 1:] - T
            cooling = before - after
            score_diff = before**2 - after**2
            assert np.allclose(
                score_diff, 2 * before * cooling - cooling**2, atol=1.0e-11, rtol=0.0
            )
            rec.update(
                n_next=before.size,
                without_K=np.sqrt((before**2).mean()),
                with_K=np.sqrt((after**2).mean()),
                benefit_K2=score_diff.mean(),
                effective=(score_diff > 0).mean(),
            )
    return rec


def prepare():
    global training, waves
    training = {name: train_light(name) for name, _ in ARMS.values()}
    waves = {name: challenge(name) for name in PROBES}


def rotated(name, offset):
    n = 2 if name == "S2" else 1
    original = training[name].reshape(-1, 30 * n)
    x = np.roll(original, -offset * n, axis=1).ravel()
    assert np.array_equal(
        np.sort(x.reshape(-1, 60)), np.sort(training["S"].reshape(-1, 60))
    )
    return x


def grow(a, light, rng):
    x = a.copy()
    history = []
    for y in light:
        t = update(x, y, rng, True)
        if t is None:
            return None, history
        history.append(t)
    return x, history


def write_csv(name, rows):
    with name.open("x") as out:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(out, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def record(seed, arm, a, h):
    info = dict(seed=seed, arm=arm)
    row = dict(info, steps=len(h), prep_steps=0)
    if a is None:
        return row, []
    assert len(h) == 1380
    row.update(
        **temperature_stats(h[-540:]),
        mean=a.mean(),
        sd=a.std(),
        split=int(score(a)[0] > 0.35),
        digest=sha256(a.astype("<f8").tobytes()).hexdigest(),
    )
    rng = np.random.default_rng([seed, 18026, 0])
    x = a.copy()
    for i in range(10):
        if update(x, L, rng, False) is None:
            row.update(prep_steps=i)
            return row, []
    row.update(
        prep_steps=10,
        natural=x.mean(),
        spread=x.std(),
        entry_split=int(score(x)[0] > 0.35),
        entry_K=(S * L * (1 - x.mean()) / SIG) ** 0.25,
        **response(x),
    )
    trials = []
    for label, signal in waves.items():
        trial = test(x, seed, signal, diagnostic=True)
        if trial.get("n_next"):
            assert trial["n_next"] == 478
        trials.append(dict(info, test=label, amplitude=0.12, **trial))
    trials.append(
        dict(
            info,
            test="A",
            amplitude=0.24,
            **test(x, seed, challenge("A", 0.24), diagnostic=True),
        )
    )
    return row, trials


def one(seed):
    rng = np.random.default_rng(seed)
    # Preserve the common random stream even with identical founders and no noise.
    rng.normal(GRAY, 0.02, N)
    rng.normal(0, 1, 1380)
    a, h = grow(np.full(N, GRAY), training["S"], Mutations(rng, seed))
    row, tests = record(seed, "before", a, h)
    rows = [row]
    if a is None:
        return rows, tests
    for name, (pattern, shift) in ARMS.items():
        lev = rotated(pattern, shift)
        rng = np.random.default_rng([seed, 18026, 1380])
        b, h = grow(a, lev, Mutations(rng, seed, reorder=True))
        row, tmp = record(seed, name, b, h)
        rows.append(row)
        tests.extend(tmp)
    return rows, tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=False, parents=True)
    records, tests = [], []
    with ProcessPoolExecutor(args.workers, initializer=prepare) as pool:
        for i, (r, p) in enumerate(pool.map(one, SEEDS), 1):
            records.extend(r)
            tests.extend(p)
            if i % 10 == 0:
                print(i, "ancestors", len(tests), "assessments", flush=True)
    write_csv(args.dest / "histories.csv", records)
    write_csv(args.dest / "tests.csv", tests)


if __name__ == "__main__":
    main()
