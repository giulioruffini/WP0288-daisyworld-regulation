"""Recompute the evidence in the supplement from the archived histories."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

from durations import independent_counts
from excursions import HERE, OLD, LAST, STEPS, jobs, schedule, sw
from parents import digest
from screens import overlap

DATA = HERE / "data"
KEYS = ["levels", "move", "hold", "spread"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def old_runs():
    assert len(overlap()) == 64
    original = read(OLD / "confirm.csv")
    replay = read(HERE.parent / "controls" / "data" / "confirm.csv")
    pd.testing.assert_frame_equal(original, replay[original.columns], check_exact=True)
    assert len(replay) == 384
    assert (replay.skipped == replay.missed_updates / STEPS).all()
    assert (replay.reading == replay.correct / replay.n_test).all()
    assert ((replay.first_miss == STEPS) == (replay.skipped == 0)).all()
    assert (replay.groupby(["total", "ramp", "hold", "levels"]).size() == 24).all()
    for path in [OLD / "screen.csv", OLD / "screen2.csv"]:
        screen = read(path)
        matches = screen.query("skipped == 0 and levels == 3 and usual == 3")
        print(path.name, len(matches), "uninterrupted three-group matches")
    result = replay.rename(columns={"total": "spread", "ramp": "move",
                                    "usual": "usual40", "missed_updates": "missed",
                                    "n_test": "tests", "correct": "identified"})
    result["time40"] = (result.exact * LAST).round().astype(int)
    result["continuous"] = (result.first_miss == STEPS).astype(int)
    assert np.allclose(result.time40 / LAST, result.exact)
    return result


def group_table(a):
    rows = []
    for key, c in a.groupby(KEYS, sort=False):
        ok = c.continuous == 1
        match = c.usual40 == c.levels
        half = c.time40 > LAST / 2
        words = dict(zip(KEYS, key))
        row = dict(**words, runs=len(c), complete=int(ok.sum()),
                   match=int((ok & match).sum()), with_pauses=int(match.sum()),
                   majority=int((ok & half).sum()), majority_with_pauses=int(half.sum()),
                   missed=int(c.missed.sum()), scheduled=STEPS*len(c),
                   matching_observations=int(c.time40.sum()), observations=LAST*len(c),
                   identified=int(c.identified.sum()), tests=int(c.tests.sum()),
                   identified_complete=int(c.loc[ok, "identified"].sum()),
                   tests_complete=int(c.loc[ok, "tests"].sum()))
        for b in (30, 60):
            if f"usual{b}" in c:
                row[f"match{b}"] = int((ok & (c[f"usual{b}"] == c.levels)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def design(root, name):
    runs = read(root / (name + ".csv"))
    plan = jobs("screen" if name == "grid" else name, root)
    assert len(runs) == len(plan)
    assert not runs.duplicated(KEYS + ["seed"]).any()
    assert ((runs.first_miss == STEPS) == (runs.continuous == 1)).all()
    for row, job in zip(runs.itertuples(), plan, strict=True):
        assert (row.levels, row.move, row.hold, row.spread, row.seed, row.q) == job[:6]
        assert 0 <= row.first_miss <= STEPS
        assert abs(row.d - sw.TOPT * (row.spread**(1 / (4 * row.move + 4)) - 1)) < 1e-10
        if not job[-1] and not row.continuous:
            assert np.isnan(row.time40) and np.isnan(row.usual40)
        else:
            assert 0 <= row.missed <= STEPS - row.first_miss
            assert bool(row.continuous) == (row.missed == 0)
            assert 0 <= row.time40 <= LAST
    return runs


def observations(root, name, frame):
    paths = sorted(root.glob(name + "*.npz"))
    assert len(paths) == (len(frame) + 383) // 384
    seen = set()
    for path in paths:
        with np.load(path) as archive:
            indices = sorted(int(k.split("_")[0]) for k in archive.files if k.endswith("_mean"))
            for idx in indices:
                assert idx not in seen
                seen.add(idx)
                yield idx, archive[str(idx) + "_hist"], archive[str(idx) + "_mean"]
    assert seen == set(frame.index)


def check_observations(root, name, runs):
    hashes = {}
    conditional = {}
    for idx, hist, A in observations(root, name, runs):
        row = runs.loc[idx]
        n, m, h, seed = [int(row[k]) for k in ("levels", "move", "hold", "seed")]
        assert hist.shape == (LAST, 40) and A.shape == (LAST,)
        assert np.all(np.abs(hist @ (np.arange(40) + .5) / (40 * sw.N) - A) <= .0125)
        counts = independent_counts(hist)
        assert np.bincount(counts).argmax() == row.usual40
        assert (counts == n).sum() == row.time40
        light, labels = schedule(n, m, h, row.spread, seed)
        held = labels[::m+h]
        complete = held[:len(held) // n * n].reshape(-1, n)
        assert (np.sort(complete, axis=1) == np.arange(n)).all()
        assert np.allclose([light[0], light[-LAST:].max() / light[-LAST:].min()],
                           [sw.L0, row.spread])
        # Reconstruct the end of each hold from the clock rather than the stored labels.
        ends = np.arange(h-1, STEPS-1, m+h)
        ends = ends[ends >= STEPS - LAST]
        obs = A[ends + LAST - STEPS]
        levels = labels[ends]
        split = len(ends) // 2
        fit = [obs[:split][levels[:split] == k].mean() for k in range(n)]
        assert np.isfinite(fit).all()
        right = np.array([np.argmin(np.abs(fit - a)) == ell
                          for a, ell in zip(obs[split:], levels[split:])])
        assert right.sum() == row.identified and len(ends) - split == row.tests
        smaller = counts[ends[split:] + LAST - STEPS] < n
        conditional[idx] = (int(right[smaller].sum()), int(smaller.sum()))
        hashes[n, m, h, row.spread, seed] = digest(hist, A)
    if name == "confirm":
        short = runs.query("levels==3 and spread==1.54 and move==2 and hold==3")
        slow = runs.query("levels==3 and spread==1.60 and move==5 and hold==10")
        for subset, expected in ((short, [101, 142]), (slow, [2245, 2293])):
            np.testing.assert_array_equal(np.sum([conditional[i] for i in subset.index], axis=0), expected)
        assert len(slow) == 48 and slow.continuous.min() == 1
        assert (slow.usual40 < 3).all()
        assert (short.time40 >= .82 * LAST).all()
        print("Correct when fewer than three groups were present, long holds: 2245 of 2293")
    return hashes


def check_parents(root, hashes):
    records = read(root / "parents.csv.gz")
    # Check every input, the trial identities, the direction of selection, and the control.
    assert len(records) == 48 * 288 * 2
    assert not records.duplicated(["seed", "t"]).any()
    for line in (root / "parents.csv.sha256").read_text().splitlines():
        key, seed = line.split()
        assert hashes[3, 2, 3, 1.54, int(seed)] == key
    assert records.seed.nunique() == 48
    for seed, g in records.groupby("seed"):
        light, labels = schedule(3, 2, 3, 1.54, seed)
        t = g.t.to_numpy()
        assert (g.reading == t % 5 + 1).all()
        assert np.array_equal(g.level, labels[t])
        assert np.array_equal(g.previous, labels[t - (t % 5) - 3])
        assert np.allclose(g.temperature**4 * sw.SIG, sw.S * light[t] * (1 - g.albedo))
    ready = records.groups == 3
    assert (records.winner.notna() == ready).all()
    kept = records[ready]
    groups = ["dark", "middle", "pale"]
    weights = kept[["weight_" + k for k in groups]].to_numpy()
    assert np.array_equal(kept.winner, np.array(groups)[np.argmax(weights, axis=1)])
    x = records.query("level == 1 and reading == 1")
    assert len(x) == 4608
    # The observed response can be measured even when three peaks are absent.
    arrivals = x[x.previous != 1].copy()
    runs = read(root / "confirm.csv")
    subset = runs.query("levels == 3 and move == 2 and hold == 3 and spread == 1.54")
    extra = read(root / "preceding.csv").set_index("seed")
    assert len(extra) == 48 and extra.shape[1] == 3 and np.isfinite(extra).all().all()
    with np.load(root / "confirm-1.npz") as file:
        for i, row in subset.iterrows():
            indexes = arrivals.seed == row.seed
            t = arrivals.loc[indexes, "t"].to_numpy() + LAST - STEPS
            a = file[str(i) + "_mean"]
            assert np.array_equal(arrivals.loc[indexes, "albedo"], a[t])
            arrivals.loc[indexes, "next_albedo"] = a[t + 1]
            arrivals.loc[indexes, "next_T"] = (sw.S * sw.L0 * (1 - a[t + 1]) / sw.SIG)**.25
    arrivals["delta_T"] = arrivals.next_T - arrivals.temperature
    arrivals["delta_A"] = arrivals.next_albedo - arrivals.albedo
    arrivals["closer"] = abs(arrivals.next_T - sw.TOPT) < abs(arrivals.temperature - sw.TOPT)
    assert np.array_equal(arrivals.delta_A > 0, arrivals.previous == 0)
    assert np.array_equal(arrivals.delta_A < 0, arrivals.previous == 2)
    assert arrivals.closer.all()
    actual = arrivals.groupby("previous").agg(visits=("seed", "size"), runs=("seed", "nunique"),
        closer=("closer", "sum"), mean_albedo=("albedo", "mean"), mean_T=("temperature", "mean"),
        mean_change_T=("delta_T", "mean"), mean_change_A=("delta_A", "mean"))
    assert list(actual.visits) == [2051, 2060] and list(actual.runs) == [48, 48]
    assert list(actual.mean_change_T.round(1)) == [-1.8, 2.5]
    print(actual.round(4).to_string())
    first = x.query("groups == 3")
    assert len(first) == 4508 and (first.fixed_winner == "middle").all()
    assert (first.excess_middle > 0).all()
    assert list(first.groupby("previous").size()) == [2002, 489, 2017]
    assert list(first.groupby("previous").seed.nunique()) == [48]*3
    assert (first.query("previous == 0").winner == "pale").all()
    assert (first.query("previous == 2").winner == "dark").all()
    assert (first.query("previous == 1").winner == "middle").sum() == 351
    out = first.groupby("previous").agg(eligible=("t", "size"), mean_albedo=("albedo", "mean"),
        mean_T=("temperature", "mean"), minimum_T=("temperature", "min"),
        maximum_T=("temperature", "max"), middle_excess=("excess_middle", "mean"))
    out["all_returns"] = x.groupby("previous").size()
    for k in groups:
        out[k+"_highest"] = (first.winner == k).groupby(first.previous).sum()
    out["middle_highest_fixed"] = (first.fixed_winner == "middle").groupby(first.previous).sum()
    print(out.round(4).to_string())
    return out.reset_index(), actual.reset_index()


def check_visits(root, hashes):
    a = read(root / "durations.csv")
    assert len(a) == 192 and not a.duplicated(["seed", "move", "visits"]).any()
    assert (a.groupby("seed").sequence.nunique() == 1).all()
    assert (a["updates"] == a.visits * (a.hold + a.move)).all()
    assert a.missed.sum() == 0
    base = a[a["updates"] == STEPS]
    assert len(base) == 96
    for r in base.itertuples():
        assert hashes[3, r.move, 3, 1.54, r.seed] == r.digest
    result = a.assign(match=(a.usual == 3)).groupby(["visits", "move"]).agg(
        runs=("seed", "size"), matches=("match", "sum"), time3=("time3", "sum"),
        observations=("late", "sum")).reset_index()
    assert list(result.matches) == [46, 0, 48, 0]
    return result


def main(root, save, partial):
    earlier = group_table(old_runs())
    assert earlier.query("levels == 4").with_pauses.max() == 8
    assert earlier.query("levels == 4").majority_with_pauses.max() == 5
    assert earlier.query("levels == 3").match.max() == 0
    assert earlier.query("levels == 2").match.max() == 24
    assert (earlier.query("levels == 5").with_pauses == 0).all()
    for name in ("grid", "refine") if partial else ("grid", "refine", "more"):
        a = design(root, name)
        print(name, len(a), "histories,", int(((a.levels == a.usual40)&(a.continuous == 1)).sum()),
              "uninterrupted matches")
    tables = {"previous": earlier}
    for name in ("confirm", "spacing") if partial else ("confirm", "spacing", "beyond"):
        runs = design(root, name)
        hashes = check_observations(root, name, runs)
        tables[name] = group_table(runs)
        print(name, "verified", len(hashes), "histories")
        if name == "confirm":
            tables["parents"], tables["response"] = check_parents(root, hashes)
            tables["visits"] = check_visits(root, hashes)
            primary = tables[name].query("move == 2 and hold == 3 and spread == 1.54")
            for key in ["match", "majority", "match30", "match60"]:
                assert list(primary[key]) == [48, 48, 0, 0]
            assert list(primary.complete) == [48]*4
            assert list(primary.identified) == [6912, 4833, 3819, 3024]
    for name, table in tables.items():
        path = root / ("summary_" + name + ".csv")
        if save:
            table.to_csv(path, index=False)
        elif not partial:
            pd.testing.assert_frame_equal(read(path), table, check_exact=True)
    print("All checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--partial", action="store_true")
    options = parser.parse_args()
    main(options.data, options.save, options.partial)
