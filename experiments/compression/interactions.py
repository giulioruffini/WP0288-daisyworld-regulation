"""Measure temperature error and code length with one interaction removed from founding.

Use the same 29% light histories and complete-record rule as the coding comparison.
The intact and thermally isolated populations come from the archived histories.
A further control reserves each vacancy for a descendant of its previous occupant.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import compare

ARMS = ("closed", "fixed", "separate", "inherited")


def setup(repo):
    global library, replay, sw, update
    library = compare.companion(repo)
    replay = library[0]
    sw = replay.sw
    from coupled import rule
    update = rule("separate")


def family(pair):
    intact, isolated = pair
    seed = intact["seed"]
    series = intact["series"]
    assert intact["signal"] == "closed" and isolated["signal"] == "separate"
    for field in ("seed", "series", "amplitude", "light_sha256"):
        assert intact[field] == isolated[field]
    assert intact["strict"] == 1 and intact["amplitude"] == .36
    start = dict(amplitude=.36, noisy=series == "fresh")
    # Independent generator instances start at exactly the same state.
    x, levels, rng = replay.starting(seed, "gradual", **start)
    y, copy_levels, rng_y = replay.starting(seed, "gradual", **start)
    assert np.array_equal(levels, copy_levels)
    assert replay.digest(levels) == intact["light_sha256"]
    assert len(levels) == 1380 and replay.LAST == 540
    temp = np.full((2, len(levels)), np.nan)
    first = len(levels)
    barren = 0
    for j, level in enumerate(levels):
        if j < first:
            t = update(x, level, rng, True)
            if t is None:
                first = j
            else:
                temp[0, j] = t
        # The former occupant supplies the offspring regardless of thermal fitness.
        albedo = y.mean()
        temp[1, j] = (sw.S * level * (1 - albedo) / sw.SIG) ** .25
        local = temp[1, j] + sw.Q * (albedo - y)
        barren += int(np.maximum(0., 1 - sw.K * (local - sw.TOPT) ** 2).sum() < 1e-9)
        vacant = rng_y.choice(sw.N, sw.D, replace=False)
        rng_y.random(sw.D)  # discard the parent draws, retaining matched mutations
        delta = rng_y.normal(0., sw.MUT, sw.D)
        y[vacant] = np.clip(y[vacant] + delta, 0, 1)
    assert replay.digest(rng_y.random(8)) == intact["draws_sha256"]
    assert first == isolated["first_miss"]
    complete = first == len(levels)
    assert complete == bool(isolated["strict"])
    if complete:
        assert replay.digest(x) == isolated["sha256"]
        assert replay.digest(rng.random(8)) == intact["draws_sha256"] == isolated["draws_sha256"]
    audit = dict(series=series, seed=seed, light_sha256=intact["light_sha256"],
                 isolated_completed_updates=first, isolated_complete=int(complete),
                 inherited_outside_growth_updates=barren, inherited_sha256=replay.digest(y))
    rows = []
    for arm, series_temp in zip(("separate", "inherited"), temp):
        if arm == "separate" and not complete:
            continue
        for row in compare.records(series, seed, arm, series_temp[-replay.LAST:], library):
            if arm == "separate":
                assert abs(row["rms_K"] - isolated["rms"]) < 1e-10
            rows.append(row)
    return audit, rows


def summary(data):
    keys = ["series", "seed", "arm", "bin_K"]
    assert not data.duplicated(keys).any()
    assert data.n.eq(540).all()
    for (series, step), part in data.groupby(["series", "bin_K"]):
        on = part[part.arm.eq("closed")].set_index("seed").sort_index()
        assert len(on) == 100
        for arm in ARMS[1:]:
            off = part[part.arm.eq(arm)].set_index("seed").sort_index()
            common = on.loc[off.index]
            drms = off.rms_K - common.rms_K
            dbits = off.lz78_record_bits - common.lz78_record_bits
            yield dict(series=series, bin_K=step, reference=arm, pairs=len(off),
                       reference_rms_K=off.rms_K.mean(), intact_rms_K=common.rms_K.mean(),
                       difference_rms_K=drms.mean(), reference_bpr=off.lz78_record_bits.mean()/540,
                       intact_bpr=common.lz78_record_bits.mean()/540, difference_bpr=dbits.mean()/540,
                       lower_rms=int((drms>0).sum()), shorter=int((dbits>0).sum()),
                       tie_bits=int((dbits==0).sum()), same_direction=int(((drms*dbits)>0).sum()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=compare.ROOT)
    parser.add_argument("--records", type=Path, default=Path(__file__).parent / "data/records.csv", help="records.csv produced by compare.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    args.out.mkdir(parents=True, exist_ok=False)
    repo = args.repo.resolve()
    runs = pd.read_csv(repo/"experiments/temperature/data/histories.csv", float_precision="round_trip")
    runs = runs[runs.series.isin(["fresh","sine"]) & runs.signal.isin(["closed","separate"])]
    pairs = [part.sort_values("signal").to_dict("records") for _,part in runs.groupby(["series","seed"])]
    assert len(pairs) == 200 and all(len(p)==2 for p in pairs)
    original = pd.read_csv(args.records)
    original = original[original.series.isin(["fresh","sine"])]
    assert len(original) == 1600 and set(original.arm) == {"fixed","closed"}
    audit, records = [], []
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(repo,)) as pool:
        for i, (row, entries) in enumerate(pool.map(family, pairs), 1):
            audit.append(row)
            records.extend(entries)
            if i % 50 == 0:
                print(f"Checked {i} of {len(pairs)} families.", flush=True)
    audit = pd.DataFrame(audit)
    new = pd.DataFrame(records).sort_values(["series","seed","arm","bin_K"])
    table = pd.DataFrame(summary(pd.concat([original, new], ignore_index=True)))
    for name, data in (("interruptions",audit),("interactions",new),("paired",table)):
        data.to_csv(args.out/f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n")
    print(table[table.bin_K.eq(1)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
