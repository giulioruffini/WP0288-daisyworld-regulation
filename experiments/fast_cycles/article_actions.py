"""Intervene optically after the first update of each of the 32 step tests."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import gzip
import io
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "src" / "daisyworld"
sys.path.insert(0, str(CODE))
from learning import STAGES, jobs, continue_path
from switch import N, S, SIG, TOPT, L0, LENGTH, OPT, start, update
from rechallenge import match_mean

DATA = CODE / "data" / "gray"
LABELS = dict(zip(STAGES, ("founding", "exposed", "constant", "restored")))
KEYS = ["history", "seed", "survives", "stage", "matched"]


def temperature(light, albedo):
    assert 0. < light and 0. <= albedo <= 1.
    return (S * light * (1. - albedo) / SIG) ** .25


def response(state, seed, j, shift):
    trial = state.copy()
    initial = float(state.mean())
    light = L0 * (1. + shift)
    draws = np.random.default_rng([288, seed, 4913, j])
    hold = update(trial, light, draws, False)
    assert hold is not None
    assert abs(hold - temperature(light, initial)) < 1.e-10
    change = float(trial.mean()) - initial
    required = 1. - SIG * TOPT**4 / (S * light) - initial
    act = temperature(light, initial + change)
    reverse = temperature(light, initial - change)
    assert abs(act - hold * (1. - change / (1. - initial))**.25) < 1.e-9
    for t in range(1, 10):
        last = update(trial, light, draws, False)
        assert last is not None
        if t == 1:
            assert abs(last - act) < 1.e-10
    return dict(draw=j, shift=shift, A=initial, delta=change, target=required,
                hold=hold-TOPT, act=act-TOPT, reverse=reverse-TOPT, tenth=last-TOPT)


def run(job):
    seed, history, status, constant, restore, expected = job
    a, levels, _, _, _, stop = start(seed, history, identical=True)
    assert stop == int(status["steps"]) and a is not None and np.array_equal(a, expected)
    b = continue_path(a, np.full(LENGTH, L0), seed, 202, constant)
    assert b is not None
    c = continue_path(b, levels, seed, 203, restore)
    steps = np.random.default_rng([288, seed, 4912]).uniform(.08, .16, 16)
    records = []
    for stage, population in zip(STAGES, (np.full(N, OPT), a, b, c)):
        if population is None:
            continue
        x = population.copy()
        prep = np.random.default_rng([288, seed, 4911])
        for j in range(10):
            assert update(x, L0, prep, False) is not None
        for matched, state in enumerate((x, match_mean(x)[0])):
            for j, magnitude in enumerate(steps):
                for shift in (-magnitude, magnitude):
                    records.append(dict(history=history, seed=seed, survives=int(c is not None),
                                        stage=LABELS[stage], matched=matched,
                                        **response(state, seed, j, shift)))
    return records


def aggregate(df):
    ref = pd.read_csv(DATA / "learning.csv", float_precision="round_trip")
    ref["stage"] = ref.stage.map(LABELS)
    ref = ref.set_index(KEYS).sort_index()
    expected = 2 * (3*(83 + 25) + 78 + 20)
    assert len(ref) == expected and not ref.missing.any() and len(df) == expected * 32
    assert not df.isna().any().any()
    assert not df.duplicated([*KEYS, "draw", "shift"]).any()
    assert df["shift"].abs().between(.08, .16).all()
    assert df.groupby(KEYS + ["draw"])["shift"].sum().abs().max() < 1.e-13
    per = df.groupby(KEYS)
    assert (per.size() == 32).all()
    cols = ["hold", "act", "reverse", "tenth"]
    rms = np.sqrt(df[cols].pow(2).groupby([df[k] for k in KEYS]).mean())
    assert rms.index.equals(ref.index)
    assert np.allclose(per.A.first(), ref.start_mean, atol=1.e-12, rtol=0)
    assert np.allclose(rms.tenth, ref.changed, atol=1.e-10, rtol=0)
    df = df.assign(helps=(df.act.abs() < df.hold.abs() - 1.e-10).astype(int),
                   hurts=(df.reverse.abs() > df.hold.abs() + 1.e-10).astype(int),
                   fraction=df.delta / df.target)
    per = df.groupby(KEYS)
    rms["helps"] = per.helps.sum()
    rms["hurts"] = per.hurts.sum()
    rms["fraction"] = per.fraction.median()
    result = []
    for (hist, matched), trials in rms.reset_index().groupby(["history", "matched"]):
        for scope in ("all", "complete"):
            eligible = trials if scope == "all" else trials[trials.survives == 1]
            for stage in list(LABELS.values())[:3 if scope == "all" else 4]:
                v = eligible[eligible.stage == stage]
                count = dict(gradual=(83, 78), late=(25, 20))[hist][int(scope == "complete")]
                assert len(v) == count
                result.append(dict(history=hist, matched=matched, scope=scope, stage=stage,
                                   n=count, steps=count*32, **v[cols + ["fraction"]].median().to_dict(),
                                   helps=v.helps.sum(), hurts=v.hurts.sum(),
                                   benefit=int((v.act < v.hold - 1.e-10).sum()),
                                   harm=int((v.reverse > v.hold + 1.e-10).sum())))
    print("All", len(ref), "archived reading-ten RMS values agree. Maximum difference in K:",
          abs(rms.tenth - ref.changed).max(), flush=True)
    return pd.DataFrame(result)


def main(dest, workers):
    if not __debug__:
        raise RuntimeError("Enable assertions for the replay.")
    dest.mkdir(exist_ok=True, parents=True)
    raw = dest / "article_trials.csv.gz"
    if raw.exists():
        raise FileExistsError("Use a new folder for the 32-step replay.")
    todo = [job for job in jobs(DATA) if job[-1] is not None]
    assert len(todo) == 108
    records = []
    with ProcessPoolExecutor(workers) as pool:
        for i, block in enumerate(pool.map(run, todo)):
            records.extend(block)
            if (i + 1) % 12 == 0:
                print(i+1, "histories", flush=True)
    with gzip.GzipFile(str(raw), "wb", mtime=0) as fp:
        with io.TextIOWrapper(fp, encoding="utf-8", newline="") as out:
            w = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    table = aggregate(pd.read_csv(raw, float_precision="round_trip"))
    table.to_csv(dest / "article_actions.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    main(args.folder, args.workers)
