"""Replay the three archived histories and test their unaltered descendants.

See design.md. The two crosses share the same off/off cell. All
measurements are read-only by default. Use --write with an empty output folder
to generate the two data files, and --workers to adjust parallelism.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from gzip import compress
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import cohorts as archive
from tables import check_csv_bytes
import feedback_history as history
from exposure_inputs import sine


SOURCES = {"closed": ("closed", "separate"), "separate": ("closed", "separate", "thermal"),
           "thermal": ("thermal", "separate")}
CYCLE = 1.26 + .36 * sine()[:30]


def start(folder):
    global sw
    history.setup(folder)
    sw = history.sw
    assert (sw.L0, sw.TOPT, sw.OPT, sw.PERIOD) == (1.26, 295.5, archive.GRAY, 30)


def draws(seed, phase, count, label):
    # Precompute the random schedule. Missing births never shift the schedule.
    gen = np.random.default_rng([288, seed, phase, label])
    return [(gen.choice(sw.N, sw.D, replace=False), gen.random(sw.D)) for _ in range(count)]


def replace(x, level, mode, draw):
    A = x.mean()
    T = history.temperature(A, level)
    used = history.temperature(sw.OPT, level) if mode == "separate" else T
    offset = A if mode == "closed" else sw.OPT
    patch = used + sw.Q * (offset - x)
    w = np.maximum(0., 1 - sw.K * (patch - sw.TOPT)**2)
    if w.sum() < 1.e-9:
        return T, False
    vacant, u = draw
    cdf = np.cumsum(w / w.sum())
    parent = np.searchsorted(cdf / cdf[-1], u, side="right")
    x[vacant] = x[parent]
    return T, True


def continuation(a, phase, mode, schedule):
    x = a.copy()
    result = dict(test=mode)
    for k in (1, 2):
        y = np.empty(30)
        mask = 0
        for j, draw in enumerate(schedule[30*(k-1):30*k]):
            y[j], eligible = replace(x, CYCLE[(phase + j) % 30], mode, draw)
            if not eligible:
                mask |= 1 << j
        result[f"rms{k}"] = np.sqrt(np.mean((y - sw.TOPT)**2))
        result[f"miss{k}"] = mask
        result[f"end{k}"] = history.digest(x)
    return result


def steps(a, schedule):
    result = {}
    for direction, factor in (("dim", .88), ("bright", 1.12)):
        x = a.copy()
        L = sw.L0 * factor
        result[direction+"0"] = history.temperature(x.mean(), L)
        count = 0
        for j, draw in enumerate(schedule, 1):
            _, eligible = replace(x, L, "closed", draw)
            if eligible:
                assert count == j - 1
                count += 1
            if j in (1, 2, 9):
                result[direction+str(j)] = history.temperature(x.mean(), L)
        result[direction+"_completed"] = count
        result[direction+"_end"] = history.digest(x)
    return result


def family(rows):
    cycles, jumps = [], []
    saved = {}
    for row in rows:
        mode = row["signal"]
        seed = row["seed"]
        saved[mode] = []
        end, _ = history.recover(row, final_cycle=saved[mode])
        assert len(saved[mode]) == 30 and np.array_equal(end, saved[mode][-1])
    for phase in range(1, 31):
        follow = draws(seed, phase, 60, 60221)
        step = draws(seed, phase, 9, 60222)
        for mode, tests in SOURCES.items():
            a = saved[mode][phase-1]
            record = dict(seed=seed, phase=phase, evolution=mode, start=history.digest(a),
                          mean=a.mean(), sd=a.std())
            for test in tests:
                cycles.append(dict(**record, **continuation(a, phase, test, follow)))
            if mode != "thermal":
                jumps.append(dict(**record, **steps(a, step)))
    return cycles, jumps


def output(args, data, name):
    f = args.out / (name + ".csv.gz")
    raw = pd.DataFrame(data).to_csv(index=False, float_format="%.12g",
                                    lineterminator="\n").encode()
    if args.write:
        with f.open("xb") as stream:
            stream.write(compress(raw, mtime=0))
    check_csv_bytes(f, raw)
    print(name, len(data), "rows.", sha256(raw).hexdigest())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=archive.PROJECT)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    archive.args = args
    h = archive.experiment("temperature/data/histories.csv")
    h = h[h.series.eq("sine") & h.signal.isin(SOURCES)]
    assert len(h) == 300 and h.strict.eq(1).all() and h.amplitude.eq(.36).all()
    assert h.groupby("seed").signal.nunique().eq(3).all()
    assert set(h.seed) == set(range(12001, 12101))
    jobs = [d.to_dict("records") for _, d in h.groupby("seed")]
    cycles, jumps = [], []
    with TemporaryDirectory() as work:
        (Path(work) / "switch.py").write_bytes(archive.blob("src/daisyworld/switch.py").read())
        with ProcessPoolExecutor(args.workers, initializer=start, initargs=(work,)) as pool:
            for n, (c, j) in enumerate(pool.map(family, jobs), 1):
                cycles.extend(c)
                jumps.extend(j)
                if n % 10 == 0:
                    print(n, "of 100 families", flush=True)
    output(args, cycles, "feedback_cycles")
    output(args, jumps, "feedback_steps")


if __name__ == "__main__":
    main()
