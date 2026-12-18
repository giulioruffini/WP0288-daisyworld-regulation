"""Compare the time to acquire and lose a response and follow two starting states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import time

import numpy as np
from intact import probe
from residual import (BIN, D, I, L0, N, OPT, RES, V, YEARS, ct,
                      get_start, modes, seeds, snapshot, update, write)
from switch import HERE as CODE

AGES = (0, 1, 2, 3, 5, 10, 20, 30, 45, 60, 90, 120, 144, 180, 270, 360)
AMPS = (150, 360, 200, 225, 250, 260, 270, 280, 290, 300, 310, 320, 340)
GRID = ((0, 0),) + tuple((p, m) for m in AMPS for p in (1, 10))
INTS = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
COPY = ct.CDLL(str(BIN)).residual_copies
COPY.argtypes = RES.argtypes + [I, INTS, V, INTS]
COPY.restype = I
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def trial(a, seed, age):
    """Observe the original distribution. Test a separate prepared copy."""
    end = snapshot(a, age * 10)
    r = probe(a, seed, "copy", age * 10)
    passed = (r.get("error2") is not None and r["error2"] <= .5 * r["error0"])
    return dict(age=age, split=end['split'], gray=end['returned'], mean=end['mean'],
                sd=end['sd'], pol=r['p0'], settled=r['settling'], complete=r['complete'],
                initial=r.get('error0'), after=r.get('error2'), passed=int(passed))


def withdraw(seed):
    """Use exactly the archived batch update and withdrawal stream."""
    with np.load(CODE / "data/gray/trajectories.npz") as z:
        a = z[f"gradual_{seed}_population"]
        ref = z[f"gradual_{seed}_constant"]
    rng = np.random.default_rng([288, seed, 202])
    rows = []
    for j in range(len(ref)):
        if j:
            for _ in range(30):
                assert update(a, L0, rng, True) is not None
        assert np.array_equal(ref[j], np.histogram(a, bins=100, range=(0., 1.))[0])
        rows.append(dict(seed=seed, **trial(a, seed, 3*j)))
    assert rows[-1]["age"] == YEARS//10
    return rows


def exposed(job):
    """Compare two histories at the same light level after complete cycles."""
    seed, entry, p, m = job[:4]
    phase, horizon, weather = job[4:] if len(job)>4 else (0., YEARS, None)
    y, d = (m/1000., 0.) if p == 1 else (0., m/1000.)
    dates = AGES if m in (0, 150, 360) else [30, 360]
    if weather is not None:
        dates = [0, 1, 2, 3, 5, 10, 20, 30, 45, 60, 90, 180, 360]
    if horizon > YEARS:
        dates = [360, 720, 1080, 1440]
    ages = np.array(dates, dtype=np.int32)
    rows = []
    control = ("gray", np.full(N, OPT)) if weather is None else ("weather", weather)
    for kind, founding in (("direct", entry), control):
        a = founding.copy()
        hist = np.zeros((1 + horizon//10, 30))
        s = np.zeros((len(hist), 4))
        profile = np.zeros((10*D, 3))
        record = np.zeros(3)
        copies = np.zeros((len(ages), N))
        missed = np.zeros(len(ages), dtype=np.int32)
        assert COPY(a, seed, y, d, 0., 2*np.pi*phase, horizon, hist, s, profile, record,
                    len(ages), ages, copies, missed) == 0
        assert np.array_equal(a, copies[-1]) and record[0] == missed[-1]
        assert (hist.sum(axis=1) == N).all() and (np.diff(missed) >= 0).all()
        split = modes(hist)
        # Include entry. Keep the binary observations as a string in spreadsheets.
        path = "b" + "".join(str(int(v)) for v in split)
        for t, b, skip in zip(ages, copies, missed):
            out = trial(b, seed, int(t))
            assert abs(out['mean'] - s[t, 0]/N) < 1.e-10
            assert np.array_equal(np.histogram(b, bins=30, range=(0., 1.))[0], hist[t])
            # Compare the histogram criterion at every saved observation.
            assert out["split"] == split[t], (seed, kind, p, m, t, out)
            final = t == horizon//10
            group = {"phase":phase} if weather is not None else {}
            rows.append(dict(seed=seed, kind=kind, period=p, amplitude=m/1000., **group,
                             **out, skipped=int(skip), late=int(record[1]) if final else None,
                             split_history=path if final else None))
    return rows


def main(args):
    out = args.folder
    out.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    keys = sorted(seeds(30))[:args.limit]
    with ProcessPoolExecutor(args.workers) as pool:
        if args.checks_only:
            starts = [get_start((30, seed))[:2] for seed in keys]
            with np.load(CODE / "data/founders.npz") as z:
                controls = {k:z[f"identical_weather_{k}_population"] for k in keys}
                assert all(np.array_equal(a,z[f"identical_gradual_{k}_population"])
                           for k,a in starts)
            for name in ("equal_age", "longer"):
                rows = []
                for p in (1, 10):
                    if name=="equal_age":
                        jobs = [(s,a,p,360,h,YEARS,controls[s])
                                for h in (0., .25, .5, .75) for s,a in starts]
                    else:
                        jobs = [(s,a,p,m,0.,4*YEARS,None)
                                for m in (260, 270) for s,a in starts]
                    rows.extend(r for seq in pool.map(exposed, jobs) for r in seq)
                    print("%.1f" % (time.monotonic()-t0), name, p, len(rows), flush=True)
                write(out, name, rows)
            return
        if not args.rapid_only:
            rows = [r for seq in pool.map(withdraw, keys) for r in seq]
            write(out, 'withdrawal', rows)
            print("%.1f" % (time.monotonic()-t0), "withdrawal", len(rows), flush=True)
        if args.withdraw_only:
            return
        starts = [get_start((30, seed))[:2] for seed in keys]
        with (out / "rapid.csv").open("w") as f:
            writer = None
            for p, m in GRID:
                jobs = [(seed, a, p, m) for seed, a in starts]
                result = [r for seq in pool.map(exposed, jobs) for r in seq]
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=result[0].keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerows(result)
                f.flush()
                print("%.1f" % (time.monotonic()-t0), p, m, len(result), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--limit", type=int, default=83)
    ap.add_argument("--workers", type=int, default=5)
    choice = ap.add_mutually_exclusive_group()
    choice.add_argument("--rapid-only", action="store_true")
    choice.add_argument("--withdraw-only", action="store_true")
    choice.add_argument("--checks-only", action="store_true")
    main(ap.parse_args())
