"""Vary the two uses of mean albedo in growth independently."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "controls"))
from replay import LAST, SEEDS, STEPS, digest, run, starting, sw
from coupled import rule

# The keys keep the names of the three archived conditions.
# Each value gives the reference used in the planetary and patch terms.
REFERENCES = {
    "closed": ("current", "current"),
    "gray": ("gray", "current"),
    "thermal": ("current", "gray"),
    "separate": ("gray", "gray"),
}
FRESH = range(12001, 12101)


def thermal(a, level, rng, mutate):
    """Use actual temperature with a local offset relative to the founding gray."""
    temp = (sw.S * level * (1 - a.mean()) / sw.SIG) ** .25
    local = temp + sw.Q * (sw.OPT - a)
    weights = np.maximum(0., 1 - sw.K * (local - sw.TOPT) ** 2)
    total = weights.sum()
    if total < 1.e-9:
        return None
    deaths = rng.choice(sw.N, sw.D, replace=False)
    parents = rng.choice(sw.N, sw.D, p=weights / total)
    increments = rng.normal(0, sw.MUT, sw.D)
    a[deaths] = np.clip(a[parents] + increments, 0, 1) if mutate else a[parents]
    return temp


def trial(job):
    series, seed, amplitude, kind = job
    a, levels, rng = starting(seed, "gradual", amplitude=amplitude,
                              noisy=series != "sine", standard_draws=True)
    update = thermal if kind == "thermal" else rule(kind)
    begin = STEPS - LAST
    temps = np.empty(STEPS)
    missed = np.zeros(STEPS, bool)
    peaks = np.empty(LAST + 1, bool)
    for t, light in enumerate(levels):
        if t >= begin:
            peaks[t - begin] = sw.distribution(a)[0] > .35
        temp = update(a, light, rng, True)
        if temp is None:
            missed[t] = True
            temp = (sw.S * light * (1 - a.mean()) / sw.SIG) ** .25
        temps[t] = temp
    peaks[-1] = sw.distribution(a)[0] > .35
    fixed = (sw.S * levels[-LAST:] * (1 - sw.OPT) / sw.SIG) ** .25

    def rms(x):
        return float(np.mean((x - sw.TOPT)**2)**.5)

    first = np.flatnonzero(missed)
    planetary, patch = REFERENCES[kind]
    return [dict(series=series, seed=seed, amplitude=amplitude, signal=kind,
                 planetary=planetary, patch=patch, strict=int(not missed.any()),
                 first_miss=int(first[0]) if first.size else STEPS,
                 missed=int(missed.sum()), tail_missed=int(missed[begin:].sum()),
                 rms=rms(temps[begin:]), fixed_rms=rms(fixed), split=int(peaks[-1]),
                 split_checks=int(peaks.sum()), sd=float(a.std()), mean=float(a.mean()),
                 light_sha256=digest(levels), sha256=digest(a),
                 draws_sha256=digest(rng.random(8)))]


def jobs():
    # The independent sinusoid and its noisy counterpart precede the archive replay.
    for series in ("sine", "fresh", "original"):
        seeds = SEEDS if series == "original" else FRESH
        amps = (.36, .504, .63) if series == "original" else (.36,)
        for amp in amps:
            for seed in seeds:
                for kind in REFERENCES:
                    yield series, seed, amp, kind


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--series", choices=("sine", "fresh", "original"))
    args = parser.parse_args()
    batch = [job for job in jobs() if args.series is None or job[0] == args.series]
    run(trial, batch, args.out, args.workers, 100)
