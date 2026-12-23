"""Check noisy exposures and phase tests from the equations and stored seeds.

This replay uses site ancestry after exposure, a separate phrase counter for LZ78,
and the unrounded temperatures of all three evolving populations and fixed gray.
The independent calculation uses the same exogenous light and mutation inputs.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/daisyworld"))
from exposure_inputs import Mutations, sine

GRAY = 1 - 295.5**4 * 5.67e-8 / (917. * 1.26)
D = 800


def digest(a):
    return sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()


def length(symbols, alphabet):
    """Count complete and partial phrases in a set of tuples."""
    cost = sum(2*n.bit_length()-1 for n in (len(symbols)+1, alphabet))
    phrases = {()}
    current = ()
    for symbol in symbols:
        current += (symbol,)
        if current not in phrases:
            cost += (len(phrases)-1).bit_length() + (alphabet-1).bit_length()
            phrases.add(current)
            current = ()
    if current:
        cost += (len(phrases)-1).bit_length() + (alphabet-1).bit_length()
    return cost


def temp(level, mean):
    return (917. * level * (1.-mean) / 5.67e-8)**0.25


def odds(z, light, response):
    base = z.mean() if response else GRAY
    difference = temp(light,base) + 20.*(base-z) - 295.5
    return (1.-.003265*difference**2).clip(min=0.)


def exposure(seed, noisy):
    rng = np.random.default_rng(seed)
    rng.normal(GRAY,.02,8000)
    innovations = np.r_[rng.standard_normal(1380),
                        np.random.default_rng([288,seed,60223]).standard_normal(30)]
    weather = np.zeros(1410)
    if noisy:
        for i in range(1,len(weather)):
            last = weather[i-1]
            weather[i] = last - (1/15)*last + .03*np.sqrt(2/15)*innovations[i]
    lights = (1.26+.36*np.minimum(np.arange(1410)/840,1.)*np.r_[sine(), sine()[:30]])*(1+weather)
    return lights, Mutations(rng, seed)


def descendant(z, seed, row, levels):
    trial_rng = np.random.default_rng([288, seed, row.phase, 60221])
    ancestry = np.arange(8000)
    readings = []
    assert digest(levels) == row.light_sha256 and digest(z) == row.start_sha256
    for level in levels:
        shade = z[ancestry]
        w = odds(shade, level, row.test == "closed")
        if w.sum() < 1e-9:
            assert not w.any()
            break
        readings.append(temp(level,shade.mean()))
        deaths = trial_rng.choice(8000,D,replace=False)
        parents = trial_rng.choice(8000,D,p=w/w.sum())
        ancestry[deaths] = ancestry[parents]
    assert len(readings) == row.completed_updates and row.end_sha256 == digest(z[ancestry])
    fixed = np.mean((temp(levels,GRAY)-295.5)**2)**.5
    assert abs(fixed-row.gray_rms_K)<1e-8
    if row.completed_updates < 30:
        assert np.isnan(row.rms_K) and not row.success
    else:
        rms = np.mean((np.array(readings)-295.5)**2)**.5
        assert abs(rms-row.rms_K)<1e-8 and row.success == int(rms<fixed)


def verify(args):
    series, seed, audit, data, tests = args
    noisy = series == "fresh"
    lights, rng = exposure(seed,noisy)
    assert audit.light_sha256 == digest(lights[:1380])
    all_shades = {mode: np.full(8000,GRAY) for mode in ("closed","inherited","separate")}
    temps = {m: [] for m in all_shades}
    saved = {m: [] for m in all_shades}
    barren, stop = 0, 1380
    for j, level in enumerate(lights[:1380]):
        vacant = rng.choice(8000,D,replace=False)
        u = rng.uniform(size=D)
        delta = rng.normal(0.,.008,D)
        for mode, z in all_shades.items():
            if mode == "separate" and j >= stop:
                continue
            weights = odds(z, level, mode != "separate")
            if mode == "inherited":
                parent = vacant
                barren += int(weights.sum() < 1e-9)
            else:
                if weights.sum() < 1e-9:
                    assert mode == "separate" and not weights.any()
                    stop = j
                    continue
                probabilities = weights / np.sum(weights)
                cumul = probabilities.cumsum()
                parent = np.searchsorted(cumul/cumul[-1],u,side="right")
            if j >= 840:
                temps[mode].append(temp(level, z.mean()))
            z[vacant] = np.maximum(0.,np.minimum(1.,z[parent]+delta))
            if j >= 1350:
                saved[mode].append(z.copy())
    assert audit.isolated_completed_updates == stop
    assert audit.isolated_complete == int(stop == 1380)
    assert audit.inherited_outside_growth_updates == barren
    assert audit.inherited_sha256 == digest(all_shades["inherited"])
    temps['fixed'] = temp(lights[840:1380],GRAY)
    assert len(data) == 12+4*int(stop == 1380)
    for row in data.itertuples():
        t = np.array(temps[row.arm])
        assert t.size == row.n == 540
        assert abs(row.rms_K - np.mean((t-295.5)**2)**.5)<1e-8
        bins = [math.floor(x/row.bin_K) for x in t]
        assert row.lz78_record_bits == length(bins, math.ceil(512/row.bin_K))
        assert (max(bins)-min(bins)).bit_length() == row.fixed_bits_per_reading
    assert len(tests) == 90 + 60*int(stop==1380)
    for row in tests.itertuples():
        phase = row.phase
        light = (lights[1350+phase:1380+phase] if noisy else
                 1.26+.36*sine()[(phase+np.arange(30))%30])
        descendant(saved[row.evolution][phase-1],seed,row,light)
    return len(data),len(tests)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    p = args.data
    audit = pd.read_csv(p/"interruptions.csv")
    original = pd.read_csv(p/"records.csv")
    coded = pd.concat([original[original.series.isin(['fresh','sine'])],pd.read_csv(p/"interactions.csv")])
    tests = pd.read_csv(p/"after.csv.gz")
    assert not tests.duplicated(["series","seed","phase","evolution","test"]).any()
    assert not coded.duplicated(["series","seed","arm","bin_K"]).any()
    assert set(zip(audit.series,audit.seed)) == {(k,s) for k in ("sine","fresh") for s in range(12001,12101)}
    assert len(audit)==200
    jobs = []
    for r in audit.itertuples(index=False,name=None):
        a = pd.Series(r, index=audit.columns)
        def select(frame):
            return frame[frame.series.eq(a.series) & frame.seed.eq(a.seed)]
        jobs.append((a.series, a.seed, a, select(coded), select(tests)))
    with ProcessPoolExecutor(args.workers) as pool:
        numbers = []
        for i, count in enumerate(pool.map(verify,jobs),1):
            numbers.append(count)
            if i%25 == 0:
                print(f"Verified {i} of 200 histories per condition.",flush=True)
    total = np.sum(numbers,axis=0)
    assert tuple(total) == (len(coded),len(tests))
    print("Verified",total[0],"encoded records and",total[1],"one-cycle trials.")


if __name__ == "__main__":
    main()
