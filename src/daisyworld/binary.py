"""Independent replay of the archived binary light tests, including ancestry.

Uses a single demographic kernel for all seasonal and binary experiments.
All inputs are local. Decoders are checked on both the original and additional
cohorts. No new random words are drawn on replay.
"""
import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from coding import check_code, decode_kelvin, encode_word, recover_word
from switch import (AMP, HERE, K, L0, N, OPT, Q, S, SIG, TOPT, start, update,
                    weather, write_csv)

M, BLOCK, LOW, HIGH = 256, 10, 1.08, 1.44
BAND = .5 / np.sqrt(K)
ARMS = ("inherited", "no_mutation", "two_means", "narrow")


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def words(filename):
    return {int(r["seed"]): np.unpackbits(np.frombuffer(
        bytes.fromhex(r["hexadecimal"]), dtype=np.uint8)).astype(int)
        for r in load_csv(HERE/"inputs"/filename)}


def temperature(a, light):
    return (S*light*(1-a)/SIG)**.25


def classes(t):
    return np.where(t < TOPT-BAND, 0, np.where(t > TOPT+BAND, 2, 1))


def initial(seed, history):
    if history != "standard":
        return start(seed, history)[0]
    # The 60-step validation history has 14 seasons of growth and 18 at full amplitude.
    rng = np.random.default_rng(seed)
    a = np.clip(rng.normal(OPT, .02, N), 0, 1)
    t = np.arange(32*60)
    strength = AMP*np.minimum(1.,t/(14*60))
    eta = weather(rng.normal(0, 1, len(t)), None)
    levels = (L0 + strength*np.sin(2*np.pi*t/60))*(1+eta)
    for level in levels:
        if update(a, level, rng, True) is None:
            return None
    return a


def enter(pop, seed):
    a = pop.copy()
    rng = np.random.default_rng([20261216, seed, 1])
    for _ in range(BLOCK):
        if update(a, L0, rng, True) is None:
            raise RuntimeError("Loss at transition")
    return a


def decode(sequence, first_bit):
    b = [int(first_bit)]
    for y in sequence[1:]:
        b.append(b[-1] if y == 1 else int(y == 2))
    return np.asarray(b)


def measured(x, seed, bits, arm, ancestry=False):
    a = x.copy()
    labels = a >= .5
    if arm == "two_means":
        a = np.where(labels, a[labels].mean(), a[~labels].mean())
    elif arm == "narrow":
        a = a.mean() + (a-a.mean())*(.02/a.std())
    assert abs(x.mean()-a.mean()) < 1e-12 and a.min()>=0 and a.max()<=1
    light = np.repeat(np.where(bits==1, HIGH, LOW), BLOCK)
    rng = np.random.default_rng([20261216, seed, 2])
    A = np.empty(M*BLOCK)
    T = np.empty_like(A)
    readings = []
    for j, level in enumerate(light):
        A[j] = a.mean()
        if ancestry and j%BLOCK in (0, BLOCK-1):
            assert 0<labels.sum()<N
            readings.append((labels.mean(), a[~labels].mean(), a[labels].mean()))
        value = update(a, level, rng, arm in ("inherited","narrow"),
                       labels if ancestry else None)
        if value is None:
            raise RuntimeError(f"Unexpected loss in {seed} {arm} after {j} steps")
        T[j] = value
    return A.reshape(M, BLOCK), T.reshape(M, BLOCK), readings


def lineage(A, readings, bits):
    p, dark, light = np.array(readings).reshape(M, 2, 3).transpose(2, 0, 1)
    difference = lambda y: y[:, 1]-y[:, 0]
    center = lambda y: y.mean(axis=1)
    composition = (center(light)-center(dark))*difference(p)
    within = (1-center(p))*difference(dark)+center(p)*difference(light)
    change = difference(A[:, [0,-1]])
    np.testing.assert_allclose(change, composition+within, rtol=0, atol=3e-15)
    switch = np.r_[False, bits[1:]!=bits[:-1]]
    direction = np.where(bits, 1, -1)
    signed = lambda y: float(np.mean((direction*y)[switch]))
    return dict(switches=int(switch.sum()), delta_A=signed(change),
                weights=signed(composition), within=signed(within),
                responding=int(np.sum((direction*change>0)&switch)),
                light_increases=int(np.sum((direction*difference(p)>0)&switch)))


def trial(job):
    reference, bits, a = job
    seed, history = int(reference["seed"]), reference["history"]
    primary = a is not None
    gray = reference.get("founder")=="identical"
    original = primary and not gray
    result = dict(seed=seed, history=history, cohort="original" if primary else "validation")
    if not primary:
        a = initial(seed, history)
        assert int(a is not None) == int(reference["assembly"])
        if a is None:
            return dict(**result, complete=0), {}
    x = enter(a, seed)
    if primary:
        if original:
            assert hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()==reference["sha"]
        result["immediate_bright"] = int(np.maximum(
            0, 1-K*(temperature(a.mean(), HIGH)+Q*(a.mean()-a)-TOPT)**2).sum()>=1.e-9)
    arrays = {}
    key = f"{history}_{seed}_"
    arrays[key+"bits"] = bits.astype(np.uint8)
    for arm in (ARMS if primary else ARMS[:1]):
        A, T, readings = measured(x, seed, bits, arm, primary and arm=="inherited")
        ternary = classes(T)
        hit = ternary == 1
        switch = np.r_[False,bits[1:]!=bits[:-1]]
        suffix = "" if arm=="inherited" else arm+"_"
        result.update({suffix+"hits":int(hit.sum()),suffix+"end":int(hit[:,-1].sum()),
                       suffix+"switch_end":int(hit[switch,-1].sum())})
        if original:
            for k in ("hits", "end"):
                assert result[suffix+k]==int(reference[suffix+k])
        if arm != "inherited":
            continue
        if not primary:
            assert int(ternary.size)>0 and int(hit.sum())==int(reference["hits_all"])
            assert int(hit[:,-1].sum())==int(reference["in_band"])
        arrays[key+"A"] = A
        arrays[key+"T"] = T
        if primary:
            effect = lineage(A, readings, bits)
            if original:
                for k in ("weights","within","delta_A","switches","light_increases"):
                    assert abs(float(reference[k])-effect[k])<1e-11
            result.update(effect)
            assert np.array_equal(A[:,-1]>OPT,bits)
            assert hit[:,-1].all()
            assert np.unique(classes(temperature(x.mean(),np.array([LOW,HIGH])))).size == 2
            arrays[key+"lineages"] = np.asarray(readings).reshape(M, 2, 3)
        integer = np.floor(T).astype(int)
        err=int(np.sum(decode(ternary[:,0], bits[0])!=bits))
        kelvin_err=int(np.sum(decode_kelvin(integer[:,0])!=bits))
        if gray:
            result.update(class_errors=err,kelvin_errors=kelvin_err)
        else:
            assert err==0 and kelvin_err==0
        stream = encode_word(bits,integer[:,-1])
        np.testing.assert_array_equal(recover_word(stream,integer[:,-1]), bits)
        if original:
            assert stream==reference["stream"]
        result.update(complete=1, initial_hits=int(hit[:,0].sum()), stream_bits=len(stream),
                      group295_dim=int(np.sum((integer[:,-1]==295)&(bits==0))),
                      group295_bright=int(np.sum((integer[:,-1]==295)&(bits==1))))
    return result, arrays


def jobs(data):
    main = words("words.csv")
    extra = words("validation_words.csv")
    with np.load(data/"trajectories.npz") as archive:
        for r in load_csv(HERE/"inputs/challenge.csv"):
            key = r["history"]+"_"+r["seed"]+"_population"
            yield r, main[int(r["seed"])], archive[key]
    for r in load_csv(HERE/"inputs/validation.csv"):
        yield r, extra[int(r["seed"])], None


def identical_jobs(data):
    main=words("words.csv")
    with np.load(data/"founders.npz") as archive:
        for r in load_csv(data/"founders.csv"):
            s,h=int(r["seed"]),r["arm"]
            if r["founder"]=="identical" and h in ("gradual","late") and int(r["complete"]):
                ref=dict(founder="identical",history=h,seed=s)
                yield ref,main[s],archive[f"identical_{h}_{s}_population"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=HERE/"data")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--identical", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    check_code()
    rows, archive = [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        population_jobs = identical_jobs if args.identical else jobs
        for n, (record, arrays) in enumerate(pool.map(trial, population_jobs(args.data)), 1):
            rows.append(record)
            archive.update(arrays)
            if n%25==0:
                print(n, "histories",flush=True)
    if args.identical:
        assert len(rows)==108 and sum(r["complete"] for r in rows)==108
    else:
        assert len(rows)==233 and sum(r["complete"] for r in rows)==200
    write_csv(args.out/"binary.csv", rows)
    np.savez_compressed(args.out/"binary.npz", **archive)
    print("Completed",sum(r["complete"] for r in rows),"binary records.")


if __name__=="__main__":
    main()
