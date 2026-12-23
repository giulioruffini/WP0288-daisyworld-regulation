"""Replay the histories with a narrow range of founder shades. Withdraw and restore light variation."""
import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import exposure_inputs as inputs

HERE = Path(__file__).resolve().parent
N, D, PERIOD = 8000, 800, 30
S, SIG, K, Q, TOPT = 917., 5.67e-8, .003265, 20., 295.5
L0, AMP, MUT, LENGTH = 1.26, .63, .008, 3600


def gray_albedo(mean):
    """Reflectivity that gives the growth optimum at the specified mean light."""
    return float(1 - TOPT**4 * SIG / (S * mean))


OPT = gray_albedo(L0)
RECORD = (0, 1, 3, 5, 10, 20, 30, 60, 120, 240, 450, 600, 900, 1200, 1500,
          1800, 2100, 2400, 2700, 3000, 3300, 3600)
ARMS = ("constant", "seasonal", "weather", "no_mutation", "two_shades")


def distribution(a, bins=30):
    """Match the original histogram, edge handling and strict valley criterion."""
    counts = np.histogram(a, bins=bins, range=(0., 1.))[0].astype(float)
    smooth = np.convolve(np.pad(counts, 1, mode="edge"), [.25, .5, .25], "valid")
    peaks = np.nonzero((smooth > np.r_[-np.inf, smooth[:-1]]) &
                       (smooth >= np.r_[smooth[1:], -np.inf]) &
                       (smooth > .05 * smooth.max()))[0]
    depth = 0.
    if len(peaks) >= 2:
        i, j = sorted(sorted(peaks, key=lambda a: smooth[a])[-2:])
        depth = 1 - min(smooth[i:j+1]) / min(smooth[i], smooth[j])
    return float(depth), float((np.argmax(smooth)+.5)/bins)


def snapshot(a, gen, labels=None, *, reference=OPT):
    b, mode = distribution(a)
    mu = float(a.mean())
    gray = float(np.mean(abs(a-reference) <= .1))
    row = dict(generation=gen, mean=mu, sd=float(a.std()), score=b, mode=mode,
               central=gray, dark=float(np.mean(a<.35)), light=float(np.mean(a>=.65)),
               split=int(b>.35), returned=int(b<=.35 and abs(mu-reference)<=.02 and gray>=.70))
    if labels is not None:
        row["initial_light_descendants"] = float(labels.mean())
    return row


def weather(draws, last):
    out = np.zeros(len(draws))
    scale = .03 * np.sqrt(2. / 15.)
    for j in range(len(draws)):
        if j==0 and last is None:
            continue
        x = last if j==0 else out[j-1]
        out[j] = x - (1. / 15.)*x + scale*draws[j]
    return out


def update(a, level, rng, mutate, labels=None, *, offset=Q, clamp=False, observations=None):
    albedo = a.mean()
    radiative = OPT if clamp else albedo
    temp = (S*level*(1-radiative)/SIG)**.25
    local = temp + offset*(albedo-a)
    w = np.maximum(0., 1-K*(local-TOPT)**2)
    total = w.sum()
    if total < 1e-9:
        return None
    if observations is not None:
        observations.append((albedo, temp, total/N))
    deaths = rng.choice(N, D, replace=False)
    parents = rng.choice(N, D, p=w/total)
    noise = rng.normal(0, MUT, D)
    if labels is not None:
        labels[deaths] = labels[parents]
    a[deaths] = np.clip(a[parents]+noise, 0, 1) if mutate else a[parents]
    return temp


def start(seed, name, identical=False, observations=None, season_scores=None, observe=None,
          *, mean=L0, amplitude=AMP):
    rng = np.random.default_rng(seed)
    gray = gray_albedo(mean)
    a = np.clip(inputs.initial_shades(rng, gray, N), 0, 1)
    if identical:
        a.fill(gray)
    t = np.arange(46*PERIOD)
    delay = (14 if name=="late" else 0)*PERIOD
    strength = amplitude*np.clip((t-delay)/(28*PERIOD-delay), 0, 1)
    err = weather(rng.normal(0, 1, len(t)), None)
    wave = inputs.sine() if PERIOD == 30 else np.sin(2*np.pi*t/PERIOD)
    levels = (mean + strength*wave)*(1+err)
    if 7 <= seed < 107 and len(t) == inputs.STEPS and D == inputs.D and N == inputs.N:
        rng = inputs.Mutations(rng, seed)
    temps = np.empty(len(t))
    records = []
    for j, level in enumerate(levels):
        if observe is not None:
            observe(j, a)
        if j % PERIOD == 0:
            records.append(np.histogram(a, bins=100, range=(0, 1))[0])
        value = update(a, level, rng, True, observations=observations)
        if value is None:
            return None, levels, err, None, records, j
        temps[j] = value
        if season_scores is not None and (j+1)%PERIOD==0:
            season_scores.append(distribution(a)[0])
    records.append(np.histogram(a, bins=100, range=(0, 1))[0])
    return a, levels, err, temps, records, len(t)


def advance(a0, light, rng, arm, ident, *, reference=OPT):
    a = a0.copy()
    labels = a >= .5
    if arm == "two_shades":
        a = np.where(labels, a[labels].mean(), a[~labels].mean())
        assert abs(a.mean()-a0.mean()) < 1e-12
    mutate = arm not in ("no_mutation", "two_shades")
    trace, hist = [], []
    def observe(j):
        trace.append(snapshot(a, j, labels, reference=reference))
        if j % PERIOD == 0:
            hist.append(np.histogram(a, bins=100, range=(0, 1))[0])
    observe(0)
    steps = 0
    for j, level in enumerate(light, 1):
        if update(a, level, rng, mutate, labels) is None:
            break
        steps = j
        if j in RECORD or j%PERIOD==0:
            observe(j)
    result = dict(**ident, arm=arm, steps=steps, complete=int(steps==len(light)))
    if result["complete"]:
        last = trace[-1]
        assert last["generation"] == len(light)
        result.update(last)
        result.update(score20=distribution(a,20)[0], score40=distribution(a,40)[0],
                      score60=distribution(a,60)[0], q05=float(np.quantile(a,.05)),
                      q95=float(np.quantile(a,.95)))
        ending = [r for r in trace if r["generation"]>len(light)-600 and r["generation"]%30==0]
        result.update(last600_returned=float(np.mean([r["returned"] for r in ending])),
                      last600_split=float(np.mean([r["split"] for r in ending])))
        for field in ("returned","split"):
            sample = [r for r in trace if r["generation"]%30==0]
            sustained = next((r["generation"] for r in reversed(sample) if not r[field]), -30)+30
            result["since_"+field] = sustained if sustained<=len(light) else None
    return (a if result["complete"] else None), result, trace, hist


def illustrative_history(seed, *, mean, swing):
    """The auxiliary illustration follows one population outside the main paired experiment."""
    a, levels, _, _, initial, stop = start(
        seed, "gradual", identical=True, mean=mean, amplitude=mean*swing)
    if a is None:
        raise ValueError(f"No parent at exposure update {stop} for seed {seed}")
    records = [initial]
    for arm, light, stream in (("constant", np.full(LENGTH, mean), 202),
                               ("restore", levels, 203)):
        rng = np.random.default_rng([288, seed, stream])
        a, result, _, hist = advance(a, light, rng, arm, {}, reference=gray_albedo(mean))
        if a is None:
            raise ValueError(f"No parent at {arm} update {result['steps']} for seed {seed}")
        records.append(hist)
    return tuple(np.asarray(hist, dtype=np.uint16) for hist in records)


def trial(job):
    seed, history = int(job["seed"]), job["history"]
    ident = dict(seed=seed, history=history)
    a, levels, err, temp, initial, stop = start(seed, history, job.get("identical", False))
    assert (a is not None)==bool(int(job["established"])), (seed,history)
    expected = hashlib.sha256(a.astype("<f8").tobytes()).hexdigest() if a is not None else ""
    assert expected==job["assembly_sha"], (seed, history, expected)
    status = dict(**ident, established=int(a is not None), steps=stop, sha256=expected)
    results, details, arrays = [], [], {}
    if a is None:
        return status, results, details, arrays
    assert distribution(a)[0]>.35
    key = f"{history}_{seed}_"
    arrays[key+"initial"] = np.asarray(initial,dtype=np.uint16)
    arrays[key+"T"] = temp[-540:]
    arrays[key+"L"] = levels[-540:]
    arrays[key+"population"] = a
    we = weather(np.random.default_rng([288, seed, 201]).standard_normal(LENGTH),err[-1])
    forcing = dict(seasonal=(L0+AMP*np.sin(2*np.pi*np.arange(LENGTH)/PERIOD))*(1+we),
                   weather=L0*(1+we))
    baseline = np.full(LENGTH, L0)
    def run(x, sequence, arm, stage):
        rng = np.random.default_rng([288,seed,stage])
        state, res, trace, hist = advance(x, sequence, rng, arm, ident)
        results.append(res)
        details.extend(dict(**ident,arm=arm,**row) for row in trace)
        if arm in ("constant","seasonal","restore","abrupt"):
            arrays[key+arm] = np.array(hist,dtype=np.uint16)
        return state
    for arm in ARMS:
        state = run(a,forcing.get(arm,baseline),arm,202)
        if arm=="constant" and state is not None:
            run(state,levels,"restore",203)
            run(state,levels[-540:],"abrupt",203)
    return status, results, details, arrays


def write_csv(path, rows):
    with path.open("w") as f:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    with (HERE/"inputs/assembly.csv").open() as f:
        jobs = list(csv.DictReader(f))[:args.limit]
    args.out.mkdir(exist_ok=False, parents=True)
    states, outcomes, traces, save = [], [], [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i,(status,results,records,arrays) in enumerate(pool.map(trial,jobs),1):
            states.append(status)
            outcomes.extend(results)
            traces.extend(records)
            save.update(arrays)
            if i%20==0 or i<=2:
                print(i, "starts", len(outcomes),"tests",flush=True)
                write_csv(args.out/"outcomes.csv",outcomes)
    write_csv(args.out/"outcomes.csv",outcomes)
    write_csv(args.out/"status.csv",states)
    write_csv(args.out/"trace.csv",traces)
    np.savez_compressed(args.out/"trajectories.npz",**save)
    print("verified",len(states),"starts",len(outcomes),"trials",flush=True)


if __name__=="__main__":
    main()
