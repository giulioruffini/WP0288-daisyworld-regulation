"""Reproduce the physics, survival, information and decoder summaries."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import csv

import numpy as np

from binary import BAND, BLOCK, HIGH, LOW, classes, load_csv, temperature
from coding import check_code, decode_kelvin, encode_word, exact_lz78_bits, recover_word
from growth import evaluate as evaluate_growth
from response import evaluate
from switch import (AMP, HERE, K, L0, N, OPT, PERIOD, Q, S, SIG, TOPT, weather,
                    write_csv)

HISTORIES = ("gradual", "late")
MEASURES = (1., None, .5, 2., 5.)


def quantiles(x):
    return [float(v) for v in np.quantile(x,[0,.25,.5,.75,1])]


def ci(x, seed):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(len(x), size=(20000,len(x)))].mean(axis=1)
    return [float(x.mean()), *map(float,np.quantile(means,[.025,.975]))]


def physics():
    # Draw every input even when the population died before the final 18 seasons.
    limits = []
    histories = {}
    t = np.arange(46*PERIOD)
    lo, hi = TOPT - 1/np.sqrt(K) - Q, TOPT + 1/np.sqrt(K) + Q
    for seed in range(7,107):
        rng = np.random.default_rng(seed)
        rng.normal(OPT,.02,N)
        eta = weather(rng.normal(0,1,len(t)), None)
        L = ((L0+AMP*np.sin(2*np.pi*t/PERIOD))*(1+eta))[-540:]
        histories[seed] = L
        lower = 1-SIG*hi**4/(S*L.max())
        upper = 1-SIG*lo**4/(S*L.min())
        assert lower>upper
        limits.append((L.max()/L.min(),upper,lower,lower-upper))
    ratio, ceiling, floor, gap = np.array(limits).T
    return dict(reference=OPT, band=BAND, light_ratio_bound=(hi/lo)**4,
                light_ratio_range=quantiles(ratio), max_dim=ceiling.max(),
                min_bright=floor.min(), minimum_displacement=gap.min(),
                reference_temperatures=[temperature(OPT,L) for L in (LOW,HIGH)]), histories


def measure(t, width):
    y = classes(t) if width is None else np.floor(t/width).astype(int)
    n = 3 if width is None else int(np.ceil(512/width))
    assert min(y)>=0 and max(y)<n
    p = np.bincount(y)
    p = p[p>0]/len(y)
    h = -np.dot(p, np.log2(p))
    length = exact_lz78_bits(y,n)[0]
    return h, length


def contrast(seed, history, episode, ref, temp, grid):
    h0, c0 = measure(ref,grid)
    h, c = measure(temp,grid)
    rmse = lambda y: np.sqrt(np.mean((y-TOPT)**2))
    hits = lambda y: np.mean(classes(y)==1)
    return dict(seed=seed, history=history, episode=episode,
                grid="classes" if grid is None else f"{grid:g}K",
                fixed_H=h0, living_H=h, gap_H=h0-h,
                fixed_bits=c0, living_bits=c, gap_bits=c0-c,
                fixed_rms=rmse(ref), living_rms=rmse(temp),
                fixed_hit=hits(ref), living_hit=hits(temp))


def information(data, histories, out):
    rows = []
    seen = set()
    with np.load(data/"trajectories.npz") as seasonal, np.load(data/"binary.npz") as binary:
        for record in load_csv(data/"binary.csv"):
            if not int(record["complete"]):
                continue
            h, s = record["history"], int(record["seed"])
            key=f"{h}_{s}_"
            T, A, b = [binary[key+k] for k in ("T","A","bits")]
            b = b.astype(int)
            level = np.where(b==1, HIGH, LOW)
            np.testing.assert_allclose(T,temperature(A,level[:,None]),rtol=0,atol=2e-13)
            errors=int(np.sum(decode_kelvin(np.floor(T[:,0]).astype(int))!=b))
            assert errors==int(record.get("kelvin_errors",0))
            if record["cohort"]!="original":
                continue
            seen.add(b.tobytes())
            np.testing.assert_array_equal(A[:,-1]>OPT,b)
            assert np.all(classes(T[:,-1])==1)
            y = np.floor(T[:,-1]).astype(int)
            code = encode_word(b,y)
            assert len(code)==int(record["stream_bits"]) and recover_word(code,y)==list(b)
            L, seasonal_t = seasonal[key+"L"], seasonal[key+"T"]
            np.testing.assert_allclose(histories[s],L,rtol=0,atol=1e-12)
            fixed = temperature(OPT,L)
            for grid in MEASURES:
                rows.append(contrast(s,h,"seasonal",fixed,seasonal_t,grid))
            for grid in MEASURES[:2]:
                rows.append(contrast(s,h,"endpoint",temperature(OPT,level),T[:,-1],grid))
                rows.append(contrast(s,h,"all",np.repeat(temperature(OPT,level),BLOCK),
                                     T.flatten(),grid))
    assert (len(seen),len(rows)) in ((82,113*9),(84,108*9))
    write_csv(out/"information.csv",rows)
    summary = {}
    for h in HISTORIES:
        for episode,grid in dict.fromkeys((r["episode"],r["grid"]) for r in rows):
            x=[r for r in rows if (r["history"],r["episode"],r["grid"])==(h,episode,grid)]
            result = {k:float(np.mean([r[k] for r in x])) for k in x[0] if k.startswith(
                ("fixed_","living_"))}
            for k in ("gap_H","gap_bits"):
                values = np.array([r[k] for r in x])
                result[k] = ci(values,28800+len(x))
                result[k+"_positive"] = int((values>0).sum())
            summary[f"{h}_{episode}_{grid}"]=result
    return summary


def assembly(data):
    status=load_csv(data/"status.csv")
    assert len(status)==200
    entries={(int(r["seed"]),r["history"]):int(r["established"]) for r in status}
    pairs=[tuple(entries[s,h] for h in HISTORIES) for s in range(7,107)]
    counts=Counter(pairs)
    assert counts in (Counter({(1,1):31,(1,0):49,(0,1):2,(0,0):18}),
                      Counter({(1,1):24,(1,0):59,(0,1):1,(0,0):16}))
    return dict(pairs={str(k):v for k,v in counts.items()},
                difference=ci([a-b for a,b in pairs],28801))


def interventions(data):
    trials=load_csv(data/"outcomes.csv")
    assert len(trials) in (791,756)
    result={}
    for arm in dict.fromkeys(r["arm"] for r in trials):
        all_rows=[r for r in trials if r["arm"]==arm]
        complete=[r for r in all_rows if int(r["complete"])]
        lost=[int(r["steps"]) for r in all_rows if not int(r["complete"])]
        assert len(all_rows)*7==len(trials)
        a=dict(n=len(all_rows),completed=len(complete),
               by_history=[sum(r["history"]==h for r in complete) for h in HISTORIES],
               gray=sum(int(r["returned"]) for r in complete),
               split=sum(int(r["split"]) for r in complete))
        if lost:
            a["lost_after"]=quantiles(lost)
        for k in ("mean","sd","central","mode","since_returned","since_split",
                  "last600_returned","last600_split","initial_light_descendants"):
            values=[float(r[k]) for r in complete if r[k]]
            if values:
                a[k]=quantiles(values)
        a["sensitivity"]=[sum(float(r[k])>.35 for r in complete)
                          for k in ("score20","score","score40","score60")]
        result[arm]=a
    with gzip.open(data/"trace.csv.gz","rt") as f:
        early=[r for r in csv.DictReader(f) if r["arm"]=="constant" and r["generation"]=="3"]
    assert len(early)*7==len(trials)
    result["near_mean_at_three"]=sum(abs(float(r["mean"])-OPT)<=.02 for r in early)
    return result


def challenge(data):
    trials=load_csv(data/"binary.csv")
    original=[r for r in trials if r["cohort"]=="original"]
    extra=[r for r in trials if r["cohort"]=="validation"]
    assert (len(original),len(extra)) in ((113,120),(108,0))
    totals={k:sum(int(r[k]) for r in original) for k in (
        "initial_hits","hits","end","switches","responding","light_increases",
        "immediate_bright","stream_bits","group295_dim","group295_bright",
        "two_means_hits","two_means_end","narrow_hits","narrow_end",
        "narrow_switch_end","no_mutation_end","no_mutation_hits")}
    for h in HISTORIES:
        ratios=[float(r["weights"])/float(r["delta_A"]) for r in original if r["history"]==h]
        totals[h+"_share"]=ci(ratios,28802+len(ratios))
    if extra:
        totals["validation"]={h:sum(int(r["complete"]) for r in extra if r["history"]==h)
                              for h in (*HISTORIES,"standard")}
    else:
        for field in ("class_errors","kelvin_errors"):
            totals[field]=sum(int(r[field]) for r in original)
    return totals


def rechallenge(data,out):
    tests=load_csv(data/"rechallenge.csv")
    keys=("arm","matched","generation")
    rows=[]
    for group in dict.fromkeys(tuple(r[k] for k in keys) for r in tests):
        x=[r for r in tests if tuple(r[k] for k in keys)==group]
        assert len(x) in (108,113)
        rows.append(dict(**dict(zip(keys,group)),
                         **{k:sum(int(r[k]) for r in x) for k in
                            ("one_season","complete","split","returned")},
                         survived_with_split=sum(int(r["split"])*int(r["complete"]) for r in x),
                         median_sd=float(np.median([float(r["sd"]) for r in x])),
                         median_factor=float(np.median([float(r["factor"]) for r in x]))))
    write_csv(out/"rechallenge_summary.csv",rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--data",type=Path,default=HERE/"data")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    check_code()
    bounds,histories=physics()
    summary=dict(physical=bounds,assembly=assembly(args.data),
                 interventions=interventions(args.data),challenge=challenge(args.data),
                 information=information(args.data,histories,args.out))
    rechallenge(args.data,args.out)
    if summary["interventions"]["constant"]["n"]==108:
        evaluate(args.data,args.out/"response.csv")
        evaluate_growth(args.data,args.out)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    for section in ("assembly","challenge","physical"):
        print(section,summary[section])
    for h in HISTORIES:
        print(h,summary["information"][h+"_seasonal_1K"])


if __name__=="__main__":
    main()
