"""Compare exposed populations on the same challenges. Does the ranking reverse?"""
import argparse
import csv
from itertools import combinations
from pathlib import Path
from statistics import median

P = (20, 30, 60)
A = (.36, .63)
SEEDS = set(range(7, 107))


def table(path, keys):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keyed = {tuple(float(row[k]) for k in keys): row for row in rows}
    assert len(keyed) == len(rows)
    return keyed


def read(folder):
    h = table(folder/"histories.csv", ("amplitude", "exposure", "seed"))
    t = table(folder/"challenges.csv", ("amplitude", "exposure", "seed", "matched", "test"))
    assert set(h) == {(a, p, s) for a in A for p in P for s in SEEDS}
    assert set(t) == {(*k, m, q) for k, v in h.items() if v["prepared"] == "1"
                      for m in (1, 0) for q in P}
    assert all(v["steps"] == "1380" or v["prepared"] == "0" for v in h.values())
    assert all((v["count"] == "480") == bool(v["error"] and v["last"]) for v in t.values())
    return h, t


def complete(t, a, p, m):
    return {s for s in SEEDS if all(t.get((a,p,s,m,q),{}).get("count")=="480" for q in P)}


def med(values):
    return round(median(values), 6) if values else ""


def summarize(folder):
    h, t = read(folder)
    summary = []
    for a in A:
        for p in P:
            arms = [h[a,p,s] for s in SEEDS if h[a,p,s]["steps"] == "1380"]
            prep = [r for r in arms if r["prepared"]=="1"]
            print("Exposure", a, p, "completed", len(arms), "split", sum(int(x["split"]) for x in arms),
                  "prepared", len(prep), "matched and original completed",
                  len(complete(t,a,p,1)), len(complete(t,a,p,0)))
        for m, column in ((1,"error"), (0,"error"), (1,"last")):
            sets = {p: complete(t,a,p,m) for p in P}
            common = set.intersection(*sets.values())
            def error(p,q,s):
                return float(t[a,p,s,m,q][column])
            print("Amplitude",a,"matched",m,column,"complete histories on all three", len(common))
            for p in (P if common else ()):
                sd = med([float(h[a,p,s]["adjusted_sd"]) for s in common])
                values = [med([error(p,q,s) for s in common]) for q in P]
                wins = [sum(error(p,q,s) < min(error(alt,q,s) for alt in P if alt!=p)
                            for s in common) for q in P]
                print("   ",p,"adjusted sd",sd,"median errors",values,"wins by test",wins)
            for p,q in combinations(P, 2):
                for label,seeds in (("all",common), ("pair",sets[p]&sets[q])):
                    x = [error(q,p,s)-error(p,p,s) for s in sorted(seeds)]
                    y = [error(p,q,s)-error(q,q,s) for s in sorted(seeds)]
                    joint = [(u+v)/2 for u,v in zip(x,y)]
                    z = dict(amplitude=a,matched=m,window=column,subset=label,
                             short=p,long=q,n=len(seeds),short_gain=med(x),long_gain=med(y),
                             short_wins=sum(u>0 for u in x),long_wins=sum(v>0 for v in y),
                             both=sum(u>0 and v>0 for u,v in zip(x,y)),mean_gain=med(joint))
                    summary.append(z)
                    if seeds and (label=="all" or seeds!=common):
                        print("  ",label,p,q,"n",len(seeds),"paired advantages",med(x),med(y),
                              "both",z["both"],"median of averages",med(joint))
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the paired tests.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = summarize(args.folder)
    if args.out:
        with args.out.open("x") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
