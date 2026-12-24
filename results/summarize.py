"""Recompute the short table of results from individual observations."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
CORE = ROOT / "src" / "daisyworld" / "data"
OUT = Path(__file__).with_name("selected.csv")


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def evolution():
    records = EXP / "regulation/data"
    turns = read(records / "turnover.csv")
    for schedule in ("gradual", "late"):
        group = [r for r in turns if r["history"] == schedule]
        for arm in ("living", "fixed"):
            yield ("Section 3.1", schedule + ", " + arm, "mean RMS error over 18 cycles",
                   len(group), round(mean(float(r[arm + "_rms_K"]) for r in group), 1), "K")

    steps = EXP / "plateaus/data"
    population = [r for r in read(steps / "audit.csv") if r["arm"] == "coupled"]
    for start, label in (("direct","gray founders"), ("grown","steady light"), ("trained","cycles")):
        group = (read(steps / "trained.csv") if start == "trained" else
                 [r for r in population if r["start"] == start])
        for sign in ("dimmer", "brighter"):
            times = [float(r["first_half"]) for r in group if r["sign"] == sign]
            yield ("Table 3", label + ", " + sign, "median time to halve error with mutation",
                   len(times), median(times)/10, "lifetimes")

    for r in read(EXP / "figures/data/polarization_cycles.csv"):
        if r["cycle"] == "46":
            yield ("Figure 4A,B", r["evolution"], "median of the cycle means of polarization",
                   100, round(float(r["pi"]), 2), "index")
    trials = read(records / "feedback_cycles.csv.gz")
    for arm in ("closed","separate"):
        group = [r for r in trials if r["evolution"] == arm and r["test"] == "closed"]
        assert len(group) == 3000
        yield ("Table S2", arm + " during evolution", "first-cycle trials with a missed replacement",
               len({r["seed"] for r in group}), sum(int(r["miss1"]) != 0 for r in group), "starts out of 3000")

    histories = read(EXP / "controls/data/histories.csv")
    for schedule in ("gradual", "late", "full"):
        group = [r for r in histories if r["arm"] == "exposure" and r["history"] == schedule]
        for criterion, limit in (("strict", 0), ("lenient", 10)):
            yield ("Table 4A", schedule, criterion + " failures", len(group),
                   sum(int(r["longest"]) > limit for r in group), "populations")
    for amplitude in ("0.36", "0.63"):
        rows = read(EXP / f"persistence/data/failure_{amplitude}.csv.gz")
        for arm in ("both", "no competition", "no communication"):
            group = [r for r in rows if r["arm"] == arm]
            strict = sum(0 <= int(r["first_miss"]) < 30 for r in group)
            lenient = sum(int(r["longest_gap"]) > 10 for r in group)
            for name, count in (("strict",strict), ("lenient",lenient)):
                yield ("Table 4B", f"{arm}, amplitude {amplitude}", name + " failures",
                       len({r["seed"] for r in group}), count, "starts out of 3000")

    dates = read(records / "deadline_dates.csv")
    for field in ("two", "nine", "peaks"):
        yield ("S4.3", "steady light", "median time to loss, " + field, len(dates),
               median(int(r["withdrawal_" + field]) for r in dates), "lifetimes")

    coding = EXP / "compression/data"
    for r in read(coding / "paired.csv"):
        if float(r["bin_K"]) == 1:
            yield ("S5.7", r["series"] + ", " + r["reference"], "mean paired LZ78 saving at 1 K",
                   int(r["pairs"]), round(float(r["difference_bpr"]), 2), "bits per reading")
    for r in read(coding / "after_summary.csv"):
        if r["series"] == "fresh":
            yield ("S1.4", r["evolution"] + " then " + r["test"], "successful noisy phase trials",
                   int(r["populations"]), int(r["success"]), "starts out of " + r["trials"])


def entries():
    yield from evolution()

    original = read(CORE / "founders.csv")
    repeated = read(EXP / "studies/more_starts/survival.csv")
    for arm, name in [("gradual", "gradual rise"), ("late", "delayed rise")]:
        batch = [r for r in original if r["founder"] == "identical" and r["arm"] == arm]
        other = [r for r in repeated if r["history"] == arm and int(r["seed"]) >= 107]
        for tag, rows in [("original", batch), ("additional", other)]:
            yield ("Table 2" if tag == "original" else "S4.5", name + ", " + tag, "uninterrupted histories",
                   len(rows), sum(int(r["complete"]) for r in rows), "histories")

    for condition, name in [("closed", "living albedo"), ("gray", "fixed gray signal")]:
        rows = [r for r in read(EXP / "controls/data/coupled.csv")
                if r["signal"] == condition and float(r["amplitude"]) == .63]
        yield ("S1.4", name + ", pauses allowed", "median RMS temperature error",
               len(rows), round(median(float(r["rms"]) for r in rows), 1), "K")

    histories = read(EXP / "temperature/data/histories.csv")
    for signal, label in [("thermal", "thermal feedback"), ("separate", "no thermal feedback")]:
        rows = [r for r in histories if r["series"] == "sine" and r["signal"] == signal]
        assert len(rows) == 100 and all(int(r["strict"]) == 1 for r in rows)
        yield ("Figure S1", label + ", 29% cycles", "median RMS temperature error",
               len(rows), round(median(float(r["rms"]) for r in rows), 1), "K")

    records = read(EXP / "disconnection/data/windows.csv")
    trials = read(EXP / "disconnection/data/paired.csv")
    for rule in ("model","own","linked","gray","site","lottery","fixed"):
        table = {(row["seed"],row["light"]):float(row["rms"]) for row in records
                 if row["arm"]==rule and int(row["end"])==4400}
        ids = sorted({seed for seed, _ in table})
        for case in ("constant","step","slow","fast"):
            errors = [((table[i,"down"]**2 + table[i,"up"]**2)/2)**.5 if case=="step"
                      else table[i,case] for i in ids]
            yield ("Table S20",rule + ", " + case,"median late RMS temperature error",
                   len(ids),round(median(errors),1),"K")
        when = [float(t["half_updates"]) for t in trials if t["arm"]==rule]
        if all(x==float("inf") for x in when):
            yield ("Table S20",rule,"pairs that halved the step error",len(ids),0,"pairs")
        else:
            assert len(when)==len(ids)
            yield ("Table S20",rule,"median time to halve the paired step error",len(ids),
                   round(median(when)/10,1),"lifetimes")

    timing = read(EXP / "disconnection/data/timing.csv")
    for rule in ("model", "own"):
        for light in ("slow", "fast"):
            sample = [v for v in timing if v["light"] == light and v["arm"] == rule
                      and int(v["end"]) == 4400]
            assert len({v["seed"] for v in sample}) == len(sample) == 16
            label = rule + ", " + light
            yield ("S7.4", label, "median first harmonic amplitude", len(sample),
                   round(median(float(v["amplitude"]) for v in sample), 3), "albedo")
            yield ("S7.4", label, "median delay of albedo relative to light", len(sample),
                   round(median(float(v["lag"]) for v in sample)/10, 2), "lifetimes")

    regions = read(EXP / "regions/organization.csv")
    samples = {}
    for stage in ("cycles", "steady", "mixed"):
        group = {r["seed"]: r for r in regions if r["stage"] == stage}
        assert len(group) == 70
        samples[stage] = group
        yield ("Figure S17", stage, "rapid corrections after two updates",
               len(group), sum(int(r["rapid"]) for r in group.values()), "populations")
        yield ("Figure S17", stage, "median RMS temperature error after two updates",
               len(group), round(median(float(r["two"]) for r in group.values()), 1), "K")
    before, after = samples["steady"], samples["mixed"]
    assert before.keys() == after.keys()
    ratio = [float(after[i]["chi"]) / float(before[i]["chi"]) for i in before]
    yield ("Figure S17", "mixed / steady", "median of paired sensitivity ratios",
           len(ratio), round(median(ratio), 2), "ratio")
    for key in ["H2_given_region", "H50_given_region"]:
        delta = [float(after[i][key]) - float(before[i][key]) for i in before]
        yield ("S6.3", key, "median paired change in conditional entropy after mixing",
               len(delta), round(median(delta), 2), "bits")

    rows = read(EXP / "paired/data/seeds.csv")
    for probe in ("changed", "steady"):
        batch = [r for r in rows if r["matched"] == "1" and r["probe"] == probe]
        for treatment, key in [("exposed", "gradual_rms"), ("control", "weather_rms")]:
            yield ("Figure 5A,B", treatment + ", " + probe + " light",
                   "median RMS temperature error", len(batch),
                   round(median(float(r[key]) for r in batch), 2), "K")

    # Two dates during gradual exposure. Structure is scored before preparation.
    clocks = EXP / "fast_cycles/data"
    structure = read(clocks / "learning.csv")
    copied = [r for r in read(clocks / "intact.csv") if r["condition"] == "training"]
    for cycle in (17, 26):
        t = str(30 * cycle)
        x = {r["seed"]: r for r in structure if r["time"] == t}
        y = {r["seed"]: r for r in copied if r["time"] == t}
        assert x.keys() == y.keys() and len(x) == 83
        rapid = sum(r["complete"] == "2" and float(r["error2"]) <= float(r["error0"]) / 2
                    for r in y.values())
        for label, count in (("two peaks", sum(int(r["split"]) for r in x.values())),
                             ("error halved after two updates", rapid)):
            yield ("S4.3", f"cycle {cycle}", label, len(x), count, "populations")

    # Score each task separately. There is no overall score across tasks.
    trials = read(EXP / "training/data/tasks.csv")
    for arm in ("steady", "noise", "slow", "smooth", "alternating", "strong",
                "combined", "levels3", "levels5"):
        for task in ("mean", "held", "eight", "four", "two", "one", "shuffled"):
            scores = [float(r["rms"]) for r in trials if r["matched"] == "1"
                      and r["task"] == task and r["history"] == arm]
            assert len(scores) == 48
            yield ("Figure S11A", f"{arm}, {task}", "median RMS temperature error",
                   len(scores), round(median(scores), 2), "K")

    phases = read(EXP / "training/data/within_hold.csv")
    for task, duration, panel in [("four", 4, "B"), ("eight", 8, "C")]:
        for arm in ("smooth", "alternating"):
            for phase in range(duration):
                sample = [float(r["rms"]) for r in phases if r["history"] == arm
                          and r["task"] == task and int(r["elapsed"]) == phase]
                assert len(sample) == 48
                yield ("Figure S11" + panel, f"{arm}, {phase} updates after a switch",
                       "median RMS temperature error", len(sample), round(median(sample), 2), "K")

    repeat = read(EXP / "training/data/confirmation.csv")
    for source, records in (("original", trials), ("fresh", repeat)):
        for mode, label in (("1", "matched"), ("0", "unadjusted")):
            seeds = {row["seed"] for row in records}
            results = {(r["seed"], r["task"], r["history"]): float(r["rms"])
                       for r in records if r["matched"] == mode and r["rms"]}
            complete = reversals = 0
            for seed in seeds:
                scores = [{a: v for (s, t, a), v in results.items() if s == seed and t == hold}
                          for hold in ("eight", "four")]
                if all(len(x) == 9 for x in scores):
                    complete += 1
                    eight, four = scores
                    reversals += (eight.pop("alternating") < min(eight.values())
                                  and four.pop("alternating") > max(four.values()))
            for what, count in (("complete sets", complete), ("strict reversals", reversals)):
                yield ("S4.12", f"{source}, {label}", what, len(seeds), count, "sets")

    gallery = read(EXP / "training/data/summary.csv")
    for mode, name in [("1", "matched"), ("0", "original")]:
        def by_seed(arm):
            return {r["seed"]: float(r["chi"]) for r in gallery
                    if r["history"] == arm and r["matched"] == mode}
        smooth, rapid = by_seed("smooth"), by_seed("alternating")
        assert smooth.keys() == rapid.keys() and len(rapid) == 48
        ratios = [rapid[s] / smooth[s] for s in rapid]
        yield ("Figure S10", "alternating / smooth, " + name,
               "median of paired sensitivity ratios", len(ratios), round(median(ratios), 2), "ratio")
        yield ("Figure S10", "alternating vs smooth, " + name,
               "greater sensitivity after alternation", len(ratios), sum(x > 1 for x in ratios), "pairs")

    # Fresh copies from each history face the same sustained 12% change in light.
    for arm in ("smooth", "alternating", "strong"):
        tests = [r for r in gallery if r["history"] == arm and r["matched"] == "1"]
        assert len(tests) == len({r["seed"] for r in tests}) == 48
        fast = [float(r["error2"]) <= 0.5 * float(r["error0"]) for r in tests]
        assert [int(r["rapid"]) for r in tests] == fast
        yield ("Figure S10", arm + ", matched", "halved error after two updates",
               len(tests), sum(fast), "histories")
        yield ("S4.12", arm + ", matched", "median error after two updates",
               len(tests), round(median(float(r["error2"]) for r in tests), 2), "K")

    bits = read(EXP / "training/data/entropies.csv")
    for arm in ("smooth", "alternating"):
        treatment = [row for row in bits if row["history"] == arm]
        for col, measure in [("light", "light level"), ("matched", "matched shade")]:
            yield ("S4.13", arm, "median entropy of " + measure, len(treatment),
                   round(median(float(r[col]) for r in treatment), 2), "bits")

    intervals = read(EXP / "training/data/continuity.csv")
    for amp in (.20, .22, .24):
        for rho, label in [(.9, "persistent"), (0, "independent"), (-.9, "alternating")]:
            fresh = [x for x in intervals if int(x["seed"]) >= 23001
                     and float(x["rho"]) == rho and float(x["amplitude"]) == amp]
            assert len(fresh) == 96
            yield ("S4.13", f"{label} light at {amp:.0%}", "uninterrupted to 234 lifetimes",
                   len(fresh), sum(int(r["completed"]) == 2340 for r in fresh), "histories")

    rows = read(CORE / "ordering/tests.csv")
    labels = {"A": "alternating", "S": "smooth"}
    for test in ("S", "A"):
        for arm in ("S", "A"):
            batch = [r for r in rows if r["arm"] == arm and r["test"] == test
                     and float(r["amplitude"]) == .12]
            yield ("Table S9", labels[arm] + " exposure, " + labels[test] + " test",
                   "median RMS temperature error", len(batch),
                   round(median(float(r["rmse_K"]) for r in batch), 2), "K")

    rows = read(EXP / "studies/mutator/across.csv")
    for shades, best in [("clip", "fixed 0.128"), ("reflect", "fixed 0.064")]:
        for version in ("heritable", best):
            batch = [r for r in rows if r["shades"] == shades and r["version"] == version]
            yield ("Table S4", shades + ", " + version, "median pooled RMS temperature error",
                   len(batch), round(median(float(r["error: all"]) for r in batch), 2), "K")

    rows = read(EXP / "modifier/confirm_hybrid.csv")
    for mode, name in [("both_0", "mixed"), ("slow_rms", "single, RMS matched"),
                       ("slow_peak", "single, 50%")]:
        batch = [r for r in rows if r["wave"] == mode]
        yield ("S1.11", name, "sustained split in mutation size", len(batch),
               sum(float(r["both"]) >= .90 for r in batch), "populations")

    archive = json.loads((CORE.parent / "results/gray/summary.json").read_text())["challenge"]
    yield ("Figure S12", "dim and bright", "interval ends in the target band",
           108, archive["end"], "readings")


    data = EXP / "competition" / "data"
    rows = read(data / "slow.csv")
    for arm in ["coupled", "reference", "constant", "lottery", "site", "isolated", "private"]:
        sample = [r for r in rows if r["arm"] == arm]
        yield ("S1.4", arm, "median RMS temperature error over four slow cycles",
               len(sample), round(median(float(r["rms"]) for r in sample), 1), "K")

    rows = read(data / "rates.csv")
    for period in (1000, 40):
        for arm in ("coupled", "isolated"):
            sample = [r for r in rows if r["arm"] == arm and int(r["period"]) == period]
            yield ("S1.4", f"{arm} at {period // 10} lifetimes per cycle",
                   "median RMS temperature error at 50% amplitude", len(sample),
                   round(median(float(r["rms"]) for r in sample), 1), "K")

    rows = read(data / "exposure.csv")
    for n in (1, 5, 10):
        sample = [r for r in rows if int(r["cycles"]) == n]
        yield ("S1.5", ("1 cycle" if n == 1 else f"{n} cycles") + " per block", "completed another block without mutation",
               len(sample), sum(r["exact_steps"] == "301" for r in sample), "populations")

    rows = read(data / "probes.csv")
    for t in (1, 64, 256):
        sample = [r for r in rows if int(r["interval"]) == t]
        for j in ("two", "nine"):
            yield ("S5.8", f"interval {t}", f"halved new error in {j} updates", len(sample),
                   sum(2*float(r[j]) <= float(r["onset"]) for r in sample), "populations")

    rows = read(data / "summary.csv")
    for stage in ["cycle10", "cycle46", "steady"]:
        x = next(r for r in rows if r["stage"] == stage)
        yield ("S6.1", stage, "both western changes corrected in one update",
               200, int(x["live"]), "populations")

    rows = read(data / "slopes.csv")
    for stage in ("cycle46", "steady"):
        sample = [r for r in rows if r["stage"] == stage]
        yield ("S6.1", stage, "median absolute change in eastern mean per unit change in western albedo at the optimum",
               len(sample), round(median(abs(float(r["copy"])) for r in sample), 5), "ratio")

    rows = [r for r in read(data / "regions.csv")
            if r["rule"] == "pair" and r["reference"] == "regional" and r["time"] == "360"]
    for field in ("rapid", "mixed_rapid"):
        yield ("S6.3", field, "two fixed shades after 36 lifetimes at mean light",
               len(rows), sum(int(float(r[field])) for r in rows), "populations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the computed table to a new file.")
    opts = parser.parse_args()
    table = [["reference", "treatment", "quantity", "histories", "value", "unit"]]
    table.extend([list(map(str, row)) for row in entries()])
    if opts.out:
        with opts.out.open("x", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(table)
    else:
        with OUT.open(newline="") as stream:
            if table != list(csv.reader(stream)):
                raise ValueError("Selected results differ from the reference table.")
        print("Verified", len(table) - 1, "reported results.")


if __name__ == "__main__":
    main()
