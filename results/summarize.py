"""Recompute the short table of results from individual observations."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
CORE = ROOT / "src" / "daisyworld" / "data"
OUT = Path(__file__).with_name("selected.csv")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def entries():
    original = read(CORE / "founders.csv")
    repeated = read(EXP / "studies/more_starts/survival.csv")
    for arm, name in [("gradual", "gradual rise"), ("late", "delayed rise")]:
        batch = [r for r in original if r["founder"] == "identical" and r["arm"] == arm]
        other = [r for r in repeated if r["history"] == arm and int(r["seed"]) >= 107]
        for tag, rows in [("original", batch), ("additional", other)]:
            yield ("Figure 3", name + ", " + tag, "uninterrupted histories",
                   len(rows), sum(int(r["complete"]) for r in rows), "histories")

    for condition, name in [("closed", "living albedo"), ("gray", "fixed gray signal")]:
        rows = [r for r in read(EXP / "controls/data/coupled.csv")
                if r["signal"] == condition and float(r["amplitude"]) == .63]
        yield ("Figure S1", name + ", pauses allowed", "median RMS temperature error",
               len(rows), round(median(float(r["rms"]) for r in rows), 1), "K")

    regions = read(EXP / "regions/organization.csv")
    samples = {}
    for stage in ("cycles", "steady", "mixed"):
        group = {r["seed"]: r for r in regions if r["stage"] == stage}
        assert len(group) == 70
        samples[stage] = group
        yield ("Section 3.3", stage, "rapid corrections after two updates",
               len(group), sum(int(r["rapid"]) for r in group.values()), "populations")
        yield ("Section 3.3", stage, "median RMS temperature error after two updates",
               len(group), round(median(float(r["two"]) for r in group.values()), 1), "K")
    before, after = samples["steady"], samples["mixed"]
    assert before.keys() == after.keys()
    ratio = [float(after[i]["chi"]) / float(before[i]["chi"]) for i in before]
    yield ("Section 3.3", "mixed / steady", "median of paired sensitivity ratios",
           len(ratio), round(median(ratio), 2), "ratio")
    for key in ["H2_given_region", "H50_given_region"]:
        delta = [float(after[i][key]) - float(before[i][key]) for i in before]
        yield ("S6.3", key, "median paired change in conditional entropy after mixing",
               len(delta), round(median(delta), 2), "bits")

    rows = read(EXP / "paired/data/seeds.csv")
    for probe in ("changed", "steady"):
        batch = [r for r in rows if r["matched"] == "1" and r["probe"] == probe]
        for treatment, key in [("exposed", "gradual_rms"), ("control", "weather_rms")]:
            yield ("Figure 8", treatment + ", " + probe + " light",
                   "median RMS temperature error", len(batch),
                   round(median(float(r[key]) for r in batch), 2), "K")

    gallery = read(EXP / "training/data/summary.csv")
    for mode, name in [("1", "matched"), ("0", "original")]:
        def by_seed(arm):
            return {r["seed"]: float(r["chi"]) for r in gallery
                    if r["history"] == arm and r["matched"] == mode}
        smooth, rapid = by_seed("smooth"), by_seed("alternating")
        assert smooth.keys() == rapid.keys() and len(rapid) == 48
        ratios = [rapid[s] / smooth[s] for s in rapid]
        yield ("Figure 10", "alternating / smooth, " + name,
               "median of paired sensitivity ratios", len(ratios), round(median(ratios), 2), "ratio")
        yield ("Figure 10", "alternating vs smooth, " + name,
               "greater sensitivity after alternation", len(ratios), sum(x > 1 for x in ratios), "pairs")

    # Fresh copies from each history face the same sustained 12% change in light.
    for arm in ("smooth", "alternating", "strong"):
        tests = [r for r in gallery if r["history"] == arm and r["matched"] == "1"]
        assert len(tests) == len({r["seed"] for r in tests}) == 48
        fast = [float(r["error2"]) <= 0.5 * float(r["error0"]) for r in tests]
        assert [int(r["rapid"]) for r in tests] == fast
        yield ("Figure 10", arm + ", matched", "halved error after two updates",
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
            yield ("Table S8", labels[arm] + " exposure, " + labels[test] + " test",
                   "median RMS temperature error", len(batch),
                   round(median(float(r["rmse_K"]) for r in batch), 2), "K")

    rows = read(EXP / "studies/mutator/across.csv")
    for shades, best in [("clip", "fixed 0.128"), ("reflect", "fixed 0.064")]:
        for version in ("heritable", best):
            batch = [r for r in rows if r["shades"] == shades and r["version"] == version]
            yield ("Table S3", shades + ", " + version, "median pooled RMS temperature error",
                   len(batch), round(median(float(r["error: all"]) for r in batch), 2), "K")

    rows = read(EXP / "modifier/confirm_hybrid.csv")
    for mode, name in [("both_0", "mixed"), ("slow_rms", "single, RMS matched"),
                       ("slow_peak", "single, 50%")]:
        batch = [r for r in rows if r["wave"] == mode]
        yield ("S1.11", name, "sustained split in mutation size", len(batch),
               sum(float(r["both"]) >= .90 for r in batch), "populations")

    archive = json.loads((CORE.parent / "results/gray/summary.json").read_text())["challenge"]
    yield ("Figure 11", "dim and bright", "interval ends in the target band",
           108, archive["end"], "readings")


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
