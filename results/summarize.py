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

    rows = read(EXP / "paired/data/seeds.csv")
    for probe in ("changed", "steady"):
        batch = [r for r in rows if r["matched"] == "1" and r["probe"] == probe]
        for treatment, key in [("exposed", "gradual_rms"), ("control", "weather_rms")]:
            yield ("Figure 7", treatment + ", " + probe + " light",
                   "median RMS temperature error", len(batch),
                   round(median(float(r[key]) for r in batch), 2), "K")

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
    yield ("Figure 9", "dim and bright", "interval ends in the target band",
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
