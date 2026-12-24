"""Check Section 3.6, Table S21 and the numbers quoted in Supplement S8.

python3 check.py [--data DIR] [--table FILE] [--replay] [--workers 4]

The default reads the supplied observations and repeats six planets, tests the health
law against its solution and closes the account of health. It takes a few seconds.
--replay repeats every planet from seed and compares all files. It takes about 20
minutes with four workers.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from planet import GRAY, GROWTH, HEATING, RAMP, RULES, demographic, main_model, sunlight, weight
from simulate import STUDIES, planets

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src" / "daisyworld"))
import tables

LABELS = dict(zip(RULES, ("Both interactions", "Births follow a gray planet", "No competition",
                          "Climate ignores the daisies", "One fixed shade"), strict=True))
COLUMNS = [(10, .29)] + [(tau, a) for tau in (20, 30) for a in (.29, .4, .5)]


def agree(name, value, printed, digits):
    if round(float(value), digits) != printed:
        raise ValueError(f"{name}: calculated {value:.4f}, printed {printed}")
    print(f"{name}: {value:.{digits}f}")


def table_s21(data):
    """The five blocks of Table S21 as printed."""
    full = pd.read_csv(data / "planets.csv")
    main = pd.read_csv(data / "readouts.csv")
    if len(full) != 1380 or full.duplicated(["tau", "amplitude", "rule", "seed"]).any():
        raise ValueError("Expected 30 planets for each of 46 conditions")
    full = full.set_index(["tau", "amplitude", "rule"]).sort_index()
    main = main.set_index(["amplitude", "rule"]).sort_index()
    blocks = [
        ("A. Persistence score at full amplitude", lambda t, a, k: f"{full.loc[(t, a, k)].P.median():.2f}"),
        ("B. Persistence score over all 360 lifetimes", lambda t, a, k: f"{full.loc[(t, a, k)].P_all.median():.2f}"),
        ("C. Planets with living daisies at the end, of 30", lambda t, a, k: str(full.loc[(t, a, k)].alive.sum())),
        ("D. Mean health read from the main model", lambda t, a, k: f"{main.loc[(a, k)][f'health{t}'].median():.2f}"),
        ("E. RMS temperature error of the main model (K)",
         lambda t, a, k: f"{main.loc[(a, k)].rms_felt.median():.1f}" if t == 20 else ""),
    ]
    rows = [[title, LABELS[k], *(cell(t, a, k) for t, a in COLUMNS)] for title, cell in blocks for k in RULES]
    return pd.DataFrame(rows, columns=["block", "condition", *(f"{t // 10} lifetimes, {a:.0%}" for t, a in COLUMNS)])


def quotations(data):
    full = pd.read_csv(data / "planets.csv")
    main = pd.read_csv(data / "readouts.csv")
    score = full.groupby(["tau", "amplitude", "rule"]).P.median()
    later = score[(score.index.get_level_values("tau") > 10) & (score.index.get_level_values("amplitude") > 0)].unstack()
    whole = full[(full.tau > 10) & (full.amplitude > 0)].groupby(["tau", "amplitude", "rule"]).P_all.median().unstack()
    for ranked in (later, whole):
        if not (ranked.idxmax(axis=1) == "both").all():
            raise ValueError("Both interactions should have the highest median for two and three lifetimes")
    margin = (later["both"] - later["gray climate"]).unstack("amplitude")
    agree("Smallest margin over the gray climate at 29%", margin[.29].min(), .04, 2)
    agree("Largest margin over the gray climate at 29%", margin[.29].max(), .05, 2)
    agree("Smallest margin at 40% and 50%", margin[[.4, .5]].min().min(), .10, 2)
    agree("Largest margin at 40% and 50%", margin[[.4, .5]].max().max(), .18, 2)
    agree("Score in steady light", score[20, 0., "both"], .99, 2)
    dead = full[(full.amplitude > .3) & (full.tau == 10)]
    if dead.alive.any() or len(dead) != 300:
        raise ValueError("With one lifetime all planets should die at 40% and 50%")

    readout = main[main.amplitude > 0].groupby(["amplitude", "rule"])[["health20", "rms_felt"]].median()
    readout["P"] = score[20].reindex(readout.index)
    printed = readout.assign(P=readout.P.round(2), health20=readout.health20.round(2), rms_felt=readout.rms_felt.round(1))
    rank = printed.corr(method="spearman").P
    agree("Rank correlation with recorded health", rank.health20, .89, 2)
    agree("Rank correlation with temperature error", rank.rms_felt, -.61, 2)
    intact = main[(main.amplitude == .29) & (main.rule == "both")]
    agree("Deaths of poor health per random death, one lifetime", intact.deaths10.median() / 276, .06, 2)
    if max(intact.deaths20.median(), intact.deaths30.median()) / 276 > .001:
        raise ValueError("Poor health should cause almost no deaths at two and three lifetimes")

    history = pd.read_csv(data / "histories.csv").pivot(index="seed", columns="surface")
    if len(history) != 83:
        raise ValueError("Expected the 83 completed gradual histories")
    agree("Reduction of the squared error (K^2)", (history.E2["gray"] - history.E2["living"]).median(), 583, 0)
    agree("Contribution of variety (K^2)", (HEATING**2 * history.variance["living"]).median(), 55, 0)
    agree("Mean weight at the optimum with that variety", 1 - GROWTH * HEATING**2 * history.variance["living"].median(), .82, 2)
    for name, column, living, gray in (("Term for weights at zero", "clip", .28, 1.73), ("Mean weight", "weight", .48, .21)):
        agree(name + ", living", history[column]["living"].median(), living, 2)
        agree(name + ", gray", history[column]["gray"].median(), gray, 2)

    course = pd.read_csv(data / "phases.csv").groupby(["tau", "phase"]).median(numeric_only=True)
    agree("Dark daisies as the star begins to dim, one lifetime", course.dark[10, 15], .10, 2)
    agree("Dark daisies as the dim half ends, one lifetime", course.dark[10, 29], .06, 2)
    agree("Dark daisies as the star begins to dim, two lifetimes", course.dark[20, 15], .30, 2)
    agree("Dark daisies as the dim half ends, two lifetimes", course.dark[20, 29], .71, 2)
    agree("Lowest temperature, one lifetime (K)", course["T"][10].min(), 270, 0)
    agree("Highest temperature, one lifetime (K)", course["T"][10].max(), 315, 0)
    agree("Largest cover in the bright half, one lifetime", course.cover[10][:15].max(), .70, 2)
    agree("Largest cover in the dim half, one lifetime", course.cover[10][15:].max(), 1.0, 1)

    period = pd.read_csv(data / "periods.csv").groupby(["tau", "period", "rule"])
    mean, alive = period.P.mean().unstack(), period.alive.sum().unstack()
    gain = mean["both"] - mean["one shade"]
    for tau, period_, value in gain.reset_index().itertuples(index=False):
        if tau >= 15 and alive.loc[(tau, period_), ["both", "one shade"]].any():
            if period_ < 2.5 * tau and value <= 0 or period_ > 3.5 * tau and value >= 0:
                raise ValueError(f"Unexpected sign of the gain at endurance {tau} and period {period_}")
    gain = mean["both"] - mean["gray climate"]
    agree("Largest gain over the gray climate", gain.max(), .07, 2)
    agree("Largest loss against the gray climate", -gain.min(), .35, 2)

    birth = pd.read_csv(data / "births.csv")
    birth = birth[birth.rule == "both"]
    kept = birth.groupby([birth.newborn.astype(str), "seeds", "amplitude"]).alive.sum()
    if kept["parent", 1.].tolist() != [8, 4, 0, 0] or kept["1.0", 1.].tolist() != [8] * 4:
        raise ValueError("Unexpected survival when offspring inherit the health of their parents")
    if kept["1.0", .5].tolist() != [8, 0]:
        raise ValueError("Unexpected survival with half as many seeds")
    second = pd.read_csv(data / "independent.csv")
    second = second[second.period == 30].groupby(["tau", "amplitude", "rule"]).P.median()
    agree("Largest difference between the two programs", (second - score.reindex(second.index)).abs().max(), .03, 2)


def health_law():
    """Integrate the law in small steps and compare with Equation S39 and the time of death."""
    for tau in (10, 20, 30):
        for w in (0, .1, .3, .5, .7, 1):
            h, t, dt = 1., 0., .001
            while t < 60 and h > 0:
                h = min(1, h + dt * (w * (1 - h) - (1 - w)) / tau)
                t += dt
            death = tau if w == 0 else tau / w * np.log(1 + w / (1 - 2 * w)) if w < .5 else np.inf
            limit = 2 - 1 / w if w else 0
            error = abs(t - death) if death < 60 else abs(h - (limit + (1 - limit) * np.exp(-w * 60 / tau)) if w else 0)
            if error > .005:
                raise ValueError(f"Health law, endurance {tau}, weight {w}: departure {error}")
    print("The health law agrees with its solution.")


def account(seed):
    """Total health and cover change by exactly the recorded terms."""
    record = demographic(seed, sunlight(seed, .4), "both", 20)
    health = np.abs(np.diff(record[:, 3]) - record[:-1, 10:].sum(1)).max()
    cover = np.abs(np.diff(record[:, 2]) - (record[:, 9] - record[:, 7] - record[:, 8])[:-1]).max()
    return health, cover, record[RAMP:, 3].mean()


def step(job):
    """Mean health in the main model with one Euler step per update and with the exact solution."""
    amplitude, rule, seed = job
    light = sunlight(seed, amplitude)
    return np.abs(np.subtract(*(main_model(seed, light, rule, exact=e)[1][RAMP:, :, 0].mean(0) for e in (False, True)))).max()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--table", type=Path, help="Write Table S21 to this file")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    table = table_s21(args.data)
    if args.table:
        table.to_csv(args.table, index=False)
    elif not table.equals(pd.read_csv(args.data / "table_S21.csv", dtype=str, keep_default_na=False)):
        raise ValueError("Table S21 differs from the printed table")
    print(table.drop(columns="block").to_string(index=False))
    quotations(args.data)
    health_law()
    stored = pd.read_csv(args.data / "planets.csv").set_index(["tau", "amplitude", "rule", "seed"])
    with ProcessPoolExecutor(args.workers) as pool:
        for seed, (health, cover, P) in enumerate(pool.map(account, range(6))):
            if max(health, cover) > 1e-9 or abs(P - stored.P[20, .4, "both", seed]) > 1e-5:
                raise ValueError(f"Planet {seed} does not close its account or differs from the record")
        print("The accounts of health and cover close at every update of six planets, which repeat the record.")
        if args.replay:
            work = [(a, k, s) for a in (.29, .5) for k in ("both", "one shade") for s in (0, 1)]
            print(f"Largest effect of the step of integration on mean health: {max(pool.map(step, work)):.4f}")
    if args.replay:
        with tempfile.TemporaryDirectory() as folder:
            for script in (*(("simulate.py", study) for study in STUDIES), ("histories.py",), ("independent.py",)):
                subprocess.run([sys.executable, "-B", *script, "--out", folder, "--workers", str(args.workers)], cwd=HERE, check=True)
            for path in sorted(Path(folder).glob("*.csv")):
                tables.check(args.data / path.name, path)


if __name__ == "__main__":
    main()
