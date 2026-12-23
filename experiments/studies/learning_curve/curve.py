"""Measure the response to unfamiliar light at 63 points in each history."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "controls"))
sys.path.insert(0, str(ROOT / "src" / "daisyworld"))
from replay import starting, sw  # noqa: E402
from rechallenge import match_mean  # noqa: E402

L0, TOPT, PERIOD = sw.L0, sw.TOPT, sw.PERIOD
SEEDS = range(7, 107)
CYCLES = 46
CALM = (1, 2, 3, 6, 12, 18, 24, 36, 48, 60, 90, 120, 180, 240, 300, 360)      # lifetimes of steady light
EVERY = 2                                                                      # cycles between tests


def trials(state, seed, draws, stream):
    """Root mean square error at the tenth reading over 32 changes of light and over 16 steady trials."""
    sq = {"changed": [], "steady": []}
    for j, u in enumerate(draws):
        for shift in (-u, u, 0.):
            y = state.copy()
            rng = np.random.default_rng([288, seed, stream, j])
            for _ in range(10):
                T = sw.update(y, L0 * (1 + shift), rng, False)
                if T is None:
                    return None
            sq["changed" if shift else "steady"].append((T - TOPT) ** 2)
    return {k: float(np.sqrt(np.mean(v))) for k, v in sq.items()}


def paired(pop, seed):
    a = pop.copy()
    rng = np.random.default_rng([288, seed, 202])
    for _ in range(3):
        if sw.update(a, L0, rng, True) is None:
            return None, float("nan")              # no eligible parent at mean light: the test cannot be prepared
    x, _ = match_mean(a)
    draws = np.random.default_rng([288, seed, 4711]).uniform(.08, .16, 16)
    return trials(x, seed, draws, 4712), float(x.std())


def single(pop, seed):
    x = pop.copy()
    prep = np.random.default_rng([288, seed, 4911])
    for _ in range(10):
        if sw.update(x, L0, prep, False) is None:
            return None
    draws = np.random.default_rng([288, seed, 4912]).uniform(.08, .16, 16)
    return trials(x, seed, draws, 4913)


def history(seed):
    rows = []
    worlds = {}
    for arm, amplitude in (("cycles", sw.AMP), ("control", 0.)):
        a, levels, rng = starting(seed, "gradual", amplitude=amplitude)
        worlds[arm] = [a, levels, rng, True]

    def test(phase, mark, t):
        for arm, (a, _, _, alive) in worlds.items():
            if not alive:
                continue
            p, sd = paired(a, seed)
            row = dict(seed=seed, arm=arm, phase=phase, mark=mark, lifetimes=t / 10, spread=float(a.std()),
                       matched_spread=sd, paired_changed=p["changed"] if p else "", paired_steady=p["steady"] if p else "",
                       single_changed="", single_steady="")
            if arm == "cycles":
                s = single(a, seed)
                if s:
                    row.update(single_changed=s["changed"], single_steady=s["steady"])
            rows.append(row)

    def advance(light_of, n, phase, marks, t0, stream=None):
        for arm, w in worlds.items():
            if stream:
                w[2] = np.random.default_rng([288, seed, stream])
        for j in range(n):
            for arm, w in worlds.items():
                if w[3] and sw.update(w[0], light_of(w, j), w[2], True) is None:
                    w[3] = False                      # the paper's rule: the history ends
            if j + 1 in marks:
                test(phase, marks[j + 1], t0 + j + 1)

    test("exposure", 0, 0)
    advance(lambda w, j: w[1][j], CYCLES * PERIOD, "exposure",
            {c * PERIOD: c for c in range(EVERY, CYCLES + 1, EVERY)}, 0)
    if not worlds["cycles"][3]:
        return []                                      # one of the 17 histories that stop during the cycles
    advance(lambda w, j: L0, sw.LENGTH, "steady", {10 * k: k for k in CALM}, CYCLES * PERIOD, 202)
    advance(lambda w, j: w[1][j], CYCLES * PERIOD, "return",
            {c * PERIOD: c for c in range(EVERY, CYCLES + 1, EVERY)}, CYCLES * PERIOD + sw.LENGTH, 203)
    return rows


def check(path):
    rows = list(csv.DictReader(open(path)))
    get = lambda arm, phase, mark: {int(r["seed"]): r for r in rows if (r["arm"], r["phase"], int(r["mark"])) == (arm, phase, mark)}
    ref = [r for r in csv.DictReader(open(ROOT / "experiments/paired/data/seeds.csv")) if r["matched"] == "1"]
    end = {"cycles": get("cycles", "exposure", CYCLES), "control": get("control", "exposure", CYCLES)}
    worst = 0.
    for r in ref:
        for arm, col in (("cycles", "gradual_rms"), ("control", "weather_rms")):
            mine = end[arm][int(r["seed"])]["paired_" + ("changed" if r["probe"] == "changed" else "steady")]
            if r["probe"] in ("changed", "steady"):
                worst = max(worst, abs(float(mine) - float(r[col])))
    print(f"Figure 5A,B (pairs after 46 cycles): {len(end['cycles'])} pairs, largest difference from the archive {worst:.2e} K")
    stages = {"founding": get("cycles", "exposure", 0), "seasons": get("cycles", "exposure", CYCLES),
              "constant": get("cycles", "steady", CALM[-1]), "return": get("cycles", "return", CYCLES)}
    worst, n = 0., 0
    for r in csv.DictReader(open(ROOT / "src/daisyworld/data/gray/learning.csv")):
        if (r["matched"], r["history"]) != ("0", "gradual"):
            continue
        mine = stages[r["stage"]].get(int(r["seed"]))
        if mine is None or mine["single_changed"] == "":
            continue
        n += 1
        worst = max(worst, abs(float(mine["single_changed"]) - float(r["changed"])), abs(float(mine["single_steady"]) - float(r["steady"])))
    print(f"Figure 5C,D (four dates): {n} tests compared, largest difference from the archive {worst:.2e} K")


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("run", "check"):
        sys.exit(__doc__)
    path = Path(sys.argv[2])
    if sys.argv[1] == "check":
        check(path)
        return
    if path.exists():
        raise FileExistsError(path)
    with ProcessPoolExecutor(4) as pool:
        rows = [r for batch in pool.map(history, SEEDS, chunksize=1) for r in batch]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len({r["seed"] for r in rows}), "histories,", len(rows), "tests;",
          sum(r["paired_changed"] == "" for r in rows), "paired tests could not be prepared or completed")


if __name__ == "__main__":
    main()
