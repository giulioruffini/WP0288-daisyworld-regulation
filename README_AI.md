# Checking the evidence for regulation in Daisyworld

**WP0288 · The evolution of regulation in Daisyworld**

Giulio Ruffini, Ricard Solé and Francesca Castaldo

Can competition among initially identical gray daisies produce a population that
corrects a change in planetary temperature? This guide covers the
[public model and simulated observations](https://github.com/giulioruffini/WP0288-daisyworld-regulation/tree/b3fc1d3b35aebba77b0d6a544c6467b92d595ff7)
in WP0288. The [experiment guide](EXPERIMENTS.md) indexes the figures and tables.

**Example request for an AI assistant**

> Does exposure to rapidly alternating light improve regulation under alternating
> light? Check Table S8 from the observations. Look for conditions that reverse
> the conclusion. Which comparison would establish a benefit over no exposure?

For a reproducible answer, cite [WP0288](CITATION.cff), the figure or table, the
files used and the revision returned by `git rev-parse HEAD`. Distinguish what
you calculated from what you read in the paper.

## What the simulation measures

In the [main model](src/daisyworld/switch.py), darker daisies absorb more light.
Their spread warms the planet. Lighter daisies have the opposite effect. Planetary
temperature and a daisy's own reflectivity determine its local temperature, which
affects its chance of reproducing. Each update samples temperature before replacing
800 of 8,000 daisies. Ten updates make one mean lifetime.

A history follows a population through successive light conditions. A test uses a
copy taken at a particular time. Repeated tests on one history share an ancestor.
Count independent histories and pair copies by seed. The growth optimum is 295.5 K.
The root mean square (RMS) error measures distance from this target. The standard
deviation measures variation around the observed mean.

## Evidence for the main claims

| Paper | Comparison to check | Files and limits |
|---|---|---|
| Figures 3–4 | With identical founders, reproduction continued throughout 46 cycles in 83 of 100 histories with a gradual rise in amplitude and 25 of 100 with a delayed rise. | [Exposure schedules](src/daisyworld/founders.py) and [records](src/daisyworld/data/founders.csv). Select `founder=identical` and sum `complete` for `gradual` and `late` separately. The [survey](src/daisyworld/phase.py) measures coexistence separately. |
| Figures 5–6 and S1 | How much does temperature error change when growth receives the signal from a fixed gray surface instead of the changing population? | [Feedback intervention](experiments/controls/coupled.py) and [observations](experiments/controls/data/coupled.csv). This control permits pauses in reproduction. |
| Figures 7–8 | At equal starting albedo, prior cycles reduced error after a change in light but increased it under steady light. | [Paired tests](experiments/paired/transfer.py) and [errors](experiments/paired/data/seeds.csv). Select `matched=1` and compare the two columns within each of 83 pairs for each probe. The [longitudinal tests](experiments/learning/readings.py) follow copies through exposure, withdrawal and replay. |
| Table S8 | Which exposure gives lower error when the test alternates rapidly or slowly? | [Worked check below](#the-duration-of-a-change-can-reverse-the-ranking). Both groups experienced cycles. |
| Figure S10 | Can two peaks persist after rapid regulation is lost? | [Placement experiment](#the-same-shades-in-different-regions). Distinguish the distribution across the planet from the variation available within each region. |
| Figure 9 and S5 | Can the light sequence be recovered from the albedo record? | [Decoder](src/daisyworld/coding.py), [binary trials](src/daisyworld/data/gray/binary.csv) and [code lengths](src/daisyworld/results/gray/information.csv). Decoding past light and predicting future temperature are different tests. |
| Tables S14–S17 | Can recruitment in one region affect the next planetary temperature? Can an observer predict it? | [Regional interventions](experiments/regions/implicit.py) and [forecast errors](experiments/regions/data/scores.csv). The [forecast test](experiments/regions/score.py) scores an observer on new histories. It cannot establish that daisies compute an explicit forecast. |
| Table S3 | Does inherited mutation size reduce error over a changing climate? | [Simulation](experiments/studies/mutator/across.py) and [observations](experiments/studies/mutator/across.csv). Compare the same 12 streams within each boundary rule. The ranking applies to the tested schedule and eight fixed alternatives. |

## The duration of a change can reverse the ranking

In Table S8 all 100 populations first experienced smooth cycles. One copy of each
repeated smooth cycles (`arm=S`). Its sibling received the same light levels in
rapid alternation (`arm=A`). Both exposures reached 24% amplitude. The test used
12% amplitude, with each level held for one update (`test=A`) or eight (`test=A8`).
The [simulation](src/daisyworld/ordering.py) uses 240 readings for each of two
opposite starting directions. The [test records](src/daisyworld/data/ordering/tests.csv)
contain one pooled error, `rmse_K`, per seed, arm and test.

Run this from the repository root with Python 3. It takes seconds and uses only the
standard library. It computes the median error of each group and counts which
sibling had the lower error within each pair.

```sh
python3 - <<'PY'
import csv
from statistics import median

with open("src/daisyworld/data/ordering/tests.csv", newline="") as stream:
    rows = list(csv.DictReader(stream))
for test in ("A", "A8"):
    pairs = {}
    for row in rows:
        arm = row["arm"]
        if row["test"] == test and float(row["amplitude"]) == 0.12 and arm in ("S", "A"):
            pair = pairs.setdefault(row["seed"], {})
            if arm in pair:
                raise ValueError("Duplicate measurement")
            pair[arm] = float(row["rmse_K"])
    if len(pairs) != 100 or any(set(pair) != {"S", "A"} for pair in pairs.values()):
        raise ValueError("Expected 100 complete pairs")
    for arm in ("S", "A"):
        error = median(pair[arm] for pair in pairs.values())
        print(f"Test {test}, exposure {arm}, median error {error:.2f} K")
    print("Lower error after rapid exposure:", sum(p["A"] < p["S"] for p in pairs.values()))
PY
```

| Duration of each light level | Median error after smooth cycles | Median error after rapid alternation | Pairs favoring rapid exposure |
|---|---:|---:|---:|
| One update | 6.52 K | 9.03 K | 0 of 100 |
| Eight updates | 6.47 K | 5.30 K | 100 of 100 |

Compare the medians to two decimal places and the counts exactly. The
[exposure records](src/daisyworld/data/ordering/histories.csv) give the errors
during the second exposure itself, 11.38 K and 15.45 K respectively. These are
medians of RMS errors at a different amplitude from the test.

## The same shades in different regions

In [the regional records](experiments/regions/data/placement.csv), select
`climate=shared` and `date=steady`, after 36 lifetimes of steady light. Pair
`moved=0` and `moved=1` by seed. The [intervention](experiments/regions/run.py)
randomly redistributes the same daisies across regions while keeping the planet's
distribution of shades fixed. Each region recruits parents locally.

All 100 populations have two planetary peaks (`planet_split=1`) in both arrangements.
In the original arrangement none halved the RMS error in two updates. After
redistribution all 100 did. Check `2 * two <= initial` directly for each row.
The error pools a brightening and a dimming of 12%. The result concerns the
location of the available variation under local recruitment.

## Repeating the simulation and testing an alternative

`python3 results/summarize.py` checks [22 selected results](results/selected.csv)
against archived observations in seconds. To regenerate Table S8 from seeds,
install the [recorded environment](README.md#reproduce-the-results) and choose a
new output directory. With four workers the following run took about two minutes
on the reference machine. Numerical results can vary across environments.

```sh
python3 src/daisyworld/ordering.py replay-order --workers 4
cmp src/daisyworld/data/ordering/histories.csv replay-order/histories.csv
cmp src/daisyworld/data/ordering/tests.csv replay-order/tests.csv
```

Both comparisons are silent on an exact match. If they differ, inspect the first
differing seed and the environment before interpreting the discrepancy. The
[experiment guide](EXPERIMENTS.md#simulation-options) gives the other commands
and identifies the longer runs, including the 39,600-run survey.

**A further test.** Both siblings in Table S8 had experienced the same first
exposure. A third copy kept under steady light from founding to the same age
would test whether either history helps relative to that baseline. Keep the
test sequences and starting age identical and report any histories that stop
reproducing. This comparison is a proposal.
