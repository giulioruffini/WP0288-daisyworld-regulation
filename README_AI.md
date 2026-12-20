# Checking the evidence for regulation in Daisyworld

**WP0288 · The evolution of regulation in Daisyworld**

Giulio Ruffini, Ricard Solé and Francesca Castaldo

Can competition among initially identical gray daisies produce a population that
corrects a change in planetary temperature? This guide covers the
[public model and simulated observations](README.md)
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
| Figures 5–6 | Does growth depend on the climate the daisies create? | In Figure 5 the fixed gray surface provides a reference. In Figure 6 the [step test](experiments/controls/data/consequence.csv) holds the planetary temperature term in growth at the value obtained with each population’s pre-step albedo. |
| Figure S1 and S1.4 | Can two groups persist while temperature swings worsen? | Figure S1 uses a 29% swing without noise. Select `series=sine` and compare `thermal` and `separate` in [the histories](experiments/temperature/data/histories.csv), as in [the plot](experiments/temperature/draw.py). All 100 pairs reproduce throughout. The separate [50% test](experiments/controls/coupled.py) in [S1.4](experiments/controls/data/coupled.csv) includes noise and permits pauses. |
| Figure 8 | At equal starting albedo, prior cycles reduced error after a change in light but increased it under steady light. | The [paired tests](experiments/paired/transfer.py) allow three updates with mutation before matching the means. In [the errors](experiments/paired/data/seeds.csv), select `matched=1` and compare the two columns within each of 83 pairs for each probe. |
| Figure 9 | How did the response change during exposure, withdrawal and replay? | The [longitudinal tests](experiments/learning/readings.py) allow ten updates without mutation and leave the means unmatched. The paired comparison includes 78 pairs, with 77 at lifetime 108. |
| Table S8 | Which exposure gives lower error when the test alternates rapidly or slowly? | [Worked check below](#the-duration-of-a-change-can-reverse-the-ranking). Both groups experienced cycles. |
| Figures 7 and S12 | Can two peaks persist after rapid regulation is lost? | [Placement experiment](#the-same-shades-in-different-regions). Distinguish the distribution across the planet from the variation available within each region. |
| Figure 10 and S4.12–S4.13 | Can different sequences of the same irradiances produce different responses at the same temperature? | [Nine exposure histories](experiments/training/), [per-population results](experiments/training/data/summary.csv) and [time order and entropy](#the-order-of-the-light-levels). The sensitivities are expected changes in albedo per kelvin. |
| Figure 11 and S4.12 | Does the same population regulate best on every light history? | [Data and definitions](experiments/training/README.md#seven-tests-on-copies), [fresh comparison](experiments/training/data/confirmation.csv) |
| Figure 12 and S5 | Can the light sequence be recovered from the albedo record? | [Albedo signs](src/daisyworld/binary.py), [codes and residual decoding](src/daisyworld/coding.py), [binary trials](src/daisyworld/data/gray/binary.csv) and [code lengths](src/daisyworld/results/gray/information.csv). Decoding past light and predicting future temperature are different tests. |
| Tables S14–S17 | Can recruitment in one region affect the next planetary temperature? Can an observer predict it? | [Regional interventions](experiments/regions/implicit.py) and [forecast errors](experiments/regions/data/scores.csv). The [forecast test](experiments/regions/score.py) scores an observer on new histories. It cannot establish that daisies compute an explicit forecast. |
| Figures S3–S4 | Does a split in mutation size imply a split in shade? | [Separate histograms](figures/mutation_profiles.pdf) and [joint histograms](figures/mutation_shade.pdf). The [replay guide](EXPERIMENTS.md#inherited-mutation-size) distinguishes the 72 confirmation runs from the two illustrated populations. Four occupied categories do not establish four separate populations. |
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

Figure 7 and Figure S12 restrict the comparison to the 70 histories with
uninterrupted reproduction. Figure 7 illustrates one of them (seed 323).
[The paired table](experiments/regions/organization.csv) has three rows per
seed. Compare the end of exposure (`cycles`), 36 lifetimes at mean light
(`steady`) and a shuffled copy of the latter (`mixed`). The global histogram
is identical only for the last two. The initial error and the errors one and
two updates later are in kelvin. The column `chi` measures the expected
change in albedo per kelvin of warming at the optimum. Divide the mixed
sensitivity by the unmixed one **within each seed** and take the median
(4.62). The ratio of the two medians estimates a different quantity.

The [calculation](experiments/regions/organization.py) checks this derivative
numerically. It also recomputes the trials with the planetary mean in the
local temperature formula during testing only (`planet_two` and
`planet_rapid`). The columns `H2` and `H50` describe a randomly drawn
daisy's shade in two classes or 50 bins. The corresponding
`_given_region` columns average the two regional entropies with weights
5/8 and 3/8. All entropies are in bits. To reconstruct the 70 histories
and check every row against the archive, choose a new output file and run

```sh
python3 experiments/regions/organization.py --replay replay-regions.csv --workers 4
```

## Competition, communication and the deadline

For the additional test in S6.3, the [regional table](experiments/competition/data/regions.csv)
uses 70 uninterrupted histories from the first batch and 62 from a repeat.
Select `rule=pair`, `reference=regional` and `time=360`. Each history has
only two fixed shades. Count `2 * two <= initial` before redistribution and
`2 * mixed_two <= initial` afterward. The totals are 60 and 132. Inspect
`within` for the 72 that recover. The two lineages still exist, but no
region has both. Switching to `reference=planetary` changes the offset
during the preceding 360 updates, with the original rule restored for the
test. All 132 then respond rapidly before redistribution.

For the intervention in S6.1, the 1,800 surviving altered western daisies differ by 0.69 in shade across the two copies. The 500 western births could offset at most 500 albedo units in total. The remaining difference in planetary mean albedo is at least 0.09275, more than the permitted range of 0.08872. [The width calculation](experiments/competition/western_check.py) gives equality at a half-width of about 9.147 K. Whether the east distinguishes the two signs and how strongly it responds are separate questions.

The [western intervention](experiments/competition/data/summary.csv)
in S6.1 uses all 200 starts, including pauses. The experimenter changes
only the west under constant light. Both trials must reach the temperature
band after **one** replacement update. Read `live` at `cycle46` and
`steady`. With the actual temperature, 198 pairs succeeded after cyclic
exposure and none after steady light. At both dates `E_sign_trials=400`
counts changes in the corrective direction in the east, two per pair.
`masked` uses the temperature a gray west would have produced.
`uniform` chooses parents uniformly in the east. Inspect `other` to see
what happens when the east receives the other trial’s temperature.

The [slope comparison](experiments/competition/data/slopes.csv) holds the
eastern population fixed at the start. Only the western mean changes to bring
the planetary temperature to the optimum. For each stage take the median
of the absolute values in `copy`. Divide the median for `cycle46` by the
median for `steady`. The ratio is 44.91. This derivative describes a small
change at the optimum. Use the paired observations above for the larger
changes, where some daisies lose all reproductive weight.

S5.7 asks whether the last reading tells us how quickly the planet can
correct another change. In [the tests on copies](experiments/competition/data/probes.csv)
compare `two` and `nine` with half of `onset` for each history. At interval
256 the counts are 0 and 106 out of 108. For the [endpoint records](experiments/competition/endpoints.py),
the original 108 populations experienced 84 distinct sequences. The
[original light sequences](src/daisyworld/inputs/words.csv) are indexed
by seed. Populations with the same seed shared their sequence across
exposure schedules and founder distributions. Drawing a new sequence
for each population gave 108 distinct sequences, one temperature
outside the band and no incorrect albedo signs.

## The order of the light levels

For [Figure 10](figures/training.pdf), compare the histories called `smooth`
and `alternating` in [the response table](experiments/training/data/summary.csv).
Pair them by seed and matching condition. The slope ratio for each pair is
`chi` in the alternating history divided by `chi` in the smooth one.
The median of the 48 ratios is 9.55 after matching each mean to founding
gray and 8.47 with the means obtained at the end of preparation. The
figure uses the first seed. These 48 pairs start from gray, whereas
the 100 pairs in Table S8 first share a history of smooth cycles.

Row F (`strong`) changes the nominal amplitude of D from 24% to 40%.
For each of D, E and F select `matched=1` and count rows with
`error2 <= error0 / 2` after a sustained change of 12% in either
direction. The counts are 0, 48 and 48. In the corresponding
population archives, `continued` reaches 6,000 updates in every
history of D and F and none of E. Keep these tests separate.
The plotted slope is 100 times `chi`, in percentage points per
kelvin. The marker in E is 100 times `bias` for seed 22001,
the expected change at the optimum in percentage points.

For [Figure 11](figures/tasks.pdf) first distinguish what varied while the
population evolved (`history`) from the later trial on a copy (`task`).
From [the test data](experiments/training/data/tasks.csv) select `matched=1`,
then take the median of `rms` for each history and task. Rank the nine
histories *within* each seed to check the reversal at eight versus four
updates per level. Do not rank the medians to count individual outcomes.
In [the fresh comparison](experiments/training/data/confirmation.csv)
one population stopped during exposure. It has four empty scores, so
only 47 of the 48 sets support a ranking of all nine populations.

For panels B and C, the zero on the horizontal axis is the first
temperature at the new light level, before any replacement under that
light. In [the observations by elapsed time](experiments/training/data/within_hold.csv)
the first hold is separate because it has no preceding switch.
Do not average the displayed medians to obtain the score of a full trial.

[The entropy calculation](experiments/training/entropies.py) samples a
light reading in time and a daisy in space. Check the histogram bin
widths and the sampling window before comparing the numbers. At full
amplitude the two periodic sources have the same block entropies for
all lengths. Their lag-one correlations have opposite signs. The
[noise experiment](experiments/training/sources.py) also compares
matched entropy rates for positive and negative correlations.

In the [replication](experiments/training/data/continuity.csv), use
seeds 23001 through 23096 and count histories with `completed=2340`
in each amplitude and correlation group. The first 48 seeds in each
group check the original observations. In [the exploratory table](experiments/training/data/sources.csv)
any positive `skipped` count puts the corresponding end state in the
variant that allows a pause in reproduction. The uninterrupted histories
are the appropriate denominator for statements about the main model
after exposure. To estimate the chance of finishing, keep all starts.

To vary only cycle length within a given thermal law in S1.4, group
[the matched histories](experiments/competition/data/rates.csv) by
`seed` and `period`. The 1,000- and 40-update periods correspond to
100 and 4 lifetimes. Each history has 400 lifetimes at the same
50% amplitude after the same time at rising amplitude. The sign of
`rms(coupled) - rms(isolated)` reverses between the two periods in
each of the 16 sets. Both populations still compete for vacant sites.

The [matched cycles](experiments/competition/data/counts.csv) in S1.5
form a different comparison. Use `bins=40` at `end=9030` and `end=18060`.
The label `cycles` counts cycles per 301 updates. In each block the 301
readings agree after sorting. Use `usual` for the most common number of
simultaneous groups. A terminal census or a histogram pooled over a cycle
answers a different question. The [slow controls](experiments/competition/data/slow.csv)
in S1.4 use 1,000 updates per cycle, a smaller swing and separate histories.
Compare `coupled` with `isolated`. The emission temperatures track nearly
equally well and the final values of `end_sd` differ by a factor of three.
Under `isolated` a surviving daisy keeps its temperature at fixed light.
Under `reference` the gray planet sets the temperature for reproduction,
but the color of a daisy relative to the living mean still matters.
Under `private` both terms refer to the fixed gray planet. These last
two controls preserve the original thermal contrast between shades.
Thermal isolation changes it.

## Relative advantage of rare shades

In S2.1 the [test lineage calculation](src/daisyworld/growth.py) takes the limit as the test frequency tends to zero. A new lineage with share `x` and weight `w` supplies a fraction `x*w / ((1-x)*mean + x*w)` of offspring at the recorded climate, where `mean` is the resident mean weight. Its slope at zero is `w/mean`. When resident weight is low, evaluating this tangent at `x=1/8000` can give a value above one. The [regression test](src/daisyworld/test_core.py) checks this difference in an archived environment. For `half_width=0.25` during the last 18 cycles, all three log multipliers are negative in each of 108 records. Both outer shades decline more slowly than gray.

## Temperature feedback and competition on one planet

[Table 3 and S7.4](experiments/disconnection/) compare six rules from identical founders. The [four columns of plots](figures/disconnection.pdf) give the distributions for steady light, permanent changes in opposite directions and two periods of sinusoidal light. The [measurement definitions](experiments/disconnection/README.md#observation-times) distinguish a final census from an average at the same phase over many cycles.

For the [timing test](experiments/disconnection/data/timing.csv), filter to `end=4400`, pair `model` and `own` by `light` and `seed` and divide `lag` by ten for lifetimes. Compare the amplitudes and delays before taking medians. The arm with the smaller temperature error changes albedo more and sooner in every pair. Isolation also changes the local thermal contrast, so this comparison alone cannot isolate feedback.

To read [Figure S14](figures/response_cycle.pdf), select `fast` and `phase=10` in [the phase averages](experiments/disconnection/data/cycle_phase.csv). The first quarter of a cycle ends at maximum irradiance. Average `error` across the 16 histories for each rule. These signed deviations at a single phase are 0.64 and 33.08 K for `model` and `own`. To recover the unsigned error in Table 3, average `mse` over every phase within each history, take its square root, then take the median over histories.

For the comparison at constant local contrast, select `linked` and `gray` in [the paired step trials](experiments/disconnection/data/paired.csv). Take the median `half_updates` and divide by ten. The fixed gray reference first halved the error at 3.5 lifetimes, the shared temperature at 5.75. Now use [the late observations](experiments/disconnection/data/windows.csv) with `end=4400`. Pair `down` and `up` by arm and seed. Take the square root of the mean of their two squared `rms` values within each pair, then the median across seeds. The corresponding late errors were 91.6 and 0.9 K. Inspect `signed_down` and `signed_up` to see which way the planet overshot.

Under `site` and `lottery`, the sequence of shades for a given seed is identical under the two steps. The first 500 lifetimes give little indication of how far these populations will drift. Compare [the early reading](experiments/disconnection/data/early.csv), the two intervals ending at 3,400 and 4,400 and [the extension to 44,400 lifetimes](experiments/disconnection/data/late_neutral.csv). In the [counts](experiments/disconnection/data/counts.csv) normalize each histogram by `8000 * samples` before comparing two phases. Calendar time and phase both matter.

## A lasting change in light and the duration of a test

[Figure S13](figures/step_distribution.pdf) shows the first 40 lifetimes of temperature and the final 1,000 lifetimes of shade frequencies in a 4,000-lifetime test. Use [the data guide](experiments/plateaus/) to distinguish the early response from the late distribution.

For the first crossing after brightening, filter [the independent measurements](experiments/plateaus/data/audit.csv) to `arm=coupled` and `sign=brighter`. Group by `start`, take the median of `first_half` and divide by ten to express the result in lifetimes. The medians are 27.6 from identical gray and 4.3 after prior steady exposure. For a third starting point use [the copies after cycles](experiments/plateaus/data/trained.csv). They took one update, or 0.1 lifetime. Compare the histograms using `distance_windows` and `distance_starts` in [the summaries](experiments/plateaus/data/average.csv). The [fixed-contrast test](experiments/plateaus/data/matched.csv) illustrates why the first crossing by itself cannot establish regulation.

For [the recorded climate](experiments/plateaus/data/recording.csv), select `trained=replay`, `match=mean` and pair by seed. Holding the albedo supplied to growth at its initial value gave the same error after one update as full feedback, a smaller error after two updates and a larger error after ten in every pair. The receiving population had grown under a recording supplied by another regulating population.

For [the extended cycles](experiments/plateaus/data/survival.csv), filter to `arm=continued`. Of 108 populations, 98 completed 120 cycles and 28 completed 1,200. Use [the same histories with waiting](experiments/plateaus/data/waiting.csv) to ask whether the thermostat persisted when the adults could wait for reproduction to resume. All 108 passed the two-update test at the end. These counts describe the observed durations.

## Repeating the simulation and testing an alternative

`python3 results/summarize.py` checks [225 selected results](results/selected.csv)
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
