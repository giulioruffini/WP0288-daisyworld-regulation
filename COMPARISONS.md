# Additional comparisons in the supplement

These checks use the same [environment](README.md#reproduce-the-results) as the [article checks](README_AI.md). The duration of a change, the placement of competitors and the date of observation can each affect the ranking of two populations.

## The duration of a change can reverse the ranking

In Table S9 all 100 populations first experienced smooth cycles. One copy of each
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

Figure S17 and Figure S18 restrict the comparison to the 70 histories with
uninterrupted reproduction. Figure S17 illustrates one of them (seed 323).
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

For [Figure S10](figures/training.pdf), compare the histories called `smooth`
and `alternating` in [the response table](experiments/training/data/summary.csv).
Pair them by seed and matching condition. The slope ratio for each pair is
`chi` in the alternating history divided by `chi` in the smooth one.
The median of the 48 ratios is 9.55 after matching each mean to founding
gray and 8.47 with the means obtained at the end of preparation. The
figure uses the first seed. These 48 pairs start from gray, whereas
the 100 pairs in Table S9 first share a history of smooth cycles.

Row F (`strong`) changes the nominal amplitude of D from 24% to 40%.
For each of D, E and F select `matched=1` and count rows with
`error2 <= error0 / 2` after a sustained change of 12% in either
direction. The counts are 0, 48 and 48. In the corresponding
population archives, `continued` reaches 6,000 updates in every
history of D and F and none of E. Keep these tests separate.
The plotted slope is 100 times `chi`, in percentage points per
kelvin. The marker in E is 100 times `bias` for seed 22001,
the expected change at the optimum in percentage points.

For [Figure S11](figures/tasks.pdf) first distinguish what varied while the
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

[Table S20 and S7.4](experiments/disconnection/) compare six rules from identical founders. The [four columns of plots](figures/disconnection.pdf) give the distributions for steady light, permanent changes in opposite directions and two periods of sinusoidal light. The [measurement definitions](experiments/disconnection/README.md#observation-times) distinguish a final census from an average at the same phase over many cycles.

For the [timing test](experiments/disconnection/data/timing.csv), filter to `end=4400`, pair `model` and `own` by `light` and `seed` and divide `lag` by ten for lifetimes. Compare the amplitudes and delays before taking medians. The arm with the smaller temperature error changes albedo more and sooner in every pair. Isolation also changes the local thermal contrast, so this comparison alone cannot isolate feedback.

To read [Figure S20](figures/response_cycle.pdf), select `fast` and `phase=10` in [the phase averages](experiments/disconnection/data/cycle_phase.csv). The first quarter of a cycle ends at maximum irradiance. Average `error` across the 16 histories for each rule. These signed deviations at a single phase are 0.64 and 33.08 K for `model` and `own`. To recover the unsigned error in Table S20, average `mse` over every phase within each history, take its square root, then take the median over histories.

For the comparison at constant local contrast, select `linked` and `gray` in [the paired step trials](experiments/disconnection/data/paired.csv). Take the median `half_updates` and divide by ten. The fixed gray reference first halved the error at 3.5 lifetimes, the shared temperature at 5.75. Now use [the late observations](experiments/disconnection/data/windows.csv) with `end=4400`. Pair `down` and `up` by arm and seed. Take the square root of the mean of their two squared `rms` values within each pair, then the median across seeds. The corresponding late errors were 91.6 and 0.9 K. Inspect `signed_down` and `signed_up` to see which way the planet overshot.

Under `site` and `lottery`, the sequence of shades for a given seed is identical under the two steps. The first 500 lifetimes give little indication of how far these populations will drift. Compare [the early reading](experiments/disconnection/data/early.csv), the two intervals ending at 3,400 and 4,400 and [the extension to 44,400 lifetimes](experiments/disconnection/data/late_neutral.csv). In the [counts](experiments/disconnection/data/counts.csv) normalize each histogram by `8000 * samples` before comparing two phases. Calendar time and phase both matter.

## A lasting change in light and the duration of a test

[Figure S19](figures/step_distribution.pdf) shows the first 40 lifetimes of temperature and the final 1,000 lifetimes of shade frequencies in a 4,000-lifetime test. Use [the data guide](experiments/plateaus/) to distinguish the early response from the late distribution.

For the first crossing after brightening, filter [the independent measurements](experiments/plateaus/data/audit.csv) to `arm=coupled` and `sign=brighter`. Group by `start`, take the median of `first_half` and divide by ten to express the result in lifetimes. The medians are 27.6 from identical gray and 4.3 after prior steady exposure. For a third starting point use [the copies after cycles](experiments/plateaus/data/trained.csv). They took one update, or 0.1 lifetime. Compare the histograms using `distance_windows` and `distance_starts` in [the summaries](experiments/plateaus/data/average.csv). The [fixed-contrast test](experiments/plateaus/data/matched.csv) illustrates why the first crossing by itself cannot establish regulation.

For [the recorded climate](experiments/plateaus/data/recording.csv), select `trained=replay`, `match=mean` and pair by seed. Holding the albedo supplied to growth at its initial value gave the same error after one update as full feedback, a smaller error after two updates and a larger error after ten in every pair. The receiving population had grown under a recording supplied by another regulating population.

For [the extended cycles](experiments/plateaus/data/survival.csv), filter to `arm=continued`. Of 108 populations, 98 completed 120 cycles and 28 completed 1,200. Use [the same histories with waiting](experiments/plateaus/data/waiting.csv) to ask whether the thermostat persisted when the adults could wait for reproduction to resume. All 108 passed the two-update test at the end. These counts describe the observed durations.

## Repeating the simulation and testing an alternative

`python3 results/summarize.py` checks [271 selected results](results/selected.csv)
against archived observations in seconds. To regenerate Table S9 from seeds,
install the [recorded environment](README.md#reproduce-the-results) and choose a
new output directory. With four workers the following run took about two minutes
on the reference machine. Numerical results can vary across environments.

```sh
python3 src/daisyworld/ordering.py replay-order --workers 4
python3 src/daisyworld/tables.py src/daisyworld/data/ordering/histories.csv replay-order/histories.csv
python3 src/daisyworld/tables.py src/daisyworld/data/ordering/tests.csv replay-order/tests.csv
```

Each comparison reports the largest rounding difference. Counts, labels and
population checksums must match exactly. If a comparison fails, inspect the
first differing seed and check the [inputs](EXPERIMENTS.md#light-and-mutation-inputs). The
[experiment guide](EXPERIMENTS.md#simulation-options) gives the other commands
and identifies the longer runs, including the 39,600-run survey.

**A further test.** Both siblings in Table S9 had experienced the same first
exposure. A third copy kept under steady light from founding to the same age
would test whether either history helps relative to that baseline. Keep the
test sequences and starting age identical and report any histories that stop
reproducing. This comparison is a proposal.
