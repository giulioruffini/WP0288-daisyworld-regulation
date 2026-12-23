# Selection during evolution and correction during a test

A change in the distribution of shades alters how much sunlight the planet absorbs. That change can affect the reproductive success of every daisy. To measure what a population acquired through this interaction, [Figure 4](../../figures/restoration.pdf) compares populations that evolved under different rules and then faced the same test. Changing the rule *during the test* answers a separate question about how the evolved population uses feedback.

## The histories and the starting phases

The [temperature histories](../temperature/data/histories.csv) use the same 100 seeds, 12001 through 12100, under each rule. Select `series=sine` for the smooth cycles with amplitude 29% of mean irradiance. Each population starts with 8,000 identical gray daisies. Competition operates in all three treatments. The temperature used to measure planetary error always depends on the living surface.

| Rule for choosing parents | Planetary temperature in the growth rule | Reference for the daisy's local temperature offset |
|---|---|---|
| `closed` | Living surface | Current mean albedo |
| `separate` | Fixed gray surface | Founding gray albedo |
| `thermal` | Living surface | Founding gray albedo |

After each replacement in cycle 46 we save the 8,000 albedos. Each of the 30 states starts a separate test. Sunlight continues from that phase, mutation stops and the daisies compete immediately. A given pair receives the same draws for vacancies and parent choice. The population contributes 30 related observations. The tests never pool the daisies from different planets.

The [design](design.md) distinguishes this comparison from the exploratory tests of prepared populations. [Factorial replay](factorial.py) reconstructs the histories and the subsequent tests. [An independent implementation](check_factorial.py) follows site ancestry and checks temperatures, phases and individual histogram bins.

## Reproduction and temperature error

One update replaces 800 daisies. A daisy with zero reproductive weight cannot be a parent at that update. Parents are sampled with replacement, so a single eligible daisy can supply all 800 offspring. This happened at seed 12046, phase 14 after restoration. The simulation tests the total weight *before* removing any adults. When it falls below 10⁻⁹ the replacement fails. In every such interruption here, all weights were zero.

An uninterrupted cycle has 30 replacements. A successful test also requires a smaller root mean square (RMS) error from 295.5 K than fixed gray under the same light. Under these criteria, the [eligibility register](data/eligibility.csv.gz) gives the following counts for Table S2.

| Communication during evolution | At test | First cycle completed | First cycle successful | Second cycle completed |
|---|---|---:|---:|---:|
| On | On | 3,000 | 3,000 | 3,000 |
| Off | On | 1,588 | 1,588 | 1,588 |
| On | Off | 3,000 | 0 | 3,000 |
| Off | Off | 3,000 | 0 | 3,000 |

Every population raised without communication passed at 14 to 17 of the 30 phases when communication returned. At all 1,412 failed starts the very first replacement was impossible. All daisies were too hot at 982 starts and too cold at 430. [Table 4B](../persistence/) uses a separately seeded experiment. Its corresponding count is 1,413.

Among the 1,588 starts completed by both members of a pair, the restored population had the smaller error in 1,580. For a comparison of populations, retain the same starts for both members, pool squared errors over those starts within each population and take the square root. The medians across the 100 populations were 7.2 K and 6.3 K in the first two cycles after restoration. Their partners had a median error of 11.3 K in both cycles. These conditional errors omit the failed starts.

The register distinguishes a completed cycle, a failed cycle and a cycle never reached. Columns `n01` through `n30` count eligible parents. Only completed cycles have an `rms_if_completed`. Later readings after a missed replacement assume adults can wait while the light changes. The register keeps this calculation in `rms_continuation`. The [offline reader](eligibility_report.py) separates those observations and exports each condition as a CSV. From the repository root, run

```sh
python3 experiments/regulation/eligibility_report.py --out output/reproduction.html
```

In the [cycle records](data/feedback_cycles.csv.gz), bit `j` in `miss1` or `miss2` marks a missed replacement at update `j`, counting from zero within that cycle. Phase 30 ends the last dim half-cycle. The [step records](data/feedback_steps.csv.gz) give physical temperatures at 0, 1, 2 and 9 elapsed updates and the number of completed replacements in each direction. At constant light a stationary surface may have a measurable temperature after nine intervals even when it could never complete nine replacements.

## Distribution of shades and adult turnover

The [shade histograms](data/shade_cycles.csv) pool 30 readings before replacement across 100 populations per cycle and condition. The 100 bins have width 0.01 and the last includes albedo 1. The [polarization index](../figures/polarization.py) is calculated on each population separately before averaging the 30 readings and taking the median across populations. A pooled histogram cannot recover these medians.

The [main exposure register](exposure_starts.csv) traces 100 pairs under gradual and delayed increases to 50% amplitude with fluctuating sunlight. Of the 200 histories, 83 gradual and 25 delayed histories completed exposure. In the [turnover replay](turnover.py) we mark the adults present at the beginning of cycle 29. A replacement removes a mark even if the offspring has the same shade. [The last marked adult](data/turnover.csv) disappeared after 72–142 updates in the gradual histories and 76–117 in the delayed histories. In each of the 108 histories, the living surface kept temperature closer to the optimum than fixed gray over the final nine cycles.

## Other comparisons

| Evidence | Selection and interpretation |
|---|---|
| [Forty cycles](data/long_starts.csv.gz) and [five periods](data/period_starts.csv.gz) | [The replay](long_starts.py) samples six phases per pair in the longer test. Of 600 starts, 288 failed and 312 continued in both mutation conditions. With mutation active the medians coincided to two decimal places at cycle 19. With exact inheritance the difference persisted through cycle 40. The period comparison uses 20 new pairs and ten starts per pair at each period. |
| [Limited births](data/cover_histories.csv) and [subsequent trials](data/cover_trials.csv) | In this [alternative model](cover_test.py), births can fall short of deaths and empty sites remain gray. During the first test cycle the population shrank in 342 of 600 restored starts when the birth limit applied only at test, and 133 of 240 when it applied from founding. None of their partners shrank during that cycle. |
| [Surface area](data/surface_area.csv) | A [separate experiment](surface_area.py) varies the fraction of the surface covered while holding the sample of adults fixed. Algorithm 1 keeps the whole planet covered. |
| [Noisy trials](../compression/data/after.csv.gz) | [The exposure register](../compression/data/interruptions.csv) identifies histories that stopped before testing. Compare paired accuracy only where both tests finished. |
| [Figure S1](../../figures/temperature.pdf) | [History replay](feedback_history.py) and [independent check](check_feedback_history.py) compare three preparations using [step records](data/feedback_history.csv) and [phase records](data/feedback_phases.csv). |
| [Common steps](data/lifetimes.csv.gz) and [dates of loss](data/deadline_dates.csv) | [Deadlines](deadlines.py) distinguish the loss of rapid correction from the later merger of the two peaks. The [interruption log](data/interruptions.csv) records the first missed replacement during exposure and replay. The `prep` field in the step table records preparation. |
| [Optical assignments](data/optical_trials.csv.gz) | [The ancestry check](check_optical.py) stops at the first missed replacement. Reversing the assignment left no ninth score. |
| [Transfer](data/matched_transfer.csv.gz) | Compute RMS error separately over 32 changes in light and 16 unchanged trials. |
| [Regional register](regional_starts.csv) and [regional steps](data/regional_steps.csv) | Keep the 70 uninterrupted histories of the first batch distinct from the 62 of the replication. Some interventions appear only in the first batch. |
| [Survey tests](data/survey_tests.csv) | The six-period extension follows 240 populations through preparation and retains failed replacements. |

[The population check](cohorts.py) matches the registers to the original observations. [The score check](check_scores.py) verifies the paper's comparisons. [The replay](replay_evidence.py) reconstructs the optical, acquisition, transfer, regional and survey measurements. All three are included in the [reproduction commands](../../EXPERIMENTS.md#simulation-options).
