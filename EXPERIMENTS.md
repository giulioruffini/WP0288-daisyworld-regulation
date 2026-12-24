# Reproducing the Daisyworld experiments

This guide follows the six figures, four tables and Algorithm 1 of WP0288 Draft 23 and the 21 figures and 21 tables of its supplement. All observations are simulated. [The setup instructions](README.md#reproduce-the-results) apply to every command below. The [claim guide](README_AI.md) gives worked checks and the conditions under which the comparisons hold.

## Article

| Reference | Comparison | Evidence and replay |
|---|---|---|
| [Figure 1](figures/setup.pdf), Algorithm 1, Table 1 | A daisy's temperature, the weights for choosing parents and the heat absorbed by the planet | [Model](src/daisyworld/switch.py), [gray founders](src/daisyworld/gray.py), [growth](src/daisyworld/growth.py), [diagram](experiments/figures/article_figures.py) |
| Table 2 | From 100 paired seeds to 200 runs, 108 completed exposures and the populations used in later tests | [Start register](experiments/regulation/exposure_starts.csv), [original status](src/daisyworld/data/gray/status.csv), [population check](experiments/regulation/cohorts.py) |
| [Figure 2](figures/polarization.pdf), Section 3.1 | Gradual and delayed increases in amplitude, the distribution of shades and the response to a sustained step | [Histories](src/daisyworld/data/gray/), [peak counts](experiments/fast_cycles/data/learning.csv), [step scores](experiments/fast_cycles/data/intact.csv), [polarization](experiments/figures/data/polarization_seed7.csv), [adult turnover](experiments/regulation/data/turnover.csv) |
| Sections 3.1, 4.3 and S5.7 | RMS temperature error and lossless descriptions of the same 540 readings on fixed gray and living surfaces | [Records](experiments/compression/data/records.csv), [coding protocol](experiments/compression/), [replay](experiments/compression/compare.py), [checks](experiments/compression/check.py) |
| Table 3 | Time to halve the error after each sustained change of ±12%, with mutation active | [Founders and steady light](experiments/plateaus/data/audit.csv), [two groups](experiments/plateaus/data/trained.csv), [medians](experiments/regulation/check_scores.py) |
| [Figure 3](figures/phase.pdf), Section 3.2 | Effects of cycle length, amplitude, starting diversity and mutation size | [Survey](src/daisyworld/phase.py), [counts](src/daisyworld/data/phase/seasonal_map.npz), [founder samples](src/daisyworld/inputs/figure_samples.npz), [denser sampling](experiments/checks/denser_sampling/), [interactive grid](figures/WP0288_irradiance.html) |
| Section 3.3 | Competition for sites, inheritance of a parent's site, and exposure to a recorded climate | [Four treatments](experiments/plateaus/recordings.py), [paired records](experiments/plateaus/data/recording.csv), [checks](experiments/regulation/check_scores.py) |
| [Figure 4](figures/restoration.pdf), Section 3.4, Table S2 | Communication during evolution and during the test, crossed at 30 phases of the same cycle | [Design](experiments/regulation/design.md), [histograms](experiments/regulation/data/shade_cycles.csv), [polarization](experiments/figures/data/polarization_cycles.csv), [cycle records](experiments/regulation/data/feedback_cycles.csv.gz), [eligible parents](experiments/regulation/data/eligibility.csv.gz), [independent replay](experiments/regulation/check_factorial.py) |
| Table 4A | Strict and lenient failures during three exposure schedules | [Histories](experiments/controls/data/histories.csv), [history replay](experiments/controls/replay.py), [counts](experiments/regulation/check_scores.py) |
| Table 4B | Failure after restoring competition or communication in a separate set of populations | [Definitions](experiments/persistence/), [29%](experiments/persistence/data/failure_0.36.csv.gz), [50%](experiments/persistence/data/failure_0.63.csv.gz), [replay](experiments/persistence/failure_modes.py) |
| [Figure 5A,B](figures/paired.pdf), Section 3.5 | Response to unfamiliar changes in light and to unchanged light in 83 pairs | [Pairs](experiments/paired/data/seeds.csv), [trials](experiments/paired/data/trials.csv.gz), [verification](experiments/paired/verify.py) |
| [Figure 5C,D](figures/course.pdf), Section 3.5 | Repeated tests at 63 dates in the 78 gradual histories that completed replay | [Measurements](experiments/learning/data/course.csv.gz), [analysis](experiments/learning/check.py), [independent checks](experiments/studies/learning_curve/) |
| Sections 2.6 and 3.6, [Figure 6](figures/machine.pdf) | Health, death and bare ground in the demographic extension, the persistence score and what survives as daisies are replaced | [Rules and files](experiments/healthy_life/), [planets](experiments/healthy_life/data/planets.csv), [main model under the same light](experiments/healthy_life/data/readouts.csv), [checks](experiments/healthy_life/check.py) |

In Table 3, select `arm=coupled` and use `start=direct` for identical founders or `start=grown` for one group raised in steady light. Take the median of `first_half` for each sign in the 16 populations in each condition. Divide by ten to express updates in mean lifetimes. In the common test of Sections 2.4 and S4.14, mutation is suspended. The error there combines the two signs at a specified date.

The [figure guide](experiments/figures/) gives the individual plotting commands and the distinction between two peaks and the polarization index. The directories under [model data](src/daisyworld/data/) distinguish identical gray founders (`gray/`) from the comparison with founders drawn from a narrow range of shades. Some files use `generation` for one update and `seasonal` for periodic irradiance.

## Supplement

| Reference | Measurement | Files |
|---|---|---|
| S1.1–S1.3, Table S1 | Exposure, interruptions and the disappearance of marked adults | [Sunlight and evolution](src/daisyworld/switch.py), [turnover](experiments/regulation/turnover.py), [first interruptions](experiments/regulation/data/interruptions.csv) |
| S1.4, [Figure S1](figures/temperature.pdf), Table S2 | Effect of the temperature signal, initial preparation and phase | [Original histories](experiments/temperature/data/histories.csv), [three preparations](experiments/regulation/data/feedback_history.csv), [phase measurements](experiments/regulation/data/feedback_phases.csv), [sustained steps](experiments/regulation/data/feedback_steps.csv.gz) |
| S1.4, fixed temperature | When the planetary temperature used for reproduction stays at 295.5 K, the same mutation draws give the same final population under all three light amplitudes. | [Paired histories](experiments/controls/data/coupled.csv), [simulation](experiments/controls/coupled.py), [independent replay without irradiance](experiments/temperature/optimum.py) |
| S1.4, noisy trials | Which populations reached testing, and which of their starting phases allowed regulation | [Exposure](experiments/compression/data/interruptions.csv), [all trials](experiments/compression/data/after.csv.gz), [summary](experiments/compression/data/after_summary.csv), [independent replay](experiments/compression/check_after.py) |
| S1.4, continued cycles and limited cover | Length of the response, shortages of births and the distinction between number and surface area | [Forty cycles](experiments/regulation/long_starts.py), [birth limit](experiments/regulation/cover_test.py), [prescribed cover](experiments/regulation/surface_area.py), [records](experiments/regulation/data/) |
| S1.5–S1.9, [Figure S2](figures/limits.pdf), [Figure S3](figures/response.pdf) | Period, ordering, interrupted reproduction, response limits and optical reassignment | [Controls](experiments/controls/), [ordering](experiments/competition/exposure.py), [survey tests](experiments/regulation/data/survey_tests.csv), [assignment](experiments/local_cooling/) |
| S1.10, Table S3 | Additional rules under abrupt onset | [Pilot](experiments/studies/beyond/), [paired repeats](experiments/extensions/) |
| S1.11, Table S4, [Figure S4](figures/mutation_profiles.pdf), [Figure S5](figures/mutation_shade.pdf) | Inheritance of mutation size and its relation to shade | [Exploratory histories](experiments/studies/mutator/), [confirmation](experiments/modifier/), [individual counts](experiments/modifier/final_profiles.npz) |
| S2, [Figure S6](figures/growth.pdf), Tables S5–S6 | Growth of rare shades and local temperature differences | [Growth](src/daisyworld/growth.py), [intermediate shades](experiments/controls/fitness.py), [optical tests](experiments/regulation/data/optical_trials.csv.gz), [single vacancy](experiments/alignment/) |
| S3 | Opposing changes in albedo under fixed cover | [Finite-site tests](src/daisyworld/test_core.py), [response](src/daisyworld/response.py), [cover](experiments/fast_cycles/cover.py) |
| S4.1–S4.5, [Figure S7](figures/separation.pdf), [Figure S8](figures/recovery.pdf), [Figure S9](figures/deadlines.pdf), Table S7 | Acquisition, loss and recovery at different deadlines | [Timing](src/daisyworld/response_times.py), [dates](experiments/regulation/data/deadline_dates.csv), [recovery](experiments/recovery/), [additional starts](experiments/studies/more_starts/) |
| S4.6–S4.8, Tables S8–S9 | Period and order of light levels | [Period tests](experiments/timing/), [replay](src/daisyworld/ordering.py), [ordered sequences](src/daisyworld/data/ordering/) |
| S4.9–S4.11, Table S10 | Entry conditions, lineages and rapid cycles | [Binary trials](src/daisyworld/binary.py), [rapid cycles](experiments/fast_cycles/residual.py), [preparation](experiments/fast_cycles/intact.py), [checks](experiments/fast_cycles/check_clocks.py), [prior histories](experiments/dynamics/) |
| S4.12–S4.13, [Figure S10](figures/training.pdf), [Figure S11](figures/tasks.pdf) | Response after nine histories, seven tasks and the entropy of light | [Design](experiments/training/), [responses](experiments/training/data/summary.csv), [scores](experiments/training/data/tasks.csv), [hold times](experiments/training/data/within_hold.csv), [confirmation](experiments/training/data/confirmation.csv), [entropy](experiments/training/entropies.py) |
| S4.14, Table S11 | Matched errors at onset and after one, two and nine updates | [Censuses](experiments/regulation/data/lifetimes.csv.gz), [transfer](experiments/regulation/data/matched_transfer.csv.gz), [replay](experiments/regulation/replay_evidence.py) |
| S5.1–S5.8, [Figure S12](figures/reconstruction.pdf), [Figure S13](figures/regulator.pdf), Table S12 | Recovery of binary light levels, entropy and code lengths | [Records](src/daisyworld/results/gray/information.csv), [codec](src/daisyworld/coding.py), [feedback](src/daisyworld/regulator.py), [observation timing](experiments/intervals/), [matched codes](experiments/compression/data/paired.csv) |
| S5.9–S5.12, [Figure S14](figures/levels.pdf), [Figure S15](figures/returns.pdf), Tables S13–S15 | Partial feedback and identification of several light levels | [Feedback controls](experiments/controls/), [multiple levels](experiments/levels/), [counts](experiments/level_counts/) |
| S6.1–S6.2, [Figure S16](figures/communication.pdf), Tables S16–S17 | Western changes and eastern recruitment | [Interventions](experiments/competition/), [trials](experiments/competition/data/trials.csv.gz), [sensitivity](experiments/competition/sensitivity.py) |
| S6.3–S6.6, [Figure S17](figures/regions.pdf), [Figure S18](figures/organization.pdf), Tables S18–S19 | Placement of the same shades, forecasting and the response to a local signal | [Regional register](experiments/regulation/regional_starts.csv), [paired measurements](experiments/regions/organization.csv), [steps](experiments/regulation/data/regional_steps.csv), [forecasts](experiments/regions/score.py), [recruitment](experiments/regions/implicit.py) |
| S7.1–S7.3, [Figure S19](figures/step_distribution.pdf) | Permanent steps, recorded climates and repeated cycles | [Protocol](experiments/plateaus/), [population distributions](experiments/plateaus/data/densities.npz), [continuations](experiments/plateaus/cycles.py) |
| S7.4, Table S20, [Figure S20](figures/response_cycle.pdf) | Six rules for assigning parents and the timing of the response | [Rules](experiments/disconnection/), [table](experiments/disconnection/data/table.csv), [distributions in the table](figures/disconnection.pdf), [cycle averages](experiments/disconnection/data/windows.csv), [final censuses](experiments/disconnection/final_census.pdf) |
| S8, Table S21, [Figure S21](figures/healthy_life.pdf) | Persistence score, its proxies in the main model, endurance, slow cycles, health at birth and supply of seeds | [Simulation](experiments/healthy_life/simulate.py), [second program](experiments/healthy_life/independent.py), [terms along the main histories](experiments/healthy_life/histories.py), [records](experiments/healthy_life/data/) |

Section S5.4 separates what the final population records about the incoming light from what the outgoing light reveals beyond it. Adding the reflected and emitted fluxes recovers the incident flux, even on a barren planet. The experiments in S5.7 measure the code length of the temperature record alone.

## The organization of the response

The [competition experiments](experiments/competition/) include the slow feedback controls and matched histories in S1.4–S1.5, the test on copies of the two-level histories in S5.8, and the regional interventions in S6.1, S6.3 and S6.6. The [small western changes](experiments/competition/sensitivity.py) in S6.1 measure how a change in one region alters the expected response in the other. The [numerical checks](experiments/competition/check.py) also compare the derivative of the potential in S2.4 with independent integration. The fixed-light identity applies to continuous selection with exact inheritance. The simulation uses finite replacement steps.

## Inherited mutation size

The main model fixes the standard deviation of an offspring’s change in albedo at 0.008. In S1.11 the parent passes on this standard deviation with a small multiplicative copying error. We call the inherited standard deviation the mutation size. Reproductive weight still depends only on local temperature.

[Across four successive regimes](experiments/studies/mutator/across.py), the same 12 random streams compare inheritance with eight fixed sizes under each of two albedo rules. We take the root mean square deviation from 295.5 K over the second half of each stage. The pooled error uses the individual readings from all four halves, so longer stages have more weight. The best fixed size minimizes the median pooled error over the schedule. Some fixed treatments needed pauses in recruitment. Every treatment displayed in Table S4 reproduced continuously.

[The confirmation](experiments/modifier/confirm_hybrid.py) compares a mixture of two periods with a single slow cycle at the same root mean square variation in light and with a larger single cycle. A sustained split requires two sufficiently separated peaks at 90% or more of the last 1,800 updates. The [four-category comparison](experiments/studies/mutator/four_detail.py) instead counts combinations of albedo and mutation size at 24 dates. Occupying all four categories is insufficient evidence of four distinct populations.

[Figure S4](figures/mutation_profiles.pdf) shows the distributions of the two traits separately. In each column the same 24 populations supply the upper and lower histograms. The census follows the last replacement at 1,200 lifetimes. The [counts](experiments/modifier/final_profiles.npz) have one row per population and history, in the order of [the confirmation](experiments/modifier/confirm_hybrid.csv). The 30 mutation-size bins have equal widths in log space between 0.001 and 0.2. The 40 albedo bins have equal widths between zero and one. A peak near the upper limit on mutation size depends on that limit. The result on persistence uses measurements before replacement throughout the final 180 lifetimes, a different observation from this last census.

[Figure S5](figures/mutation_shade.pdf) follows two individual populations from the exploratory experiments. In A and C the amplitudes are both 0.315 in units of reference irradiance, 25% of the mean. This is the first [reflected run](experiments/studies/mutator/robust.csv) with both periods, seed 0. In B and D the amplitudes are 0.504 and 0.14, or 40% and about 11%. We show the first [run meeting both criteria](experiments/studies/mutator/four_detail.csv) at all 24 sampling times, seed 1. Six of 12 runs passed. The two examples use separate draws. Neither contributes to Figure S4.

The [replay](experiments/modifier/split_course.py) records one census every ten updates before replacement. It reproduces both original numerical summaries and checks all 8,000 pairs of traits at each of four times against the [equal-amplitude](experiments/studies/mutator/robust.npz) and [unequal-amplitude](experiments/studies/mutator/four_example.npz) snapshots. The [plotting code](experiments/figures/supplement_early.py) uses the [time courses](experiments/modifier/split_course.npz) and the snapshots. In each joint histogram the cells sum to 100%. The lines above it sum to 100% separately for each mutation-size group. The phase labels refer to the slow component.

[The readout](experiments/modifier/readout.py) fixes an observer’s threshold using earlier runs and evaluates it on fresh populations. The reported binary comparison is between mixed light and the matched slow sinusoid. A fixed rule can lose accuracy while the two ranges remain disjoint. The [checks](experiments/modifier/summary.py) verify the table, all paired rankings, the sustained splits and the classifications at withdrawal and afterward.

## Simulation options

Run the following from the repository root. Choose a new output directory each time. The default checks take minutes on the machine used for the calculations. The survey is the largest batch, with 990 settings and 40 starts per setting. It can take many hours. The program does not download inputs.

| Command | Scope in addition to the default checks |
|---|---|
| `python3 reproduce.py --evolution --out output-evolution` | Replay polarization, marked adults, common steps, optical and regional assignments, Figure 4, Table 4B, Table S2, prolonged trials, limited births, surface cover, coding and noisy trials. Check the simulations against independent ancestry and coding calculations. |
| `python3 reproduce.py --full --out output-full` | Include `--evolution` and `--independent`, both founder treatments, and the ordering and regional simulations. |
| `python3 reproduce.py --independent` | Replay the response histories, exposure tests, observation timing and the initial screen of irradiance levels using independent checks |
| `python3 reproduce.py --map sample` | Recompute the histograms, 96 founder comparisons on the original grid and six specified survey cells |
| `python3 reproduce.py --map all` | Repeat the 39,600 trials of Figure 3F in place of the six-cell sample |
| `python3 experiments/checks/denser_sampling/dense.py founders NEW.npz` | Recompute the 960 founder comparisons plotted in Figure 3E on the finer grid. Use a new output file. |
| `python3 reproduce.py --simulate profiles --out output-p` | Repeat the 72 histories in Figure S4 and the two illustrated histories in Figure S5 from seed. Check the counts and the eight snapshots. |
| `python3 reproduce.py --simulate modifiers --out output-m` | Regenerate the changing-climate, four-category, single-cycle, mixed-cycle and withdrawal comparisons in S1.11 |
| `python3 reproduce.py --simulate learning extensions --out output-l` | Regenerate the repeated tests, additional starts and the pilot in S1.10 |
| `python3 reproduce.py --simulate feedback levels controls --out output-f` | Regenerate the thermal and recovery experiments, multiple irradiance levels and robustness checks |
| `python3 reproduce.py --simulate training --out output-t` | Repeat the pilot, Figure S10, the white and correlated light experiments and the independent check of uninterrupted reproduction |
| `python3 reproduce.py --simulate tasks --out output-tasks` | Test the archived populations, repeat the comparison of four and eight updates from new founders and reproduce the time course. Add `training` after `tasks` to regenerate the original populations too. |
| `python3 reproduce.py --simulate competition --out output-c` | Regenerate the slow feedback controls, reordered cycles, regional interventions, two-level tests and independent western replay |
| `python3 reproduce.py --simulate plateaus --out output-duration` | Repeat the steps, the recorded-climate comparison and long continuations, check the population distributions and solve the deterministic balance. |
| `python3 reproduce.py --simulate disconnection --out output-sites` | Repeat the six parent rules in Table S20, including the neutral histories to 44,400 lifetimes, and check the table, distributions and response delays. |
| `python3 reproduce.py --simulate healthy_life --out output-h` | Repeat every planet of the demographic extension in Table S21, Figure S21 and S8, the second program and the terms along the main histories. |
| `python3 reproduce.py --simulate all --out output-s` | Run all batches listed under `--simulate`. The phase survey and `--full` are separate options. |

[simulate.py](simulate.py) lists the individual commands and their input dependencies. An additional batch can start from an archived state that was generated in an earlier experiment. The main replay checks the original outputs against those states. [SHA256SUMS](results/SHA256SUMS) covers simulated records, inputs, numerical summaries and the print figures. Some scripts exercise optional controls beyond the printed comparisons.

### Reproducing Table S10

From the repository root, choose new output directories for the two simulations. The third command prints the five rows and checks each history against a separate replay.

```sh
python3 experiments/fast_cycles/residual.py cycles
python3 experiments/fast_cycles/intact.py prepared
python3 experiments/fast_cycles/check_clocks.py --table-s10 cycles/residual.csv prepared/intact.csv
```

The first command measures the temperature swings during exposure and counts the peaks in the final shade distribution. In `cycles/residual.csv` select `kind=direct` and `phase=0`. The second command replays the histories, checks their final mean and spread against the archive and lets each copy reproduce for ten updates at mean irradiance without mutation. In `prepared/intact.csv` a population passes the step test when `error2 <= error0/2`. Join the two tables by `seed` and `condition`, omitting the training rows. The errors in `residual.csv` refer to different preparations.

For example, `year` and `decade` denote periods of one and ten updates with a swing of 29% of mean irradiance. Their median errors after two updates of the step test are 1.97 and 1.68 K, respectively. [The independent check](experiments/fast_cycles/check_clocks.py) compares the archived prepared tests with a second implementation for each population. The period labels in the files set no time scale in years.

### Light and mutation inputs

Two computers can generate the same sequence of random choices yet differ in the last bit of a daisy's albedo. A checksum of 8,000 albedos then differs even if only one shade changed. We keep the original checksums and verify the external inputs before using them.

The [input generator](src/daisyworld/exposure_inputs.py) uses the seeds, the number of sites and the replacement schedule. The [input file](src/daisyworld/inputs/exposure.npz) contains one sine wave sampled over 46 cycles and the positions and values of the standard normal draws beyond 3.5 standard deviations in either direction. The last bit of some of these draws differed between macOS and Linux. The file records 205,575 of 441,600,000 mutation draws across 400 streams. Founders with an initial spread use a single rounding of the product and sum in the normal draw.

Run `python3 src/daisyworld/exposure_inputs.py --workers 4` to repeat this check independently of the population model. It compares all 1,380 sine values to within `2e-15`, requires every tail position to match and allows at most four units in the last place for a tail value. The replay uses the archived precision of these inputs. It computes all births, deaths and temperatures from the model. The same check runs under `--evolution` and `--full`.

To record the native inputs of another machine without changing the references, use `python3 src/daisyworld/exposure_inputs.py --out local-inputs.npz`. The [input tests](src/daisyworld/test_exposure_inputs.py) check the order of the draws and reject discrepancies beyond the stated limit.

In the [independent timing check](experiments/intervals/check_readings.py), we compare 276,480 pairs of planetary albedo and temperature readings with the archive. A calculated value and its archived value must be equal or adjacent floating-point numbers. Every albedo must fall on the same side of the reference shade, and every temperature must fall in the same class. The program reports how many values differ by one rounding step. It also checks the light sequence and the mean shade at the start of each subsequent interval exactly.

### Computing resources

The accelerated simulations use C++17 and shared libraries. Time-consuming batches may use a fixed number of workers even when `--workers` is supplied.

## Diagrams

The [article renderer](experiments/figures/article_figures.py) and [supplement renderer](experiments/figures/supplement_figures.py) use Matplotlib. The default command also produces two auxiliary diagrams from the [supplied artwork](experiments/figures/diagnostics/). To rebuild those two diagrams from source, install librsvg with `rsvg-convert`, Fontconfig and a TeX distribution with `kpsewhich`, IBM Plex Sans Condensed and STIX Two Text. Verify that `kpsewhich IBMPlexSansCondensed-Regular.otf` and `kpsewhich STIXTwoText-Regular.otf` each return a font path. Run `python3 reproduce.py --redraw-artwork --out output-art`.

To combine the main replay with every simulation batch, all survey settings and the optional artwork, run `python3 reproduce.py --full --map all --simulate all --redraw-artwork --out output-all`. This is a separate, much longer calculation. Record the command and revision when reporting a result.
