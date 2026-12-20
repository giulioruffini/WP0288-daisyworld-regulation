# Reproducing the Daisyworld experiments

The [main model](src/daisyworld/switch.py) computes the planetary mean albedo, the radiative equilibrium temperature, each daisy’s temperature and its reproductive weight. Every parent is drawn from the population before replacement. The parent’s shade and a random change determine the offspring’s shade. A daisy cannot change its own shade.

An exposure changes a population over time. A test starts from a copy at a specified date. The same population can therefore contribute to several tests. We pair comparisons by history and use histories as the units of replication. The values in [selected.csv](results/selected.csv) can be checked in seconds with `python3 results/summarize.py`.

## Article

| Reference | What the comparison measures | Code and records |
|---|---|---|
| Figures 1 and 2, Tables 1 and 2 | Shared planetary temperature, reproduction, and the timing of the response | [Rules](src/tools/print_rules.py), [Gaia and the daisy](experiments/studies/gaia_agent/build.py), [timing](experiments/fast_cycles/) |
| Figure 3 | Reproduction during two rates of onset, withdrawal and return | [Founder treatments](src/daisyworld/founders.py), [identical founders](src/daisyworld/gray.py), [additional starts](experiments/studies/more_starts/), [time courses](src/daisyworld/data/gray/) |
| Figure 4 | How amplitude, period, initial diversity and mutation size affect coexistence | [Survey](src/daisyworld/phase.py), [counts](src/daisyworld/data/phase/), [denser samples](experiments/checks/denser_sampling/), [explorer](src/daisyworld/companion.py) |
| Figures 5 and 6 | Radiative balance, temperature-dependent growth and changes in albedo | [Growth](src/daisyworld/growth.py), [feedback](src/daisyworld/response.py), [controls](experiments/controls/) |
| Table 3 | Six rules for choosing parents under steady light, steps and slow or fast cycles | [Rules and observations](experiments/disconnection/), [numeric table](experiments/disconnection/data/table.csv), [interval averages](figures/disconnection.pdf) and [final censuses](experiments/disconnection/final_census.pdf) |
| Figure 7 and S6.3 | Shuffling the same daisies between two regions that share a temperature | [Shade histograms](experiments/regions/data/profiles.csv), [paired measurements](experiments/regions/organization.csv), [sensitivity and entropy](experiments/regions/organization.py) |
| Figures 8 and 9 | Response to new changes in light, repeated at different exposure dates | [Paired populations](experiments/paired/), [tests through time](experiments/learning/), [independent checks](experiments/studies/learning_curve/) |
| Figure 10 | Response to the same temperature after nine different light histories | [Light, populations and response curves](experiments/training/), [plot](figures/training.pdf) and [response table](experiments/training/data/summary.csv) |
| Figure 11 and S4.12 | Seven tests of the nine evolved populations, including temperature error after a switch | [Scores](experiments/training/data/tasks.csv), [during each hold](experiments/training/data/within_hold.csv), [new populations](experiments/training/data/confirmation.csv), [plot](figures/tasks.pdf) |
| Figure 12 | Temperature classes and the albedo record under unfamiliar binary sequences | [Binary tests](src/daisyworld/binary.py), [codes](src/daisyworld/coding.py), [regulated records](src/daisyworld/results/gray/information.csv) |

The gray treatment uses the identical founders in [data/gray](src/daisyworld/data/gray/). The files directly under [data](src/daisyworld/data/) also include a comparison with founders sampled over a narrow range of shades. Some archived column names use `generation` for one update. The label `seasonal` identifies periodic stellar irradiance. Neither assigns a calendar duration. Figure 3C illustrates the distribution at a different mean and amplitude from the survival comparison. [The simulator](src/daisyworld/switch.py) generates that illustration on demand.

## Supplement

| Reference | Question tested | Code and records |
|---|---|---|
| S1, Table S1, Figures S1 and S2 | Which combinations of local temperature contrast and planetary feedback support regulation? How much does albedo clipping matter? | [Temperature](experiments/temperature/), [equal local temperatures](experiments/recovery/equal.py), [reproduction and albedo limits](experiments/controls/) |
| S1.10, Table S2 | Can an added rule sustain reproduction during abrupt onset? | [Exploratory rules](experiments/studies/beyond/), [paired repeats](experiments/extensions/) |
| S1.11, Table S3 and Figures S3–S4 | How does the spread of offspring shades evolve? | [Changing climates](experiments/studies/mutator/), [distributions in 72 runs](figures/mutation_profiles.pdf), [shade and mutation size together](figures/mutation_shade.pdf), [code and data](experiments/modifier/) |
| S2, Figure S5, Tables S4 and S5 | Which shades spread when rare? How do local and planetary effects interact? | [Selection](src/daisyworld/growth.py), [intermediate shades](experiments/controls/fitness.py), [assignment](experiments/local_cooling/), [single vacancy](experiments/alignment/) |
| S3 | How does fixed cover constrain birth and death flows? | [Equations and finite-site tests](src/daisyworld/test_core.py), [feedback](src/daisyworld/response.py), [cover](experiments/fast_cycles/cover.py) |
| S4.1–S4.5, Figures S6–S8, Table S6 | When does a rapid response appear and disappear? | [Re-exposure](src/daisyworld/rechallenge.py), [separation](src/daisyworld/contrast.py), [timing](src/daisyworld/response_times.py), [recovery](experiments/recovery/), [successive tests](experiments/learning/) |
| S4.6–S4.8, Tables S7 and S8 | Does the best response depend on how long the disturbance lasts? | [Period tests and linear response](experiments/timing/), [ordering](src/daisyworld/ordering.py), [3,600 tests](src/daisyworld/data/ordering/) |
| S4.9–S4.11, Table S9 | How do entry conditions, ancestry and rapid cycles affect the response? | [Binary trials](src/daisyworld/binary.py), [rapid cycles](experiments/fast_cycles/residual.py), [tests after preparation](experiments/fast_cycles/intact.py), [checks](experiments/fast_cycles/check_clocks.py), [prior histories](experiments/dynamics/) |
| S4.12–S4.13 | Do the entropies of starlight and shade determine sensitivity? | [Design](experiments/training/design.md), [entropy checks](experiments/training/entropies.py), [random light](experiments/training/sources.py), [independent repeat](experiments/training/continuity.py) |
| S5, Figures S9–S11, Tables S10–S13 | What can an observer reconstruct from the temperature and albedo records? | [Regulator diagram](src/daisyworld/regulator.py), [observation timing](experiments/intervals/), [partial feedback](experiments/controls/), [multiple levels](experiments/levels/) |
| Figure S12 | Across matched populations, how does local variation relate to temperature error? | [Paired figure](experiments/regions/draw.py) and [regional checks](README_AI.md#the-same-shades-in-different-regions) |
| S6, Tables S14–S17 | Can recruitment in one region correct a disturbance in another? | [Regional model](experiments/regions/planet.py), [trials](experiments/regions/run.py), [forecast scoring](experiments/regions/score.py), [next temperature](experiments/regions/implicit.py) |
| S7.1, Figure S13 | Early temperature and shade distributions after 4,000 lifetimes at the new light level | [Simulation and checks](experiments/plateaus/), [figure](figures/step_distribution.pdf), [control with fixed local contrast](experiments/plateaus/data/matched.csv) |
| S7.2 | Formation under a recorded climate and the subsequent test of feedback | [Replay](experiments/plateaus/recordings.py) and [time series](experiments/plateaus/data/recording.csv) |
| S7.3 | Repeated smooth cycles and the 1,200-cycle continuation | [Errors over complete cycles](experiments/plateaus/data/periods.csv), [uninterrupted reproduction](experiments/plateaus/data/survival.csv), [waiting](experiments/plateaus/data/waiting.csv) |
| S7.4, Figure S14 | The delay of albedo, successive intervals and the long follow-up without thermal selection | [Cycle averages](experiments/disconnection/data/cycle_phase.csv), [plot](experiments/disconnection/response_cycle.py), [Step timings](experiments/disconnection/data/paired.csv), [cycle delays](experiments/disconnection/data/timing.csv), [intervals](experiments/disconnection/data/windows.csv), [distributions](experiments/disconnection/data/counts.csv) and [checks](experiments/disconnection/check.py) |

## The organization of the response

The [competition experiments](experiments/competition/) include the slow feedback controls and matched histories in S1.4–S1.5, the test on copies of the two-level histories in S5.7, and the regional interventions in S6.1, S6.3 and S6.6. The [small western changes](experiments/competition/sensitivity.py) in S6.1 measure how a change in one region alters the expected response in the other. The [numerical checks](experiments/competition/check.py) also compare the derivative of the potential in S2.4 with independent integration. The fixed-light identity applies to continuous selection with exact inheritance. The simulation uses finite replacement steps.

## Inherited mutation size

The main model fixes the standard deviation of an offspring’s change in albedo at 0.008. In S1.11 the parent passes on this standard deviation with a small multiplicative copying error. We call the inherited standard deviation the mutation size. Reproductive weight still depends only on local temperature.

[Across four successive regimes](experiments/studies/mutator/across.py), the same 12 random streams compare inheritance with eight fixed sizes under each of two albedo rules. We take the root mean square deviation from 295.5 K over the second half of each stage. The pooled error uses the individual readings from all four halves, so longer stages have more weight. The best fixed size minimizes the median pooled error over the schedule. Some fixed treatments needed pauses in recruitment. Every treatment displayed in Table S3 reproduced continuously.

[The confirmation](experiments/modifier/confirm_hybrid.py) compares a mixture of two periods with a single slow cycle at the same root mean square variation in light and with a larger single cycle. A sustained split requires two sufficiently separated peaks at 90% or more of the last 1,800 updates. The [four-category comparison](experiments/studies/mutator/four_detail.py) instead counts combinations of albedo and mutation size at 24 dates. Occupying all four categories is insufficient evidence of four distinct populations.

[Figure S3](figures/mutation_profiles.pdf) shows the distributions of the two traits separately. In each column the same 24 populations supply the upper and lower histograms. The census follows the last replacement at 1,200 lifetimes. The [counts](experiments/modifier/final_profiles.npz) have one row per population and history, in the order of [the confirmation](experiments/modifier/confirm_hybrid.csv). The 30 mutation-size bins have equal widths in log space between 0.001 and 0.2. The 40 albedo bins have equal widths between zero and one. A peak near the upper limit on mutation size depends on that limit. The result on persistence uses measurements before replacement throughout the final 180 lifetimes, a different observation from this last census.

[Figure S4](figures/mutation_shade.pdf) follows two individual populations from the exploratory experiments. In A and C the amplitudes are both 0.315 in units of reference irradiance, 25% of the mean. This is the first [reflected run](experiments/studies/mutator/robust.csv) with both periods, seed 0. In B and D the amplitudes are 0.504 and 0.14, or 40% and about 11%. We show the first [run meeting both criteria](experiments/studies/mutator/four_detail.csv) at all 24 sampling times, seed 1. Six of 12 runs passed. The two examples use separate draws. Neither contributes to Figure S3.

The [replay](experiments/modifier/split_course.py) records one census every ten updates before replacement. It reproduces both original numerical summaries and checks all 8,000 pairs of traits at each of four times against the [equal-amplitude](experiments/studies/mutator/robust.npz) and [unequal-amplitude](experiments/studies/mutator/four_example.npz) snapshots. The [plotting code](experiments/modifier/draw_split.py) uses the [time courses](experiments/modifier/split_course.npz) and the snapshots. In each joint histogram the cells sum to 100%. The lines above it sum to 100% separately for each mutation-size group. The phase labels refer to the slow component.

[The readout](experiments/modifier/readout.py) fixes an observer’s threshold using earlier runs and evaluates it on fresh populations. The reported binary comparison is between mixed light and the matched slow sinusoid. A fixed rule can lose accuracy while the two ranges remain disjoint. The [checks](experiments/modifier/summary.py) verify the table, all paired rankings, the sustained splits and the classifications at withdrawal and afterward.

## Simulation options

Run the following from the repository root. Choose a new output directory each time. The default checks take minutes on the machine used for the calculations. The survey is the largest batch, with 990 settings and 40 starts per setting. It can take many hours. The program does not download inputs.

| Command | Scope in addition to the default checks |
|---|---|
| `python3 reproduce.py --full --out output-full` | Both founding treatments, the ordering and regional experiments, and the independent checks below |
| `python3 reproduce.py --independent` | Replay the response histories, exposure tests, observation timing and the initial screen of irradiance levels using independent checks |
| `python3 reproduce.py --map sample` | Recompute the histograms, 96 founder comparisons on the original grid and six specified survey cells |
| `python3 reproduce.py --map all` | Repeat the 39,600 trials of Figure 4F in place of the six-cell sample |
| `python3 experiments/checks/denser_sampling/dense.py founders NEW.npz` | Recompute the 960 founder comparisons plotted in Figure 4E on the finer grid. Use a new output file. |
| `python3 reproduce.py --simulate profiles --out output-p` | Repeat the 72 histories in Figure S3 and the two illustrated histories in Figure S4 from seed. Check the counts and the eight snapshots. |
| `python3 reproduce.py --simulate modifiers --out output-m` | Regenerate the changing-climate, four-category, single-cycle, mixed-cycle and withdrawal comparisons in S1.11 |
| `python3 reproduce.py --simulate learning extensions --out output-l` | Regenerate the repeated tests, additional starts and the pilot in S1.10 |
| `python3 reproduce.py --simulate feedback levels controls --out output-f` | Regenerate the thermal and recovery experiments, multiple irradiance levels and robustness checks |
| `python3 reproduce.py --simulate training --out output-t` | Repeat the pilot, Figure 10, the white and correlated light experiments and the independent check of uninterrupted reproduction |
| `python3 reproduce.py --simulate tasks --out output-tasks` | Test the archived populations, repeat the comparison of four and eight updates from new founders and reproduce the time course. Add `training` after `tasks` to regenerate the original populations too. |
| `python3 reproduce.py --simulate competition --out output-c` | Regenerate the slow feedback controls, reordered cycles, regional interventions, two-level tests and independent western replay |
| `python3 reproduce.py --simulate plateaus --out output-duration` | Repeat the steps, the recorded-climate comparison and long continuations, check the population distributions and solve the deterministic balance. |
| `python3 reproduce.py --simulate disconnection --out output-sites` | Repeat the six parent rules in Table 3, including the neutral histories to 44,400 lifetimes, and check the table, distributions and response delays. |
| `python3 reproduce.py --simulate all --out output-s` | Run all additional batches |

[simulate.py](simulate.py) lists the individual commands and their input dependencies. An additional batch can start from an archived state that was generated in an earlier experiment. The main replay checks the original outputs against those states. [SHA256SUMS](results/SHA256SUMS) covers simulated records, inputs, numerical summaries and the print figures. Some scripts exercise optional controls beyond the printed comparisons.

### Reproducing Table S9

From the repository root, choose new output directories for the two simulations. The third command prints the five rows and checks each history against a separate replay.

```sh
python3 experiments/fast_cycles/residual.py cycles
python3 experiments/fast_cycles/intact.py prepared
python3 experiments/fast_cycles/check_clocks.py --table-s9 cycles/residual.csv prepared/intact.csv
```

The first command measures the temperature swings during exposure and counts the peaks in the final shade distribution. In `cycles/residual.csv` select `kind=direct` and `phase=0`. The second command replays the histories, checks their final mean and spread against the archive and lets each copy reproduce for ten updates at mean irradiance without mutation. In `prepared/intact.csv` a population passes the step test when `error2 <= error0/2`. Join the two tables by `seed` and `condition`, omitting the training rows. The errors in `residual.csv` refer to different preparations.

For example, `year` and `decade` denote periods of one and ten updates with a swing of 29% of mean irradiance. Their median errors after two updates of the step test are 1.97 and 1.68 K, respectively. [The independent check](experiments/fast_cycles/check_clocks.py) compares the archived prepared tests with a second implementation for each population. The period labels in the files set no time scale in years.

### Computing resources

The accelerated simulations use C++17 and shared libraries. Time-consuming batches may use a fixed number of workers even when `--workers` is supplied.

## Diagrams

The supplied PDFs in [figures](figures/) are at publication resolution. To draw Figures 1 and 2 from source, install librsvg with `rsvg-convert`, Fontconfig and a TeX distribution with `kpsewhich`, IBM Plex Sans Condensed and STIX Two Text. Verify that `kpsewhich IBMPlexSansCondensed-Regular.otf` and `kpsewhich STIXTwoText-Regular.otf` each return a font path. Then run `python3 reproduce.py --redraw-artwork --out output-art`. The other figures use Matplotlib. The HTML explorer in the output directory runs offline.
