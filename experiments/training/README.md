# The order of light levels and the response to warming

[Figure S10](../../figures/training.pdf) compares the response to the same temperature after nine different histories of light. A daisy retains its reflectivity throughout its life. The population can nevertheless change the fraction of light it reflects when some shades leave more offspring than others.

## The paired exposures

Each comparison starts from 8,000 identical gray daisies in each treatment. The populations within a comparison share the random draws used in reproduction. The 48 comparisons use seeds 22001 through 22048. An update replaces 800 daisies. Ten updates give one mean lifetime. We increase the amplitude for 180 lifetimes and hold it fixed for 54, except in the two controls without a ramp.

| Row | File stem | Exposure |
|---|---|---|
| A | steady | Constant reference irradiance |
| B | noise | Random fluctuations with a standard deviation of about 3% of the reference and positive serial correlation |
| C | slow | Sinusoid of period 18 lifetimes |
| D | smooth | Sinusoid of period 3 lifetimes |
| E | alternating | The same 30 light values as D in each cycle, in a different order |
| F | strong | Sinusoid of period 3 lifetimes, with a final amplitude of 40% of reference irradiance |
| G | combined | Sum of C and D with both amplitudes divided by the square root of two |
| H | levels3 | Blocks of three light levels in random order |
| I | levels5 | Blocks of five light levels in random order |

The nominal final amplitude of C, D and E is 24% of reference irradiance. C, D, E and G have equal root mean square variation at full amplitude. H and I use three updates per hold and two intermediate readings per transition. The final ratio of brightest to dimmest level is 1.54. Only D and E match the entire set of light readings within each cycle. Their order differs from the outset. The separately reported 100 pairs of Table S9 share a history of smooth cycles before the treatments diverge.

## How to read the distributions

The archive for each row in [data](data/) contains the 48 sets of individual shades after exposure (`final`) and after ten more updates at reference irradiance without mutation (`prepared`). The 40-bin counts in `hist` cover the last 200 exposure readings, before their replacements. Each histogram in the figure instead shows a single prepared population with its mean adjusted to founding gray. Displaying the first seed in every row avoids selecting examples by their appearance.

[The response calculation](analysis.py) uses the 8,000 continuous albedos. It adjusts the irradiance for the prescribed initial temperature, computes the reproductive weight of each daisy and returns the expected change in albedo over the next update without mutation. All points start with the same population. In [summary.csv](data/summary.csv), `chi` is the derivative at 295.5 K, in albedo units per kelvin. The plot multiplies by 100 for percentage points. The `dim_12` and `bright_12` columns refer to initial temperature departures of −12 and +12 K. The `matched` flag distinguishes the adjusted copies (1) from copies retaining the mean at the end of preparation (0).

[The design note](design.md) explains the observation date. The `continued` array reports completed updates in the original D, E and F populations when exposure continues to 6,000 updates. For A, B, C, G, H and I the follow-up ends at 2,340. The arrays for the comparison and its continuation keep the outcomes of every seed.

The solid curves show `100 F(T)` in percentage points (pp). In A–D and G the dashed curves magnify the vertical change fivefold. Row E marks the expected change at the optimum, `100 bias`, for the first seed. This intercept depends on the third central moment at a given variance. The slope `100 chi` describes how much the expected change increases per kelvin of warming at the optimum.

For the step test we exposed separate copies to 12% less or 12% more than the reference irradiance. The random draws for both directions and all histories of each seed are the same. The columns `error0`, `error1` and `error2` give the root mean square temperature error across the two directions before replacement and after one and two updates, in kelvin. The `rapid` flag is one when `error2` is at most half of `error0`. All 48 copies in F and E did so, compared with none in D. These counts hold both before and after the adjustment to the mean albedo.

## Seven tests on copies

[Figure S11](../../figures/tasks.pdf) asks which changes in starlight each population can regulate. Each row represents an exposure in Figure S10, each column a subsequent test. No test score affects the chances of reproduction. In the [design](task_design.md) the nine-way ranking was chosen after the first comparison and before the additional runs.

In [the task records](data/tasks.csv), a trial begins with a fresh copy. Mutation is off throughout the test, so an offspring inherits its parent's shade exactly. The population can still change its composition. `matched=1` uses the same prepared, mean-matched populations as Figure S10. The other copies keep the mean albedo they reached after ten updates at mean irradiance.

The test lasts 240 updates. `mean` keeps the light at its mean. `held` uses a permanent 12% decrease on one copy and a permanent 12% increase on the other. `eight`, `four`, `two` and `one` alternate between those same levels, holding each for the stated number of updates. `shuffled` randomizes the order of 120 dim and 120 bright readings. The second copy always receives the complementary pattern. Thus all six tests away from the mean contain 240 readings of each level per pair.

`first_count` and `mirror_count` count readings in the two directions. Each `sse` sums squared deviations from 295.5 K, including the first reading under each new level before replacement. Divide the combined sum by 480 and take the square root to obtain `rms` in kelvin. The first 240 readings at mean light and their mirror coincide. `error0`, `error1`, `error2` and `error9` measure the error at the corresponding number of completed updates across the two directions. Panel A gives medians of `rms` across the 48 sets. Fixed gray follows from the radiative balance.

[The time course](data/within_hold.csv) replays the matched D and E trials at four and eight updates per level. For each number of completed updates since a switch, the `initial` columns give the squared error in the first hold and the `later` columns sum it over the remaining holds. Here `rms` combines only the later holds in both directions. Each trial has 59 switches at four updates and 29 at eight. The sums over all positions and holds reproduce the trial totals. The choice to examine the time course followed the comparison of the full trials.

[The confirmation](data/confirmation.csv) repeats the original exposure and two of the tests from seeds 324001 through 324048. `completed` counts successful exposure and preparation updates. Under the three-level exposure, seed 324029 stopped after 1,895 updates. The missing scores all belong to that one start. The other 431 populations completed preparation and both tests. Of 48 planned sets, 47 allowed a comparison of all nine histories. E had the lowest error at eight updates and the highest at four in each of the 47, with or without matching the means. This checks the same two durations with independent random draws.

[The checks](check_tasks.py) also compare the two peaks during the main exposure with the ability to halve a 12% step error on a prepared copy. They join [the population censuses](../fast_cycles/data/learning.csv) to [the tests](../fast_cycles/data/intact.csv) by seed and time. These 83 histories differ from the 48 sets of nine exposures.

## Light and shade entropy

[The entropy table](data/entropies.csv) uses base-two logarithms. A light reading is drawn uniformly from the last 540 exposure updates. The columns `light` and `required` describe the irradiance in bins of 2.5% of the reference and the reflectivity that would keep the planet at 295.5 K, respectively. We derive the latter from radiative balance. A daisy is drawn uniformly from one population. The columns `end`, `original` and `matched` refer to the end of exposure, the end of preparation and the matched copy. For all reflectivities we use the same 40 bins from 0 to 1.

D and E have identical light histograms. At full amplitude any consecutive pair of readings identifies the phase in either cycle. All block entropies therefore agree when the starting phase is uniform. Their lag-one correlations have opposite signs. The shade entropy is lower in E in every pair despite the larger response. [The checks](entropies.py) repeat the comparison with 10 to 320 bins and four positions of the bin boundaries.

## Independent and correlated light

[The sources](sources.py) use 15 equally probable levels from the sinusoid. An independent draw at every update gives bounded white noise. The correlated sources either keep the current level or reflect it about the reference, with a specified probability of a fresh uniform draw. Their paired histories have the same absolute deviations at each update. The entropy rate depends on the probability of a fresh draw and is the same for opposite correlations of equal magnitude. Individual finite histories can have different empirical histograms.

In [sources.csv](data/sources.csv), `first_miss` counts completed updates before the first interruption during exposure. An empty field means that all 2,340 updates succeeded. A positive `skipped` count identifies the extension in which the adults wait through interruptions. The `end`, `original` and `matched` columns for those rows describe the extension. The temperature error `rms_T` includes all 540 readings, even if replacement fails. The pilot also followed uninterrupted populations to at most 6,000 updates in its nine original conditions. The column `completed_until` records this separate endpoint. The lower amplitudes added afterward end at 2,340.

[The replication](data/continuity.csv) stops on the first failure. Select seeds 23001 through 23096 for the fresh comparison, and count `completed=2340` within each group. The first 48 seeds check the earlier observations. A failure means no replacement was possible at that reading. The model cannot infer permanent extinction from one such event.

## Reproduction from the repository root

Use the [repository environment](../../README.md#reproduce-the-results). The first commands read the supplied observations. The last command also runs the simulations from seeds in a new directory.

```sh
python3 experiments/training/analysis.py
python3 experiments/training/entropies.py
python3 experiments/training/continuity.py
python3 experiments/training/draw.py --out output-figure
python3 experiments/training/check_tasks.py
python3 experiments/training/draw_tasks.py --out output-figure
python3 reproduce.py --simulate training tasks --workers 4 --out output-training
```
