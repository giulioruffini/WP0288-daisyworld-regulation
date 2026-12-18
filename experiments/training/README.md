# The order of light levels and the response to warming

[Figure 10](../../figures/training.pdf) compares the response to the same temperature after eight different histories of light. A daisy retains its reflectivity throughout its life. The population can nevertheless change the fraction of light it reflects when some shades leave more offspring than others.

## The paired exposures

Each comparison starts from 8,000 identical gray daisies in each treatment. The populations within a comparison share the random draws used in reproduction. The 48 comparisons use seeds 22001 through 22048. An update replaces 800 daisies. Ten updates give one mean lifetime. We increase the amplitude for 180 lifetimes and hold it fixed for 54, except in the two controls without a ramp.

| Row | File stem | Exposure |
|---|---|---|
| A | steady | Constant reference irradiance |
| B | noise | Random fluctuations with a standard deviation of about 3% of the reference and positive serial correlation |
| C | slow | Sinusoid of period 18 lifetimes |
| D | smooth | Sinusoid of period 3 lifetimes |
| E | alternating | The same 30 light values as D in each cycle, in a different order |
| F | combined | Sum of C and D with both amplitudes divided by the square root of two |
| G | levels3 | Blocks of three light levels in random order |
| H | levels5 | Blocks of five light levels in random order |

The nominal final amplitude of C, D and E is 24% of reference irradiance. C through F have equal root mean square variation at full amplitude. G and H use three updates per hold and two intermediate readings per transition. The final ratio of brightest to dimmest level is 1.54. Only D and E match the entire set of light readings within each cycle. Their order differs from the outset. The separately reported 100 pairs of Table S8 share a history of smooth cycles before the treatments diverge.

## How to read the distributions

The archive for each row in [data](data/) contains the 48 sets of individual shades after exposure (`final`) and after ten more updates at reference irradiance without mutation (`prepared`). The 40-bin counts in `hist` cover the last 200 exposure readings, before their replacements. Each histogram in the figure instead shows a single prepared population with its mean adjusted to founding gray. Displaying the first seed in every row avoids selecting examples by their appearance.

[The response calculation](analysis.py) uses the 8,000 continuous albedos. It adjusts the irradiance for the prescribed initial temperature, computes the reproductive weight of each daisy and returns the expected change in albedo over the next update without mutation. All points start with the same population. In [summary.csv](data/summary.csv), `chi` is the derivative at 295.5 K, in albedo units per kelvin. The plot multiplies by 100 for percentage points. The `dim_12` and `bright_12` columns refer to initial temperature departures of −12 and +12 K. The `matched` flag distinguishes the adjusted copies (1) from copies retaining the mean at the end of preparation (0).

[The design note](design.md) explains the observation date. The `continued` array reports completed updates in the original D and E populations when exposure continues to 6,000 updates. For A, B, C, F, G and H the follow-up ends at 2,340. The arrays for the comparison and its continuation keep the outcomes of every seed.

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
python3 reproduce.py --simulate training --workers 4 --out output-training
```
