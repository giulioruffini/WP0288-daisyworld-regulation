# Temperature feedback and competition for sites on one planet

[Table S20 measurements](data/table.csv) · [Distributions in Table S20](../../figures/disconnection.pdf) · [Final censuses](final_census.pdf) · [Longer controls](data/late_neutral.csv)

A daisy grown in isolation experiences the temperature that a planet covered entirely in its shade would have. The shade that maximizes its reproductive success can therefore keep the planet near the growth optimum when light changes slowly. On cycles of 100 daisy lifetimes, the isolated population kept temperature closer to the optimum than the population sharing a climate. At four lifetimes the ranking reversed in every one of the 16 paired histories. Both cycles reached a swing of 50% above and below mean irradiance.

## Temperature and reproduction

All experiments start from 8,000 identical gray daisies on a single planet. Each update gives 800 randomly selected sites to offspring. A daisy lifetime is ten scheduled updates. The initial shade `A0` is about 0.626. The mean of current shades is `A`. For irradiance `L` and albedo `a`, `T(a,L)` is the temperature in radiative equilibrium. The measured temperature is always `T(A,L)`. The [growth rules](climate.py) specify which local temperature sets the weight for choosing a parent.

| Row | Name in files | Rule for filling one site |
| --- | --- | --- |
| A | `model` | Parents compete according to growth at `T(A,L) + 20(A-a)`. |
| B | `own` | Parents compete according to growth at `T(a,L)`. |
| C | `linked` | Parents compete according to growth at `T(A,L) + 20(A0-a)`. |
| D | `gray` | Parents compete according to growth at `T(A0,L) + 20(A0-a)`. |
| E | `site` | The previous occupant supplies the offspring. |
| F | `lottery` | Every adult is equally likely to supply the offspring. |
| Reference | `fixed` | The surface keeps albedo `A0` throughout. |

In A–D parents supply offspring in proportion to their reproductive weights. When no eligible parent remains the adults wait and the clock advances. Only D required pauses. In the last 1,000 lifetimes under the slow and fast cycles, respectively, D missed 47.6% and 50% of scheduled updates. Every such temperature reading enters the error. In E and F replacement proceeds regardless of temperature. In A–F a newborn inherits its parent's shade plus a Gaussian increment of standard deviation 0.008. The resulting shade is clipped to the interval from 0 to 1.

C and D have the same shade-dependent offset. After 12% dimming an albedo of 0.575 gives the target temperature. In D the best local shade is 0.161. Dark daisies continued to gain ground after their planet passed the optimum. The median time to halve the initial temperature error was shorter in D than in C. In D the error measured over the last 1,000 lifetimes exceeded the initial error in every pair.

## Observation times

The [simulation](extend.py) uses 16 streams numbered 0 through 15. Vacancies, uniforms for parent choice and mutation draws match by update across rules and histories. The two neutral histories per stream are each simulated once and read under every light history. A trajectory of mean albedo under E or F is independent of the light for the same draws.

- Constant light is `L0 = 1.26`. After 100 lifetimes at `L0` the permanent steps hold two copies at `0.88 L0` and `1.12 L0` for 4,300 lifetimes.
- The two sinusoidal exposures last 4,400 lifetimes. Amplitude rises linearly from zero to half the mean over the first 400 lifetimes. There are no additional random changes in light. A and B reuse the 50% histories of [S7.3](../plateaus/data/periods.csv) across ten intervals of 400 lifetimes each.
- The [time of the first halving](data/paired.csv) uses the root mean square deviation from 295.5 K across both copies at the same update. A one-sided drift could help by chance. We compare every reading from the step onward to half the initial paired error. `half_updates` is the number of completed updates. Divide by ten for lifetimes. `inf` indicates that the threshold was never reached.
- For the late error, [the analysis](measure.py) averages squared errors over time and, for steps, both signs within a stream before taking the square root. Table S20 reports medians over streams. The [time intervals](data/windows.csv) include the corresponding temperature mean, population standard deviation of temperature over time and pause counts. The albedo column `average_sd` averages the within-population standard deviation of individual shades once per lifetime.
- The [shade counts](data/counts.csv) sum observations over the indicated interval in 60 equal bins between 0 and 1, including both endpoints. Divide a count by `8000 * samples` for a proportion. Steady light and steps use a census once a lifetime. For cycles the minimum and maximum of irradiance each have their own census. The plots average proportions over streams. Vertical scales differ by row. Compare intervals ending at 3,400 and 4,400 for the check of duration in S7.4.
- The [last censuses](data/last.csv) record a single population per row at the end of steady light or each step, or at each extreme of the final cycle. The column `at` gives the number of completed lifetimes. The corresponding graphic uses the same scales as the interval averages.
- The extra curves in E and F show steady light over the last 10,000 of 44,400 lifetimes in Table S20 and the terminal reading in the separate graphic. Under E the median temperature error rose from 0.3 K in the [early interval](data/early.csv) to 14.3 K at the common age and 22.4 K in the longer follow-up. For both rules a single randomly sampled adult obeys the [same neutral mutation law](../plateaus/neutral.py). F also lets descendants of one parent occupy many sites, so the mean of an individual run can fluctuate for long periods.

## Timing of the response

In each trajectory [the timing calculation](timing.py) fits a sine and a cosine at the frequency of the imposed irradiance to albedo measured before replacement. Their combined amplitude describes the change in the fraction of light reflected. A positive delay means that reflectivity peaks later than irradiance in the fitted oscillation. The [observations](data/timing.csv) report `lag` in updates and `start` and `end` in lifetimes. Divide `lag` by ten to obtain lifetimes. The response takes time because the composition of the population changes through replacement. The simulated climate stores no heat.

| Period in lifetimes | Growth rule | Albedo amplitude | Delay in lifetimes | Temperature error in K |
| ---: | --- | ---: | ---: | ---: |
| 100 | A, shared climate | 0.196 | 6.40 | 11.5 |
| 100 | B, thermal isolation | 0.211 | 5.04 | 9.1 |
| 4 | A, shared climate | 0.216 | 0.27 | 12.3 |
| 4 | B, thermal isolation | 0.111 | 0.75 | 26.8 |

These are medians over the 16 histories for the last 1,000 lifetimes. The ranking of A and B reverses when the cycle shortens. In each pair the smaller error accompanies a larger response with a shorter delay. The same relation holds over lifetimes 400 to 1,200 and 2,400 to 3,400. The [checks](check.py) compare the temperature errors in these intervals with the earlier observations, verify the phase convention using known signals and test the change in parental weights at fixed light.

[Figure S20](../../figures/response_cycle.pdf) shows the whole cycle. Each row of [the phase averages](data/cycle_phase.csv) records the mean albedo, signed temperature deviation in kelvin and squared deviation in kelvin squared at one phase of one history, over the final 1,000 lifetimes. `phase` counts completed updates since the light crossed its mean on the way up. The [timing check](response_cycle.py) reconstructs the amplitude, delay and root mean square error for every history and compares them with the values obtained from the full time series. The delay of the fitted sine can differ from the time of peak reflectivity because the observed response contains higher harmonics.

## Reproduction

Run these commands from the repository root with the [recorded environment](../../requirements.txt).

```sh
python3 experiments/disconnection/check.py
python3 experiments/disconnection/response_cycle.py
python3 experiments/disconnection/draw.py --last --out plots
python3 experiments/figures/supplement_figures.py --only disconnection response_cycle --out plots
python3 reproduce.py --simulate disconnection --workers 4 --out output-sites
```

The first command verifies the table, bounds, histograms and agreement with all 640 [earlier cycle measurements](data/repeated.csv). The timing check uses the phase averages. The drawing commands reproduce the final census, the panels in Table S20 and Figure S20. The last command requires a new output directory. It repeats the simulations from seeds, saves all population paths in `output-sites/disconnection/paths` and compares all ten regenerated tables with their reference files. The full trajectories include the planetary mean at every update and counts and shade spread at every lifetime. The final row of each path is the state after the last replacement opportunity.
