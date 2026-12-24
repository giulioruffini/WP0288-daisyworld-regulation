# Temperature and shade distributions after a change in light

A population of gray founders, a population raised in steady light and one raised under cycles all experienced the same permanent change in stellar irradiance. On a shared planet their initial responses differed by a factor of more than 200 in the median time to halve the error. After 4,000 lifetimes at the new level the differences between their mean shade histograms were small. The comparison with individually radiating daisies in [Figure S19](../../figures/step_distribution.pdf) shows a different effect. The final means nearly agree, while the widths remain distinct.

## Reproduction

From the repository root, use a new directory for the output.

```sh
python3 experiments/plateaus/check.py
python3 experiments/figures/supplement_figures.py --only step_distribution --out plots
python3 reproduce.py --simulate plateaus --workers 4 --out output-duration
```

The first command checks the archived data and the second redraws Figure S19. For the two gray-reference controls, run `python3 experiments/plateaus/draw.py --extra --out controls`. The last command also runs [the simulations for S7.1 through S7.3](replay.py) and compares the new records with the archive. It requires the public founding populations in [the main data folder](../../src/daisyworld/data/). The aggregate data are in `output-duration/plateaus/data`. The individual records of the step and cycle experiments are retained beside that directory. A lifetime is ten updates. All errors are in kelvin relative to 295.5 K. A signed error is positive when the planet is too warm.

The [six rules for filling a site](../disconnection/) in Table S20 and S7.4 use a shorter preparation for the step. The two cyclic treatments with a shared climate and individual radiation use the same 50% histories as S7.3.\n\n## S7.1. A permanent step separates speed from eventual temperature

[The step simulation](step.py) uses the [same thermal and replacement laws](../competition/slow.py) for 16 seeds under each rule. The holding light is 12% above or below the original mean, with no random variation. The physical thermometer always reads the temperature due to the actual mean albedo.

| Rule in the files | Temperature used for reproduction |
| --- | --- |
| `coupled` | The living planet's temperature plus the local offset from the current mean shade |
| `isolated` | Each daisy's own radiative equilibrium temperature |
| `reference` | The temperature of a fixed gray planet plus the local offset from the current mean shade |
| `private` | The fixed gray reference in both the planetary term and the local offset |

`direct` starts with identical gray founders. `grown` starts with the same founders after 1,200 lifetimes at the previous light level under the indicated rule. At the step the two copies share their entire starting population. Random draws are paired across rules and signs. Every run completed its 4,000 lifetimes at the new level.

* [The audit](audit.py) repeats the preparation and the first 400 lifetimes of all 256 step histories with a separate sampler. For seed 0 it repeats all 4,000 lifetimes. Use [audit.csv](data/audit.csv) for the first halving in **updates**. The quantity is the time to reach half the absolute error immediately following the step, for each direction separately. Blank cells mean no crossing in the audited interval. The columns `e1`, `e2` and so on are signed errors after that many updates. [first.csv](data/first.csv) records a coarser crossing in **whole lifetimes** from the once-per-lifetime series.
* [The trial after cycles](trained.py) uses the first 16 complete gradual runs in ascending order of seed. It gives each population ten updates at mean light without mutation and rescales the shades to match the founding albedo. Mutation resumes at the step. [trained.csv](data/trained.csv) gives the halving time in updates. [inheritance.csv](data/inheritance.csv) compares 30 lifetimes with and without mutation after a step from populations raised in steady light.
* [The matched experiment](matched.py) gives both copies of a population raised in a shared climate the same local offset relative to founding gray at the step. Only the planetary term changes between copies. [The 32 pairs](data/matched.csv) give the first halving in updates and the late temperature at identical post-step dates. This intervention preserves local contrast, which changes under individual radiation.

[The analysis](measure.py) averages over the 16 populations and over census dates in each time interval, excluding the left endpoint. A census contains 8,000 occupants. In [course.npz](data/course.npz) the six columns of each trace give mean albedo, standard deviation, signed error, fractions exactly black and white, and the two-peak indicator. Each row after the initial state spans five lifetimes. Arrays ending in `_early` give mean albedo every lifetime through lifetime 300. [The after-cycle arrays](data/trained.npz) add the first 20 updates of signed error in `_fast`. [The paired control](data/matched.npz) records signed errors in `_early` every update through lifetime 300.

[The histograms](data/densities.npz) use 200 bins of width 0.005. Each `_integrated` array contains counts by run, interval and bin. Other histograms contain totals by date and bin. The 100 bins displayed in Figure S19 each combine two adjacent bins. [windows.csv](data/windows.csv) gives per-run estimates by interval and [average.csv](data/average.csv) gives their summaries. The reported width is the average standard deviation **within a census**. We compare histograms by the area between their cumulative distributions in albedo units. For a measure of variation across seeds, `split_half_med` and `split_half_95` give the median and 95th percentile from 500 random divisions of the same 16 runs into two groups of eight. Each compares the last 1,000 lifetimes of both groups. Agreement over the last two intervals is evidence about the simulated horizon. It cannot establish stationarity at all later times.

[An independent calculation](balance.py) solves for a stationary distribution under deterministic replacement. Interior cells have equal width, with separate endpoint masses for offspring clipped to zero or one. [The moments](data/balance.csv) and [full distributions](data/balance.npz) use four resolutions, up to 4,000 interior cells. The residual is the absolute sum of discrepancies between the adult and normalized offspring distributions. [The derivative calculation](width.py) varies light at fixed population, measures mean change in albedo per kelvin and checks the result by a centered difference. [The neutral calculation](neutral.py) follows the marginal distribution of a random site under mutation alone. This is the same expectation for uniform parent choice and for replacement by the departing occupant's descendant. The two rules can differ in correlations between sites.

### Local stability at a given light level

[The linearization](relax.py) acts on changes in shade frequencies whose sum is zero. It includes the effect of a change in mean shade on reproductive weights. [The leading eigenvalue](data/relax.csv) gives the slowest local relaxation time in lifetimes. We compute this time as `-1/(10 log(radius))`, where `radius` is the largest eigenvalue magnitude of the discrete linearization. We check the derivative by centered differences, diagonalize the entire matrix on the coarsest grid and compare the predicted decay with a nonlinear iteration on every grid. The last two columns report the fraction of the perturbation remaining after the time given by `updates`. The numbers describe local stability of a deterministic frequency distribution. They do not prove global convergence of the stochastic population.

Without selection, [the marginal law of one site](data/relax_neutral.csv) instead evolves by a linear mutation operator. Its stationary mean is 0.5. We exclude the stationary eigenvector when estimating the relaxation time. The state at 4,000 lifetimes is still detectably different from the stationary law.

## S7.2. Exposure to another population's climate

[Recorded climate](recordings.py) compares 100 sets of four populations under the gradual 46-cycle light history without random fluctuations. Each living donor supplies one recording to a different seed. `shared` uses its own climate, `replay` uses the donor's pre-replacement albedo in both terms of the local temperature, `own` uses individual radiative equilibrium and `one_parent` retains each site's lineage regardless of temperature. In [the table](data/recording.csv), `trained` names the exposure rule and `used` the rule during testing. The same 400 populations each contribute four rows. The growth calculation during a test uses either the current albedo (`shared`) or the initial albedo (`held`) in both terms. The measured temperature always uses actual albedo.

For `match=mean` the mean shade is matched to the founding gray. For `match=light` the light is adjusted to place the original population at its optimum. The `dim` and `bright` columns are absolute temperatures, the `rms` columns combine the two deviations from 295.5 K, and the suffix counts completed updates. No mutation occurs during these tests.

## S7.3. Repeated cycles and interrupted reproduction

[The continuations](cycles.py) first reproduce the windows in [the original weak cycles](../competition/data/slow.csv) and [the matched strong cycles](../competition/data/rates.csv). [periods.csv](data/periods.csv) has ten successive 400-lifetime intervals per population, with the period in updates and amplitude as a percentage of mean light. [phases.npz](data/phases.npz) separates the 100-bin histograms by seed, interval and 20 equally spaced phases. [phases.csv](data/phases.csv) compares each interval with the last one. [The longer reference comparison](offset.py) changes only the mean thermal offset used for reproduction, leaving the actual irradiance and measured temperature law intact.

For the main treatment, we continued all 108 survivors from the end of exposure. There are 83 gradual and 25 delayed histories, with 24 seeds in common. [survival.csv](data/survival.csv) counts completed cycles under the original stopping rule with continuing fluctuations or with only the smooth sinusoid. [The check](collect.py) compares the first 120 cycles with the archived completion and population results. [The replay with waiting](wait.py) retains adults whenever the total reproductive weight falls below the threshold. [misses.csv](data/misses.csv) records the light and temperature range for every missed replacement. [continuation.csv](data/continuation.csv) gives successive 120-cycle measurements and [waiting.csv](data/waiting.csv) records the longest pause and the paired light test at entry and at the end. [That test](../fast_cycles/gray_cycles.py) gives a separate copy ten updates at mean irradiance without mutation before the two changes in light.
