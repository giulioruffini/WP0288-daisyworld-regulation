# Competition and temperature feedback in Daisyworld

Run `python3 reproduce.py --simulate competition --out output-c` from the repository root with a new output directory. This option first checks the observations, then repeats the simulations from seeds. All measurements concern the simulated planet. Each update samples temperature before replacing a tenth of the population. Ten updates are one mean lifetime.

## S1.4. One group under slow variation

Does growth have to sense the temperature changes produced by the daisies? [The experiment](slow.py) compares seven treatments from identical gray founders, with the same deaths and mutation draws. In each history irradiance rises and falls once per 100 lifetimes. The amplitude grows over four cycles to 12% of the mean and stays there for eight cycles. No random light variation is added.

[The table](data/slow.csv) gives RMS error in kelvin over the last four cycles, relative to 295.5 K, and the census just after the final replacement. The diagnostic light then returns to its mean from below. Each of the 16 seeds has one row per rule.

* `coupled` uses the temperature produced by the living surface. `reference` uses the temperature produced by a fixed gray surface under the same light. `constant` uses 295.5 K. All three retain the shade-dependent offset relative to the current mean shade.
* `private` uses the fixed gray reference for the planetary term and the local offset. Each daisy's temperature then depends only on its own shade and the light. The thermal contrast is 20 K per unit difference in shade.
* `isolated` puts every daisy in radiative equilibrium with the incident light, using its own shade as albedo. The aggregate temperature is the fourth root of mean fourth power. Competition still acts. There is no transmission of temperature changes between daisies. This intervention also changes how much a difference in shade affects temperature.
* `lottery` draws parents uniformly. Under `site` each vacancy receives a descendant of the individual that occupied it. These two rules impose reproduction at every update. Dropping temperature-dependent competition also removes temperature-dependent selection.

[The arrays](data/slow.npz) have names of the form `coupled_0_trace` and `coupled_0_hist`. Traces give mean and variance once per lifetime. Histograms use 50 equal albedo bins on [0,1] at five-lifetime intervals. Each includes the founding population. [The checks](check.py) compare the table with the arrays and verify the potential balance in S2.4 numerically.

### The effect of cycle length at equal amplitude

In [this comparison](rates.py) every population begins at gray. The light varies sinusoidally, without added noise. The amplitude grows to 50% of the mean over 400 lifetimes. We compute the error from the temperature before each of the next 4,000 updates, another 400 lifetimes. A cycle lasts either 1,000 or 40 updates. For each of 16 seeds we hold the random draws fixed across periods and across the two thermal laws. Reproduction continued throughout all 64 histories.

The [paired observations](data/rates.csv) report `period` in updates, `rms` for the living surface and `fixed` for the gray reference in kelvin. Compare `coupled` with `isolated` within each seed. The isolated population tracked the light more closely in the slow cycle. The ordering reversed in every pair at the shorter period. Thermal isolation also changes the local temperature contrast between shades. The intervention on the western region tests the causal role of shared temperature at fixed light.

## S1.5. The same irradiances in a different order

[Exposure](exposure.py) permutes a 301-sample sinusoid within a block. Each of 16 seeds has one, five or ten cycles per block at the three rates. All treatments reach 40% of mean irradiance in ten blocks. [Errors and subsequent reproduction](data/exposure.csv) refer to the end of block 30 and an extra block on copies. A blank temperature error indicates that reproduction stopped. [Traces](data/traces.npz) hold one example for each rate. [Group counts](counts.py) in [the table](data/counts.csv) use the S2.5 rule at each reading in blocks 29–30 and 59–60. Use 40 bins for the reported counts. Other resolutions show how classification depends on the bins. Each `end` is the number of completed updates.

## S5.7. Speed of response and recovery of the sequence

[The two-level replay](endpoints.py) checks every archived temperature and albedo, then starts again from the same prepared populations with fresh draws for both light and replacement. [The arrays](data/endpoints.npz) have one key per population. Their axes index series (original, fresh), 256 intervals, and three readings (bright indicator, albedo, temperature in kelvin). Each endpoint is reading ten, after nine updates.

[The table](data/probes.csv) uses independent copies from the original series at the tenth reading of intervals 1, 64 and 256. After ten updates at mean light the copy is split between sustained changes of ±12%. Mutation is suspended during preparation and the test. At each elapsed time we take the median over six repetitions of the RMS temperature error across the two signs. The comparison with half the initial value is made separately for each population.

## S6.1 and S6.6. Information from the west

[The intervention](cooperation.py) darkens or lightens the same 2,000 western sites at fixed irradiance. No parents move across regions. The [trials](data/trials.csv.gz) and [summary](data/summary.csv) include two batches of 100 starts with pauses allowed. Dates in the same history are paired. `steady` is a population raised for the same time under constant light. `later` follows 36 lifetimes at mean light after the cycles, and `mixed` redistributes the same daisies at that date.

[The independent replay](western_replay.py) repeats the comparison and supplies [three prescribed offsets](data/magnitudes.csv). [The checks](western_check.py) verify the estimate of the largest change the west could make, the two signs of the intervention, and the common histories with [the first regional experiment](../regions/). The one-update comparison requires both signs to reach the band. It differs from the analysis of mean squared error under a noisy reading.

### Small western changes

[The derivative](sensitivity.py) is evaluated at the growth optimum. Keep each prepared eastern population, change only the western mean to give the entire planet its founding albedo, then change this western mean by a millionth in either direction. A change in western albedo at fixed light alters the reproductive odds in the east through the shared temperature. [The slope table](data/slopes.csv) gives this derivative under exact inheritance (`copy`) and with the original mutation law (`mutate`). Columns ending in `_direct` are symmetric differences of the expected changes in eastern mean albedo. Each of the 200 histories contributes a row at founding, three during cyclic exposure and one after a separate steady history. The finite western disturbances above can leave some daisies unable to reproduce. The derivative at the optimum only describes small disturbances.

## S6.3. Redistribution of fixed shades

[The continuation](separation.py) uses the 70 and 62 uninterrupted histories in these two batches. [The table](data/regions.csv) gives times in updates at mean light. Under `mutation` the original mutation law continues, under `copies` the original shades are inherited exactly, and under `pair` all shades below 0.5 receive their group mean and all others theirs, with exact inheritance. `regional` and `planetary` specify the albedo used in the local offset during continuation. Both treatments restore the regional rule during preparation and testing. `mixed_two` measures RMS error two updates after a new change in irradiance on a shuffled copy. The experiment keeps the same 8,000 shades during redistribution.
