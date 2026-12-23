# Persistence during exposure and after restoration

[Table 4A](../controls/data/histories.csv) counts populations during exposure. Select `arm=exposure` and group by `history`. Each schedule has 100 populations. A strict failure is any missed replacement (`longest > 0`). A lenient failure requires a gap longer than the mean lifetime of ten updates (`longest > 10`). The latter calculation lets all adults wait during a gap. It is a sensitivity analysis of the stopping rule.

Table 4B counts *starting phases* after evolution. Each amplitude has 100 sets of three populations. The members of a set share draws for vacancies, parent choice and mutation. We remove competition in one population by assigning each site to an offspring of its former occupant at every temperature. In another we remove thermal communication by computing reproductive weights on a fixed gray reference surface. During testing all populations again use both interactions and mutation is off.

The names [0.36](data/failure_0.36.csv.gz) and [0.63](data/failure_0.63.csv.gz) give absolute irradiance amplitudes in the model. The mean is 1.26, so the amplitudes are about 29% and 50% of the mean. Thirty phases of the same population give related trials. The row at phase 0 starts after the last replacement of cycle 46. The [Figure 4 files](../regulation/) call that phase 30.

| Removed during evolution | Strict at 29% | Lenient at 29% | Strict at 50% | Lenient at 50% |
|---|---:|---:|---:|---:|
| Neither interaction | 0 | 0 | 0 | 0 |
| Competition | 4 | 0 | 3,000 | 81 |
| Communication | 1,413 | 1,113 | 1,616 | 493 |

Each entry counts failures in 3,000 starts. The strict test uses `0 <= first_miss < 30`. The value −1 marks no miss in the 60 updates observed. To follow gaps across the end of the first cycle we observe a second cycle with adults waiting and count `longest_gap > 10`. A gap of exactly ten passes the lenient criterion.

The [replay](failure_modes.py) uses seeds 1–100. The smooth-light comparison in Figure 4 and Table S2 uses seeds 12001–12100 and different random streams. Its 1,412 failed starts and Table 4B's 1,413 are independent simulation batches. Both fractions round to 47%.

In each row, `rms` describes physical temperatures during the first cycle including any waits. Use `first_miss` to select uninterrupted first cycles. `E0` and `E2` refer to separate paired light steps. The auxiliary `peaks` column uses a 40-bin diagnostic. The [peak criterion used for the article](../../src/daisyworld/switch.py) uses 30 bins, and [polarization](../figures/polarization.py) measures separation and balance across albedo 0.5. None of these shade measurements enters the persistence criterion.

## Reproduction from the repository root

```sh
python3 experiments/regulation/check_scores.py
python3 experiments/persistence/failure_modes.py 0.36 4 100 --out output-persistence
python3 experiments/persistence/failure_modes.py 0.63 4 100 --out output-persistence
python3 experiments/persistence/evolution_gaps.py --workers 4
```

The first command checks the archived counts. The next two generate all 18,000 phase trials in new files. The last checks gaps *during* evolution without communication. At 50% amplitude every population paused, for at most eight consecutive updates. At 29% none paused. With forced inheritance, a birth follows every vacancy during exposure regardless of temperature. In that treatment the test of reproductive failure starts only when competition returns.
