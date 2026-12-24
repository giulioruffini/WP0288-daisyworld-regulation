# The figures and the polarization index

The [article script](article_figures.py) renders six PDFs for Figures 1–5. Figure 5 uses one file for panels A and B and another for C and D. The [supplement script](supplement_figures.py) draws [Figures S1–S10](supplement_early.py), [Figures S11–S20 and the panels of Table S20](supplement_late.py). The [print directory](../../figures/) contains these 27 PDFs and the two drawn by the [study of healthy life](../healthy_life/), Figures 6 and S21. The [diagnostics](diagnostics/) retain separate illustrations and plots of the component experiments.

## Balance and separation of the two groups

Let `p` be the fraction of a population with albedo at least 0.5. Let `a_light` and `a_dark` be the mean albedos on the two sides of the threshold. For a population with members on both sides, the index is

```text
Π = 2 sqrt(p (1 − p)) (a_light − a_dark).
```

We set Π to zero when one side is empty. The index reaches one for equal numbers at albedos zero and one. A single broad peak can span the threshold and give a positive value. The [two-peak criterion](../../src/daisyworld/switch.py) instead measures the depth of the trough in a smoothed histogram with 30 bins.

[Figure 2C](../../figures/polarization.pdf) uses [one population at each census](data/polarization_seed7.csv), seed 7 of the gradual schedule. Its mean albedo can return close to founding gray while individual daisies still differ. The index at 138 and 198 lifetimes falls from 0.82 to 0.47. The two peaks merge later.

[Figure 4A,B](../../figures/restoration.pdf) uses [one index per condition and cycle](data/polarization_cycles.csv). The [replay](polarization.py) computes Π before every replacement, averages the 30 values within each population and takes the median of those averages over 100 populations. The columns `p10` and `p90` are the 10th and 90th percentiles across those averages. In cycle 46 the medians are 0.32 with communication and 0.75 without it. The [background histograms](../regulation/data/shade_cycles.csv) pool the observations across populations and phases. They serve a different purpose from the index.

## Reproduction from the repository root

```sh
python3 experiments/figures/polarization.py --workers 4
python3 experiments/figures/article_figures.py --out output-figures
python3 experiments/figures/supplement_figures.py --out output-figures
```

The first command reconstructs individual shades and verifies 213 census histograms, 92 cycle histograms and both polarization tables. The drawing commands use saved data. They read the [survey counts](../../src/daisyworld/data/phase/seasonal_map.npz), [founder samples](../../src/daisyworld/inputs/figure_samples.npz), [shade counts for Figure 5](data/shades_seed7.csv) and [paired observations](../paired/data/seeds.csv) from this checkout. Figure 3F interpolates the measured outcome frequencies in log period and amplitude. The [explorer](../../figures/WP0288_irradiance.html) gives the measured values at the original grid points.

Use `--only` followed by the PDF names without extensions to redraw selected plots. For example, `python3 experiments/figures/supplement_figures.py --only mutation_shade levels returns --out output-figures` draws Figures S5, S14 and S15. The gray scales in S5 saturate at 25% in panels A and B and 2% in C and D. In S14 the gray scale is linear in the square root of the percentage in a bin. Integer histogram counts are promoted before multiplication by 100.

Use `python3 reproduce.py --out output` for all the figures. The replay runs the individual studies’ checks in a temporary directory so their plots cannot replace the print files. It writes the paper's graphics to `output/replay/figures/` and the auxiliary plots to `output/replay/diagnostics/`. The print files use the fonts available on the original machine. A different font or PDF renderer can change the bytes and glyph placement.
