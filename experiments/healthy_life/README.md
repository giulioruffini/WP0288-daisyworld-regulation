# Healthy life and the loss of cover

Algorithm 1 fills every vacancy, so it cannot show ground going bare. The demographic extension lets heat and cold kill daisies and leaves a site empty when no seed reaches it. We use it to ask whether regulation keeps the population alive and healthy. These files support Sections 2.6 and 3.6, [Figure 6](../../figures/machine.pdf), [Figure S21](../../figures/healthy_life.pdf), Table S21 and Supplement S8.

## The model

A daisy is born healthy, with health `h = 1`. At local temperature `T_i` it grows at the rate `w = max(0, 1 − k (T_i − 295.5)²)`, and its health follows

```text
tau dh/dt = w (1 − h) − (1 − w),   h ≤ 1.
```

It dies when its health reaches zero. Every daisy also dies with probability 0.1 per update, as in Algorithm 1. The endurance `tau` is the time a healthy daisy survives without growing. The files give it in updates, and ten updates are one mean lifetime. Each living daisy makes a Poisson number of seeds with mean `h w`. One seed fills one bare site, and any surplus is lost. Bare ground reflects as much light as the gray founders.

The persistence score is the average of `h` over all 8,000 sites, with zero for a bare site, averaged over time. The column `P` covers updates 840 to 3,600, after the light cycle has reached full amplitude. `P_all` covers the whole run. A planet that dies out stays in the sample and adds zero from then on.

The rates of damage, recovery and seed production are assumptions. We did not vary the albedo of bare ground. The [variants that keep adults waiting or limit births](../regulation/) use other rules for bare ground.

| Rule in the files | Name in Table S21 | What changes |
|---|---|---|
| `both` | Both interactions | Nothing |
| `gray births` | Births follow a gray planet | The weight that determines seeds is evaluated as if all other daisies were gray. Health follows the actual temperature. |
| `no competition` | No competition | A seed takes the shade of the last occupant of its site. |
| `gray climate` | Climate ignores the daisies | Births and health follow the temperature of a gray planet. |
| `one shade` | One fixed shade | There is no mutation. |

## Observations

| File | Contents |
|---|---|
| [planets.csv](data/planets.csv) | 30 planets for each entry of Table S21A–C, and 30 with both interactions in steady light (`amplitude = 0`) |
| [readouts.csv](data/readouts.csv) | The main model under the same light, Table S21D,E. `health10`, `health20` and `health30` are the mean recorded health for each endurance. `deaths10` and so on add up the fraction of daisies whose health reached zero. |
| [periods.csv](data/periods.csv) | Eight planets of three kinds for each period and endurance in Figure S21C |
| [cycles.csv](data/cycles.csv) | Mean health per site in each light cycle, Figure S21A,B |
| [phases.csv](data/phases.csv) | Median course of a cycle in 12 planets with both interactions, over the first ten cycles at full amplitude in which daisies lived. `dark` counts sites with albedo below 0.6. |
| [births.csv](data/births.csv) | Offspring that inherit the health of their parents, and half or twice as many seeds |
| [histories.csv](data/histories.csv) | The terms of Equation S41 along the 83 completed gradual histories of Figure 2, with fixed gray in the same light |
| [independent.csv](data/independent.csv) | Scores from a second program with other random numbers |
| [table_S21.csv](data/table_S21.csv) | Table S21 as printed |

`T_felt` is the temperature that acts on the daisies and `T_surface` that of the actual surface. They differ when the climate ignores the daisies. The RMS errors in `planets.csv` cover the updates with living daisies.

## What the comparison shows

With an endurance of two or three lifetimes, populations with both interactions had the highest median score at 29%, 40% and 50% amplitude. With one lifetime they had the lowest score at 29%, and 24 of 30 died out. In the main model under the same light, the temperature error and the recorded health still ranked them first. The score measures how healthy and numerous the daisies are. It does not test whether the planet can still correct a new disturbance, which the [transfer tests](../paired/) do.

## Reproduction from the repository root

```sh
python3 experiments/healthy_life/check.py
python3 experiments/healthy_life/check.py --replay --workers 4
python3 experiments/healthy_life/figures.py --out output-figures
```

The first command recalculates Table S21 and the numbers quoted in the text from the supplied files, repeats six planets, compares the health law with its solution and closes the accounts of health and cover. It takes a few seconds. The second repeats every simulation from seed, which takes about 20 minutes with four workers, and compares all files. `python3 reproduce.py --simulate healthy_life` does the same. [simulate.py](simulate.py) runs a single study.

A run draws random numbers in an order that depends on how many daisies are alive. A difference in the last digit of one calculation can therefore change a planet close to extinction. The replay matched every file on the original machine, with macOS on an ARM processor and the pinned packages. On another platform compare the medians of Table S21.
