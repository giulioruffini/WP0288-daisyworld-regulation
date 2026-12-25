# The evolution of regulation in Daisyworld

**WP0288 · Draft 23 · Giulio Ruffini and Francesca Castaldo**

Barcelona Computational Foundation

[Find a figure or table](EXPERIMENTS.md) · [Check a claim with an AI assistant](README_AI.md) · [Reproduce the results](#reproduce-the-results)

All daisies on the simulated planet start out the same shade of gray. Each reproduces best at the same local temperature. When the star dims, darker variants stay warmer and can leave more offspring. As they spread, the planet absorbs more light, which changes the conditions for every daisy. Lighter variants can spread when the star brightens.

Under some cycles of sunlight, dark and light groups evolve together. The planet can then warm or cool by changing their relative abundance. [Figure 2](figures/polarization.pdf) follows the distribution of shades. [Figure 3](figures/phase.pdf) shows how the outcome depends on the period and amplitude of the cycle.

The distinction between two groups and reliable regulation is visible in [Figure 4](figures/restoration.pdf). We let selection act with or without information about the temperature the daisies collectively produced. Dark and light groups evolved in both treatments. After communication returned, 47% of the tests stopped before the first replacement because no daisy could reproduce. With communication throughout evolution, reproduction continued in every test. Each population raised without communication succeeded at some starting phases and failed at others. The [restoration records](experiments/regulation/) include every starting phase and every interruption.

In these experiments the planet stays covered. A [further set of simulations](experiments/healthy_life/) lets heat and cold kill daisies and leaves ground bare. Regulation then sustained more healthy life if the daisies could outlive the part of the cycle in which they could not grow.

The [interactive simulator](https://www.giulioruffini.com/gaia/simulator.html) runs both models in a browser. Its source is in [`simulator/`](simulator/).

## Reproduce the results

Use Python 3.14 and a C++17 compiler available as `c++`. In a fresh checkout, install the [pinned packages](requirements.txt) and run the checks with Python assertions enabled.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 reproduce.py --out output
```

The default run verifies the [checksums](results/SHA256SUMS), runs the model tests and recalculates the [selected results](results/selected.csv) from the supplied data. It redraws the article and supplement in `output/replay/figures/`. Open `output/reproduction.html` locally to examine the number of eligible parents at each update of an individual trial. The [irradiance explorer](figures/WP0288_irradiance.html) also runs offline.

Choose a new output directory for each run. Omit `--out` to use temporary storage. The default checks take minutes. The following commands include simulations from seed and take longer.

```sh
python3 reproduce.py --evolution --workers 4 --out output-evolution
python3 reproduce.py --full --workers 4 --out output-full
```

`--evolution` replays the comparisons of competition and communication, persistence, temperature coding, turnover and surface cover. `--full` includes that replay, both founder treatments, the ordering and regional experiments, and independent timing checks. Run either command according to the question. The [simulation options](EXPERIMENTS.md#simulation-options) list the separate 39,600-run survey and additional studies.

The [input check](EXPERIMENTS.md#light-and-mutation-inputs) regenerates sunlight and mutation draws from the schedule and seeds before comparing them with the stored inputs. The simulation computes the population and temperature records. Replays write to a new directory. The checks require the recorded population fingerprints to match exactly.

Decimal calculations can differ in the last few digits across numerical libraries. The [comparison tests](src/daisyworld/test_tables.py) require exact counts, identifiers and labels. For decimal entries the tolerance is `max(1e-9, 1e-9 × max(|x|, |y|))`. The [print PDFs](figures/) are the reference for appearance. PDF encoding and font rendering can differ across platforms.

## Citation and licenses

Giulio Ruffini and Francesca Castaldo. *The evolution of regulation in Daisyworld*. WP0288, Barcelona Computational Foundation, 2026. Cite the revision used for the calculation with the repository URL and the output of `git rev-parse HEAD`. [CITATION.cff](CITATION.cff) records the citation metadata.

The [Apache License 2.0](LICENSES/Apache-2.0.txt) applies to original code. The simulated data, results, figures and documentation are available under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). This is the BCOM paper-companion exception to the proprietary default, adopted September 27, 2026. See [LICENSE](LICENSE).
