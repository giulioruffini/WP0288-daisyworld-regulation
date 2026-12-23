# The evolution of regulation in Daisyworld

**WP0288 · Giulio Ruffini and Francesca Castaldo**

Barcelona Computational Foundation

[Check a claim with an AI assistant](README_AI.md) · [Find a figure or table](EXPERIMENTS.md) · [Reproduce the results](#reproduce-the-results)

Can a planetary thermostat arise from a single population of gray daisies? In this model, every daisy retains its shade. The temperature of the planet and each daisy’s reflectivity determine how readily it reproduces. As dark and light daisies compete for vacancies, they change the amount of starlight the planet absorbs. The simulations ask when that feedback brings temperature closer to the optimum for growth.

This repository contains the model, simulation inputs, generated observations, analysis code and print figures. Download the [offline irradiance explorer](figures/WP0288_irradiance.html) and open it in a browser to inspect the survey. The [selected results](results/selected.csv) give 225 numerical comparisons. The [comparison of nine histories](figures/training.pdf) puts the light received, shade distribution and response to a temperature change on common axes. [The experiment guide](EXPERIMENTS.md) maps the paper’s methods, figures and tables to the underlying code and records.

## Reproduce the results

Use Python 3.14 with a C++17 compiler available as `c++`. The recorded environment was CPython 3.14.7 on macOS with the versions in [requirements.txt](requirements.txt). From a fresh checkout, create an environment and run the checks.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 reproduce.py --out output
```

Choose a new directory for each run. Omit `--out` to use temporary storage. The command checks the input files, runs the model tests, recomputes the reported comparisons from the archived histories and builds the figures and the offline irradiance explorer in `output/replay/figures/`. The two explanatory diagrams use their archived PDFs by default. Keep Python assertions enabled.

To repeat the main simulations from seeds, include `--full`. To repeat the independent checks without those simulations, use `--independent`. The parameter survey and the additional experiments have separate options because they are much longer. For a single invocation that includes the main replay, all 39,600 survey runs, the additional batches and both diagrams, use the following command after installing the [diagram tools](EXPERIMENTS.md#diagrams).

```sh
python3 reproduce.py --full --map all --simulate all --redraw-artwork --out replay
```

The long run needs substantial compute time. [The guide](EXPERIMENTS.md#simulation-options) gives smaller batches. Decimal numbers recomputed from the archived histories must match to one part in 10⁹, because mathematical libraries round the last digits differently. Labels and counts must match exactly. Library versions and numerical differences among machines can change individual simulated histories. The program reports PDF byte differences separately from the numerical checks.

[Figure 10 and the noise controls](experiments/training/) use the same starting population and random draws across exposures. The light levels of rows D and E agree exactly within each cycle. Reordering them changes which shades spread and how the population responds to a subsequent warming. The [regional experiment](figures/regions.pdf) separately changes which daisies compete for vacancies while preserving every shade.

[The same seven tests](figures/tasks.pdf) compare copies of the nine populations on new light histories with mutation suspended. The population raised under rapid alternation had the smallest temperature error of the nine when each level lasted eight updates and the largest at four. [The test design and replication](experiments/training/README.md#seven-tests-on-copies) distinguish a population's ability to survive exposure from its later performance.

## Data and interpretation

All data are simulated. The main treatment starts with 8,000 identical gray daisies. An update replaces 800 randomly selected adults. Ten updates make one expected lifetime. Time has no assigned duration in years. The planet’s temperature is read before replacement, so a response measured one update later follows one round of births.

A history in the main experiment stops if no parent has sufficient reproductive weight. In specified extensions, adults remain in place and recruitment can resume. Counts of histories with uninterrupted reproduction, the presence of two peaks and temperature error measure different outcomes. In the [two-region test](README_AI.md#the-same-shades-in-different-regions), the west and east share a climate. Each vacancy goes to the offspring of a local parent. Moving the same daisies between regions changes which shades compete for each site while keeping the planet's initial reflectivity fixed.

When the spread of offspring shades is itself inherited, [Figure S3](figures/mutation_profiles.pdf) compares the distributions of shade and mutation size in 72 histories. [Figure S4](figures/mutation_shade.pdf) shows which combinations occur in individual daisies. The [guide](EXPERIMENTS.md#inherited-mutation-size) links the plots to their data. Use `python3 reproduce.py --simulate profiles --out output-p` to repeat both experiments from seed.

The [tests of competition and communication](experiments/competition/) change the information that reaches a growing daisy, the parents available to fill a vacancy, or the time allowed for correction. The same temperature class at the end of each interval can conceal a loss of speed. Run `python3 reproduce.py --simulate competition --out output-c` to regenerate these experiments.

[Table 3](experiments/disconnection/data/table.csv) and its [shade distributions](figures/disconnection.pdf) compare six rules for choosing parents on one planet. Thermally isolated daisies kept temperature closer to the growth optimum on slow cycles. A shared climate gave smaller errors on fast cycles. [Figure S14](figures/response_cycle.pdf) follows reflectivity and temperature through each cycle. The [delay of reflectivity relative to light](experiments/disconnection/README.md#timing-of-the-response) also changed with the cycle length. The [experiment and controls](experiments/disconnection/) distinguish a first correction after a step from the temperature reached much later. The [final censuses](experiments/disconnection/final_census.pdf) show the same populations at a single date or at the extremes of the last cycle.

[Figure S13](figures/step_distribution.pdf) follows a single change in light for 4,000 daisy lifetimes. Under a shared climate, different starting populations approach similar distributions at different speeds. With individual radiation, the mean is close but the width is smaller. [The step and continuation experiments](experiments/plateaus/) also distinguish a missed round of reproduction from the loss of temperature regulation.

## Citation and licenses

The preferred citation is *The evolution of regulation in Daisyworld*, WP0288, Barcelona Computational Foundation, 2026. A public paper DOI is pending. For reproducibility, include the repository URL and the output of `git rev-parse HEAD`. [CITATION.cff](CITATION.cff) contains the citation metadata.

The [Apache License 2.0](LICENSES/Apache-2.0.txt) applies to original code. The simulated data, results, figures and documentation are available under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). This is the BCOM paper-companion exception to the proprietary default, adopted September 27, 2026. See [LICENSE](LICENSE).
