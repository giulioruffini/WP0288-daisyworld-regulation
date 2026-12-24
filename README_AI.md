# Checking the evidence for regulation in Daisyworld

**WP0288 · Draft 20 · The evolution of regulation in Daisyworld**

Giulio Ruffini and Francesca Castaldo

The paper asks how selection among daisies can produce a population that regulates planetary temperature. This guide follows the five-figure article and supplement linked to this revision. Cite the paper, the figure or table, the files you read and the output of `git rev-parse HEAD`. Separate a calculation on saved records from a simulation you repeated. The [experiment index](EXPERIMENTS.md) gives the source of each figure and table.

A useful question for a reader or an assistant is

> Did thermal communication during evolution make regulation more reliable? Count interruptions after communication returned. Among starts that both populations completed, which population had the smaller error?

## Units and comparisons

A **population** consists of the daisies on one simulated planet. Its **history** begins with the founders. A **trial** starts from a specified population state, including all the inherited shades. Two trials can start from the same state and receive different light. A **pair** shares specified random draws, so a comparison within a pair differs from a comparison between unrelated populations.

In [Algorithm 1](src/daisyworld/switch.py) the 8,000 sites stay occupied. Each update replaces a random 800 adults, so a mean lifetime lasts ten updates. The common light cycle lasts 30 updates. Its amplitude is a fraction of mean irradiance. The measured error is the square root of the mean squared departure from 295.5 K, in kelvins. The average can run over time within a trial or over the two signs of a step at a given date. The caption and data determine which.

**Competition** lets parents contribute offspring to vacancies across the population. Without competition each vacancy goes to the previous occupant's offspring. Mutation still changes shade. **Thermal communication** means that the albedo of the population affects each daisy's chance of reproducing. Without this channel, selection uses the temperature and albedo of a fixed gray reference surface. We still calculate the physical temperature of the living planet from its own albedo. The [rules and preparations](experiments/regulation/) distinguish this intervention from suppressing the planetary signal only during a test.

## Restoration in Figure 4 and Table S2

Under periodic sunlight at 29% amplitude, 100 matched pairs evolved with and without communication. At every phase in the last cycle, we started a test with communication on and mutation off. The two populations received the same subsequent light. All 30 starts from one population share its evolutionary history.

Run this example at the repository root with Python 3. It reads the [eligibility register](experiments/regulation/data/eligibility.csv.gz) and requires only the standard library. The field `n01` counts eligible parents at the first replacement. An interrupted cycle has no completed-cycle error.

```sh
python3 - <<'PY'
import csv, gzip
from collections import Counter

pairs = {}
with gzip.open("experiments/regulation/data/eligibility.csv.gz", "rt", newline="") as stream:
    for row in csv.DictReader(stream):
        arm = row["evolution"]
        if row["cycle"] != "1" or row["test"] != "closed" or arm not in {"closed", "separate"}:
            continue
        key = int(row["seed"]), int(row["phase"])
        pair = pairs.setdefault(key, {})
        assert arm not in pair
        pair[arm] = row

assert set(pairs) == {(s, p) for s in range(12001, 12101) for p in range(1, 31)}
failures = Counter()
completed = smaller = 0
for (seed, phase), pair in pairs.items():
    intact, restored = pair["closed"], pair["separate"]
    assert intact["status"] == "completed"
    if restored["status"] == "failed":
        assert int(restored["n01"]) == 0 and not restored["rms_if_completed"]
        failures[seed] += 1
    else:
        assert restored["status"] == "completed"
        completed += 1
        smaller += float(restored["rms_if_completed"]) < float(intact["rms_if_completed"])
print("Restored starts that failed:", sum(failures.values()), "of", len(pairs))
print("Populations with a failed start:", len(failures))
print("Lower error after restoration:", smaller, "of", completed, "completed pairs")
PY
```

The expected counts are exact.

```text
Restored starts that failed: 1412 of 3000
Populations with a failed start: 100
Lower error after restoration: 1580 of 1588 completed pairs
```

All 3,000 starts with communication throughout completed the cycle. Every restored population failed at some phases and regulated at others. Selecting only complete pairs reverses the impression one might get from failure rates alone. The accuracy comparison is conditional on both tests finishing. For uncertainty across independent histories, resample whole seed pairs, keeping their phases together.

In [Table 4B](experiments/persistence/) the corresponding numerator is 1,413. That experiment uses a different seed set. A strict failure is the first missed replacement during the test cycle. A lenient failure requires a gap longer than ten updates with all adults allowed to wait. [Table 4A](experiments/controls/data/histories.csv) instead counts entire populations during exposure.

## Evidence for the other claims

| Claim | Evidence and comparison | Limit of the inference |
|---|---|---|
| A regulating population can evolve from gray founders (Figure 2, Table 2) | [The register](experiments/regulation/exposure_starts.csv) contains 100 pairs, or 200 histories. Of these, 83 gradual and 25 delayed histories completed exposure. For each of the 83, compare the [living and fixed errors](experiments/regulation/data/turnover.csv) under the same light. Their means over the final 18 cycles were 13.8 K and 27.8 K. | The means describe the 83 survivors. The other 17 matter for persistence. The matched fixed surface has no population that can fail to reproduce. |
| Two groups can correct more rapidly than one (Table 3) | Compute the [first crossing](experiments/plateaus/data/audit.csv) separately for each direction. Compare with [populations raised on cycles](experiments/plateaus/data/trained.csv). Both directions reached half the initial error by the first observed update in all 16 two-group populations. | Mutation is active here. A first crossing does not guarantee that the correction lasted. |
| Period affects the distribution that evolves (Figure 3) | The [survey](src/daisyworld/phase.py) makes 40 starts per setting. Compare split, failed and remaining outcomes on the [measured grid](figures/WP0288_irradiance.html). | The colored surface interpolates measured frequencies. A deep trough between two peaks and a high [polarization index](experiments/figures/) are distinct observations. |
| Competition affects acquisition (Section 3.3) | In the [recorded climate study](experiments/plateaus/data/recording.csv), select `match=mean`. Compare `trained=shared` with `trained=own` under the same step test. The [score check](experiments/regulation/check_scores.py) finds 100 versus zero populations that halved error at update two. | Forced inheritance prevents a lineage from gaining sites at another's expense. It also guarantees births regardless of temperature. |
| Communication affects reliability under noisy light (S1.4) | Check the [exposure log](experiments/compression/data/interruptions.csv) before the [phase trials](experiments/compression/data/after.csv.gz). Only 33 of 100 populations without communication reached testing. Of their 990 starts, 501 completed the cycle. Of those, 495 had less error than the matched intact population. | A missing exposure cannot contribute 30 observations at test. A fluctuation during evolution can change which populations reach testing. |
| Past exposure improves some responses and impairs others (Figure 5) | Use [83 matched pairs](experiments/paired/data/seeds.csv) with starting albedo matched. Compare changed and unchanged light separately. The [time series](experiments/learning/data/course.csv.gz) uses 78 histories. [Dates of loss](experiments/regulation/data/deadline_dates.csv) distinguish rapid correction from the later merger of peaks. | Transfer demonstrates a benefit of past exposure on a specified task. It gives no direct measure of shared algorithmic information. |
| Smaller fluctuations need not compress better (Sections 3.1, 4.3 and S5.6) | In [the paired table](experiments/compression/data/paired.csv), select `bin_K=1` and `reference=fixed`. With periodic light the fixed and living records take 4.38 and 6.37 LZ78 bits per reading. With added fluctuations they take 7.99 and 7.35. In both comparisons the living planet has the lower RMS error. | For each 540-reading record, fix the encoder, bin origin and resolution. A lossless description bounds the complexity of one record up to a decoder cost. The difference between two lengths is an empirical proxy for the change in complexity. It gives no bound on that change. Transfer measures the benefit of experience and leaves the amount of information shared at the outset undetermined. |
| The arrangement of competitors matters (S6.3) | [Rearrangement](experiments/regions/organization.csv) changes competition within regions while preserving the planet's initial shade histogram. [The regional register](experiments/regulation/regional_starts.csv) separates the first batch and replication. | Shuffling diagnoses the effect of spatial segregation. How segregation arose is a different question. |

## Checks and further tests

[Install the pinned environment](README.md#reproduce-the-results). Use `python3 results/summarize.py` to check 271 results from the archived data. Use `python3 reproduce.py --out output` for the data, model and drawing checks. [The simulation options](EXPERIMENTS.md#simulation-options) distinguish replays from seed, auxiliary studies and the much longer survey. Counts must agree exactly. For newly calculated decimal entries the tolerance is 10⁻⁹ absolute or relative. A different PDF encoding can change a file hash without changing a temperature.

[Additional worked comparisons](COMPARISONS.md) cover the effect of the duration of a disturbance, spatial rearrangement, heritable variation and the timing of the response.

**Proposed test.** Communication during evolution changes several properties of the shade distribution. To test whether the separation of the groups accounts for some failures, compare matched artificial distributions that preserve the initial mean albedo and vary the separation while holding the group sizes fixed. Use every phase, restore both interactions, and record interruptions and conditional errors separately. This manipulation has no reported outcome here.
