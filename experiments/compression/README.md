# Temperature records under periodic and irregular sunlight

In Section 3.1 the living surface kept temperature closer to the growth
optimum than fixed gray. In Section S5.6 we ask when those smaller swings
also shorten a description of the temperature record. Each comparison
uses identical sunlight for the two surfaces and the 540 readings before
replacement in the final 18 cycles. We reset the encoder for each record.

## Matched histories

The [simulation histories](../temperature/data/histories.csv) and the
[lossless LZ78 codec](../../src/daisyworld/coding.py) come from this checkout.
The replay uses the
standard population with competition, thermal communication and mutation
throughout. The fixed gray calculation holds albedo at the founders' value.

| Series | Light schedule | Seeds | Completed | Mean LZ78 bits per reading at 1 K, fixed gray | Living |
| --- | --- | --- | ---: | ---: | ---: |
| `sine` | Periodic, 29% amplitude | 12001–12100 | 100 | 4.38 | 6.37 |
| `fresh` | Same cycle with fluctuations | 12001–12100 | 100 | 7.99 | 7.35 |
| `gradual` | 50% amplitude with fluctuations | 7–106 | 83 | 8.88 | 7.76 |
| `late` | Same final light as gradual, delayed rise | 7–106 | 25 | 8.88 | 7.81 |

For the first two rows, each seed starts two populations of identical
gray daisies with the same stream of random numbers for reproduction.
The light follows the same sinusoid, with amplitude increasing over 28
cycles to 0.36 in units of the solar constant. Only `fresh` includes the
correlated multiplicative fluctuations from Section S1.1. They act from
founding. Each population therefore evolves under its own light history.
All 100 pairs complete both schedules. Adding fluctuations reverses the
ordering of the two LZ78 lengths in every pair at all four resolutions.
The 100 periodic fixed gray records are identical.

The last two rows reuse the completed histories of the main experiment
at amplitude 0.63. These means describe survivors. The differences between
the second and third rows do not isolate amplitude, since the seeds and
the share of histories that complete the experiment also differ. Section
S5.6 reports the delayed results separately.

## Removing one interaction from founding

The [paired comparisons](data/paired.csv) use the same 100 seeds for
each light schedule at 29% amplitude. Each contrast holds sunlight
fixed. The intact population has both competition and thermal feedback.
The isolated population still competes for sites, with reproductive
weights evaluated on a gray reference surface. In the inherited-site
control a vacancy always goes to the previous occupant's offspring,
even if the original thermal rule would prevent reproduction. All arms
share the same mutation draws and vacancies until a run stops. A positive
saving means the reference took more bits than the intact population.

| Fluctuating sunlight at 1 K | Complete pairs | Reference RMS (K) | Intact RMS (K) | Mean saving (bits per reading) |
| --- | ---: | ---: | ---: | ---: |
| Fixed gray | 100 | 15.3 | 11.5 | 0.64 |
| Inherited sites | 100 | 15.3 | 11.5 | 0.64 |
| Thermal feedback removed | 33 | 31.3 | 11.5 | 2.23 |

The [interruption log](data/interruptions.csv) gives each isolated
population's number of completed updates before its first interruption.
A value of 1,380 means that it finished. It also gives the count of
updates at which all reproductive weights would have vanished under
the ordinary rule in the inherited-site population. All 100 noisy
histories in this control reached such an update. We leave the
inherited-site rule in force throughout exposure. Its 100 complete
temperature records provide a physical comparison. They cannot establish
that reproduction would have continued under the ordinary rule.

[The extra records](data/interactions.csv) use the same columns and
four resolutions as the original records. The signal names in the
files are `closed` for both interactions, `separate` for no thermal
communication and `inherited` for no competition. Each complete pair
in fluctuating sunlight showed a lower RMS error and a shorter LZ78
record for the intact population at all four resolutions. With strictly
periodic light the mean saving reversed sign for fixed gray and inherited
sites. For a common encoder, record length and resolution the difference in
compressed length is an empirical proxy for the change in complexity.
A decoder and one lossless record give an upper bound on the complexity
of that record, up to a fixed description cost. Subtracting two such
bounds gives no bound on the difference. The Good Algorithmic Regulator
Theorem in Section 4.2 concerns shortest descriptions and requires
additional assumptions to infer prior information in the regulator.

## Matched trials after evolution

[The phase trials](data/after.csv.gz) and [their summary](data/after_summary.csv)
give Section S1.4's one-cycle comparison. We save the population after
each of the 30 replacements in cycle 46. Light continues from that phase,
including the random fluctuation already present there. For the dates
after cycle 46, we extend Equation (S2) with 30 fresh Gaussian draws
from NumPy's generator seeded with `[288, seed, 60223]`. All populations
in a family use the same timeline. The test draws for vacancies and parent
choice follow Table S2, seeded with `[288, seed, phase, 60221]`. We stop
at the first missed replacement, keep the number of completed updates
and leave the RMS error undefined for an incomplete trial.

The 67 interrupted isolated histories have no phase trials. In the 33
that completed evolution, 501 of 990 starts passed after restoration.
The other 489 stopped immediately. In 495 of those 501 complete pairs
the isolated population had smaller RMS error after restoration. The
intact partners passed all 30 starts in all 100 histories. After competition
returned, 2,897 of 3,000 starts passed. The other 103 stopped at entry.
With thermal communication disabled at test no population beat fixed
gray in a completed trial. Each population supplies repeated phase
measurements. The 33 paired survivors support a conditional comparison
of accuracy.

The independent checker reconstructs the irradiances and follows site
ancestry after mutation stops. It compares all 25,980 trials with both
light schedules, including every start and end state, the first failed
update, and the error wherever defined. It also counts phrases using
tuples to check 2,932 encoded records at 29% amplitude, including the
records at all four resolutions. The smooth comparison reproduces the
12,000 original communication trials in Table S2.

## Encoding and verification

For a temperature `T` and a bin width `d` in kelvins we encode `floor(T/d)` on [0, 512) K. We use
the same origin and bin edges on both surfaces. A reading on fixed gray
and one on the living planet refer to the same update. In
[records.csv](data/records.csv) each row identifies a series, seed,
surface (`fixed` or `closed` for living) and bin width. The
[summary](data/summary.csv) gives means and the number of living records
with shorter LZ78 descriptions. A positive saving means fixed gray used
more bits. The widths are 0.5, 1, 2 and 5 K.

* The fixed-width code sends both bounding indices once, then the offset
  of each reading from the lower index. The minimum common width is the
  bit length of the difference between the two indices. At 1 K the two
  indices cost 18 bits together. In every completed gradual history the
  540 readings take 3,798 bits on fixed gray and 3,258 on the living
  surface, including those 18 bits.
* LZ78 encodes the absolute bin indices with the full alphabet. Divide the
  bit count including the header by 540. The mean paired difference in
  the gradual histories is 1.1161 bits per reading. Table S12 rounds the
  two record means separately. Compute the difference before rounding.
  The two codes provide separate comparisons. Neither the finite LZ78
  length per reading nor the difference between code lengths estimates
  the mutual algorithmic information in Section 4.2.

The replay compares all 200 histories at 29% amplitude against
[the temperature histories](../temperature/data/histories.csv), checking the light sequence,
uninterrupted reproduction, final shades, next eight random draws and
RMS errors. For the other schedules it reads the archived temperatures
and irradiances in [the trajectories](../../src/daisyworld/data/gray/trajectories.npz) and checks
both surfaces against [the information records](../../src/daisyworld/results/gray/information.csv) at all
four resolutions. Both decoders recover every bin of every record in order.

## Reproduction from the repository root

```sh
python3 experiments/compression/check.py
python3 experiments/compression/compare.py --out output-coding
python3 experiments/compression/interactions.py --records output-coding/records.csv --out output-coding/exposure --workers 4
python3 experiments/compression/after.py --audit output-coding/exposure/interruptions.csv --out output-coding/after --workers 4
python3 experiments/compression/check_after.py --data experiments/compression/data --workers 4
```

The [summary check](check.py) uses the supplied records. [The coding replay](compare.py)
regenerates the records for fixed gray and the intact surface. [The exposure replay](interactions.py)
removes one interaction from founding. [The phase replay](after.py) tests those populations.
[The independent check](check_after.py) reconstructs the noisy histories and both sets of phase trials.
Use `python3 reproduce.py --evolution` to run these calculations and compare each regenerated
table with the supplied measurements.
