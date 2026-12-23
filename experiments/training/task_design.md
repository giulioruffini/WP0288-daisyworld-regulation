# Exposure and performance on a common set of light histories

## Question

Does selection under fluctuating starlight produce a general improvement in planetary regulation, or does the benefit depend on the subsequent pattern of light? A population can already have a lower temperature error after a sustained change and a higher error at constant irradiance. The separate comparison of two orders of the same irradiances suggests that a vigorous correction may be costly if the star changes again soon. A common test across the nine exposures of Figure S10 can distinguish the effects of timing at fixed amplitude.

## Status before the comparison

We chose this analysis on December 20, 2026 after seeing the distributions and the two-update tests in Figure S10 and the separate order experiment in Table S9. We fixed the comparisons below before running the new sequences. This is a further analysis of existing populations. It uses no new populations for training and makes no claim to independent replication.

## Exposures and copies

Use the 48 sets of nine populations in `experiments/training/data` at public revision `d8e874e2c2833bf6e4ab885556902ba03289984c`. In each set all populations began with identical gray founders, grew for 234 lifetimes and then experienced one lifetime of preparation at mean irradiance without mutation. Start each trial on a new copy. For the primary comparison adjust the mean albedo to founding gray as in Figure S10. Repeat every trial on an unadjusted copy because matching can narrow the range of shades. Keep exact inheritance throughout the trials. The share of each shade can still change by differential reproduction.

## Test inputs

Each trial lasts 240 updates, or 24 mean lifetimes. One task holds irradiance at its mean. Each of six others uses only the two irradiances 12% below and 12% above that mean. In four tasks a level lasts one, two, four or eight updates before a switch. In a fifth, give a random permutation of 120 dim and 120 bright readings drawn independently for each set, common to all nine exposures. In a sixth task retain the same level throughout the trial. For each task also apply the sequence with bright and dim interchanged to a fresh copy. The two constant-mean trials coincide. Together the two trials of each changing-light condition contain 240 dim and 240 bright readings. No task appears in the fitness rule.

Use the original synchronous update and the main stopping rule. Use the same stream for the two directions and across all tests and exposures within a set, `default_rng([288, 181204, seed])`, so the first two replacements of a sustained step can be checked against the previous test. Use a separate stream `default_rng([288, 201220, seed])` to order the shuffled light. Record any interruption for each direction. Never replace a failed population or a missing measurement by a fresh trial.

## Measurement

Measure the root mean square deviation in kelvin from 295.5 K across all 480 readings before replacement, including the first response to every switch. Report medians across the 48 sets for each exposure and task. Give the number of complete pairs and retain interrupted trials separately if any fail. Use the same calculation on fixed gray. Compare the exposures D and E (ordering), D and F (amplitude) and A and F (steady versus strong cycles) within each set. Check the direction in unadjusted populations. Keep the results for each task separate. An aggregate score would require choosing how frequently the planet faces each task.

## Interpretation

The common experiment tests what evolved during exposure and how quickly replacement can use it. It cannot establish that the schedule that favored a trait was also the one best regulated by that trait. The growth criterion acts on each parent's local temperature. We evaluate the subsequent temperature of the planet. The regional interventions ask a separate question about communication through that temperature.

## Confirmation of the reversal across tasks

The first 48 sets of nine exposures suggested a further comparison. Of all nine histories, E gave the smallest root mean square temperature error at eight updates per level and the largest at four in every set. This comparison was chosen **after** the original tests. The following plan fixes a check on new populations before running it.

Use seeds 324001 through 324048 for all nine exposures, including their preparation at mean irradiance. Retain every start and report any failure. Test the prepared populations on the eight- and four-update sequences in the original comparison above, keeping the irradiance levels, duration, complementary trials and scoring unchanged. The primary comparison matches mean albedos. Repeat with the prepared populations before matching. In each set of nine, count a reversal only if E has strictly the lowest error at eight and strictly the highest error at four. A tie or an incomplete set cannot count as success. Report the two counts separately and keep the original 48 sets for the table. The other test sequences and other choices of dwell time are outside this confirmation.

The fresh replication checks sampling variation under the same mathematical rules. It does not establish a general threshold at four or eight updates.
