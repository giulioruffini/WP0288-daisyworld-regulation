# Tests of populations raised under different thermal signals

The first comparison starts the test at each phase of the cycle. The second asks how the answer changes if we prepare the populations before applying a sustained step. The two comparisons use different temperature rules, so an effect in one need not have the same size in the other.

## Starting at each phase of the cycle

We chose the phase comparisons on December 22, 2026, before running the new trials. The [exposure histories](../temperature/data/histories.csv) and the earlier end-of-cycle preparation check were already known. We did not preregister the study.

For each of 100 seeds, one population evolved with communication and one without it. Both competed for sites under the same smooth variation in sunlight. We used the normal rule for both populations at test to measure the effect of prior communication. We also tested both populations without communication to measure the immediate effect of closing the channel. The [replay](factorial.py) checks the original shades, sunlight and random state. We included all seeds.

A trial begins after one of the 30 replacements in cycle 46. We keep the original distribution of shades, continue the sunlight from that phase and suspend mutation. In the first cycle we record 30 physical temperatures before replacement. The comparison with fixed gray uses the same sunlight. For a score spanning phases, we give every retained phase equal weight within a population by pooling squared errors before taking the square root. In paired comparisons we retain the same phases on both sides. Each pair of populations counts once.

The original plan included a second cycle and a continuation in which adults could wait through gaps in reproduction. The uninterrupted analysis stops at the first missed replacement. The [eligibility register](data/eligibility.csv.gz) records both outcomes. The continuation measures the physical temperature if all adults can wait. Its later readings do not establish that the population could replace its adults.

We repeated the comparison with the local offset measured relative to founding gray, so that only the planetary temperature could transmit a change in mean shade. In a separate [step test](data/feedback_steps.csv.gz) we held irradiance at 12% below or above its common mean. We retained the original shades, restored the normal temperature rule and recorded failures separately in each direction.

## Preparing the populations of Figure S1

In [Figure S1](../../figures/temperature.pdf), we measured error under the rule that had governed selection throughout exposure. An exploratory follow-up used all 200 populations from the two histories `thermal` and `separate`. We recovered their final individual albedos and verified them against the archived digests. Both groups then competed under the normal shared temperature rule, with mutation suspended.

In the common test we first allow ten updates at mean light. Two trials start from the same prepared population, one with sustained dimming and the other with sustained brightening, each by 12%. We record failures during preparation and testing. The error at each date is the square root of the mean of the squared departures from 295.5 K across the two signs. We measure it at onset and after one, two and nine updates. A population corrects rapidly if its error at update two is at most half the initial error.

The other two preparations omit the ten updates. One matches founding albedo by translating and scaling shades. The other preserves every shade and sets the initial light so that the planet begins at the growth optimum. These comparisons separate the effect of the initial mean from the response of the distribution. [All three preparations](data/feedback_history.csv) use the same random draws in each pair.
