"""Compute the radiative balance, local growth and forecasts for two regions."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "daisyworld"))
import switch as sw

SIZES = (5000, 3000)
PAINT = 0.345
BAND = 0.5 / np.sqrt(sw.K)
R = sw.D / sw.N
assert sum(SIZES) == sw.N and R == 0.1 and 0 < sw.OPT - PAINT < sw.OPT + PAINT < 1


def streams(seed, stage):
    return [np.random.default_rng([288, 34077, seed, stage, j]) for j in (0, 1)]


def light(seed):
    rng = np.random.default_rng(seed)
    rng.normal(sw.OPT, 0.02, sw.N)  # Match the unused founding draws in switch.start.
    t = np.arange(46 * sw.PERIOD)
    amplitude = sw.AMP * np.clip(t / (28 * sw.PERIOD), 0, 1)
    return (sw.L0 + amplitude * np.sin(2 * np.pi * t / sw.PERIOD)) * (
        1 + sw.weather(rng.normal(size=len(t)), None)
    )


def temperature(albedo, level=sw.L0):
    return (sw.S * level * (1 - albedo) / sw.SIG) ** 0.25


def combined(west, east):
    return (5 * west + 3 * east) / 8


def state(x):
    return combined(x[0].mean(), x[1].mean())


def update(x, rngs, level, *, mutate=False, climate="shared", rule="both",
           first=False, fixed=None, targets=(sw.TOPT, sw.TOPT)):
    """Apply one synchronous replacement, returning the number of regions that waited.

    A fixed tuple holds an externally supplied base temperature and two patch
    references. A suspended region keeps its adults and is not counted as waiting.
    """
    means = tuple(region.mean() for region in x)
    planet = combined(*means)
    waited = 0
    for j, (a, rng) in enumerate(zip(x, rngs)):
        if rule == ("east", "west")[j]:
            continue
        seen = means[j] if climate == "separate" else planet
        if rule == "masked" and j == 1:
            seen = sw.OPT + (3 / 8) * (means[1] - sw.OPT)
        ref = planet if climate == "global" else means[j]
        t = temperature(seen, level)
        if fixed is not None:
            t, ref = fixed[0], fixed[j + 1]
        local = t + sw.Q * (ref - a)
        cumulative = np.cumsum(np.maximum(0, 1 - sw.K * (local - targets[j]) ** 2))
        if first and j == 0:
            lost = np.r_[rng.choice(2000, 200, replace=False),
                         2000 + rng.choice(3000, 300, replace=False)]
        else:
            lost = rng.choice(len(a), len(a) // 10, replace=False)
        draws = rng.random(len(lost))
        noise = rng.normal(0, sw.MUT, len(lost)) if mutate else 0
        # Always consume the same random draws in paired treatments.
        if cumulative[-1] < 1e-9:
            waited += 1
            continue
        parents = np.searchsorted(cumulative / cumulative[-1], draws, side="right")
        a[lost] = np.clip(a[parents] + noise, 0, 1)
    return waited


def founded():
    return [np.full(size, sw.OPT) for size in SIZES]


def expose(seed, climate):
    """Return one living history, its pause count and an optional donor record."""
    levels = light(seed)
    x = founded()
    g = streams(seed, 1)
    readings = [None] * (len(levels) + 10)
    if climate == "donor":
        y = founded()
        h = streams(seed, 601)
        for t, level in enumerate(np.r_[levels, np.full(10, sw.L0)]):
            if t == len(levels):
                h = streams(seed, 608)
            readings[t] = (temperature(state(y), level), y[0].mean(), y[1].mean())
            update(y, h, level, mutate=t < len(levels))
    pauses = sum(update(x, g, level, mutate=True, climate=climate, fixed=v)
                 for level, v in zip(levels, readings))
    return x, pauses, readings[-10:]


def prepare(x, seed, climate, readings=None):
    """One lifetime of exact copying without changing the historical population."""
    y = [a.copy() for a in x]
    g = streams(seed, 8)
    pauses = sum(update(y, g, sw.L0, climate=climate, fixed=v)
                 for v in (readings if readings is not None else [None] * 10))
    return y, pauses


def paint(x, seed, sign):
    order = np.random.default_rng([288, 87781, seed]).permutation(SIZES[0])
    west = x[0][order]
    west[:2000] = sw.OPT + sign * PAINT
    return [west, x[1].copy()]


def forecast(x, rule, horizon=2):
    """Predict temperature before sampling vacancies and parents.

    The mass at each initial shade includes all its expected descendants.
    Both western strata replace exactly 10%, so the same first-moment update
    applies to each. Inserting a mean into the nonlinear radiative law is
    an approximation. The second step also ignores fluctuations in recruitment.
    """
    assert rule in ("both", "west")
    masses = [np.full(len(a), 1 / len(a)) for a in x]
    predictions = []
    for _ in range(horizon):
        means = [mass @ a for mass, a in zip(masses, x)]
        t = temperature(combined(*means))
        for j, (a, mass) in enumerate(zip(x, masses)):
            if j == 1 and rule == "west":
                continue
            patch = t + sw.Q * (means[j] - a)
            parents = mass * np.maximum(0, 1 - sw.K * (patch - sw.TOPT) ** 2)
            total = parents.sum()
            if total * len(a) >= 1e-9:
                masses[j] = (1 - R) * mass + R * parents / total
            assert np.isclose(masses[j].sum(), 1, rtol=0, atol=1e-12)
        predictions.append(temperature(combined(*(m @ a for m, a in zip(masses, x)))))
    return predictions
