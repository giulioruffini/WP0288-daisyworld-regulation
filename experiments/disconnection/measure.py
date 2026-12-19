"""Reduce the trajectories to paired tests and repeated censuses."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from climate import N, GRAY, P, LIGHTS, NSEED, T, TARGET, PRE, RAMP
from extend import ORDER, LIFE, DURATION, NEUTRAL, levels, location


def rms(z):
    return np.sqrt(np.mean(z**2))


def paired(x, y):
    return np.sqrt((x * x + y * y) / 2)


def table(stats, pairs, end=DURATION):
    """For each random stream combine the two step directions before taking medians."""
    rows = []
    for rule in (*ORDER, "fixed"):
        m = stats[(stats.arm == rule) & (stats.end == end)]
        if m.empty:
            continue
        scores = m.pivot(index="seed", columns="light", values="rms")
        p = pairs[pairs.arm == rule].set_index("seed")
        assert len(p) == len(scores) and not scores.isna().any().any()
        late = paired(scores.down, scores.up)
        rows.append(
            dict(
                arm=rule,
                steady=scores.constant.median(),
                half_lifetimes=p.half_updates.median() / LIFE,
                step=late.median(),
                slow=scores.slow.median(),
                fast=scores.fast.median(),
                dim=scores.down.median(),
                bright=scores.up.median(),
                n=len(p),
                halved=np.isfinite(p.half_updates).sum(),
                still_half=(late <= p.initial / 2).sum(),
            )
        )
    return pd.DataFrame(rows)


def run(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    stats, cross, counts, blocks = [], [], [], []
    final, early = [], []
    windows = [(DURATION - 2000, DURATION - 1000), (DURATION - 1000, DURATION)]
    later = [(NEUTRAL - 20000, NEUTRAL - 10000), (NEUTRAL - 10000, NEUTRAL)]
    stimuli = {condition: levels(condition, NEUTRAL) for condition in LIGHTS}
    for rule in (*ORDER, "fixed"):
        for seed in range(NSEED if rule != "fixed" else 1):
            trials = {}
            neutral = rule in ORDER[-2:]
            length = NEUTRAL if neutral else DURATION
            for condition in LIGHTS:
                if rule == "fixed":
                    means = np.full(length * LIFE + 1, GRAY)
                    sd = np.zeros(length + 1)
                    missed = np.zeros(length * LIFE, dtype=bool)
                elif not neutral or condition == LIGHTS[0]:
                    with np.load(location(folder, rule, condition, seed)) as z:
                        means = z["mean"]
                        sd = z["sd"]
                        missed = z["missed"]
                        hist = z["hist"]
                        assert np.all(hist.sum(axis=1) == N)
                assert len(means) == length * LIFE + 1 and abs(means[0] - GRAY) < 1e-14
                light = stimuli[condition][: length * LIFE]
                err = T(means[:-1], light) - TARGET
                if condition in ("down", "up"):
                    trials[condition] = err[PRE : DURATION * LIFE]
                    if condition == "down":
                        state = means[: PRE + 1].copy()
                    else:
                        np.testing.assert_array_equal(state, means[: PRE + 1])
                keys = dict(arm=rule, light=condition, seed=seed)
                if rule != "fixed":
                    if condition == "constant":
                        selected = err[400 * LIFE : 500 * LIFE]
                        early.append(
                            dict(
                                **keys,
                                start=400,
                                end=500,
                                average_T=TARGET + selected.mean(),
                                sd_T=selected.std(),
                                rms=rms(selected),
                            )
                        )
                    for endpoint in [DURATION, NEUTRAL] if neutral else [DURATION]:
                        pick = [("end", endpoint)]
                        if condition in P:
                            period = P[condition] // LIFE
                            pick = [
                                ("min", endpoint - period // 4),
                                ("max", endpoint - 3 * period // 4),
                            ]
                        for phase, tick in pick:
                            final.append(
                                dict(
                                    **keys,
                                    end=endpoint,
                                    phase=phase,
                                    at=tick,
                                    mean_A=means[tick * LIFE],
                                    sd=sd[tick],
                                    **{f"b{i:02}": h for i, h in enumerate(hist[tick])},
                                )
                            )
                if condition in P and rule in ORDER[:2]:
                    for i, s in enumerate(range(RAMP, DURATION * LIFE, 4000), 1):
                        blocks.append(
                            dict(
                                **keys,
                                block=i,
                                rms=rms(err[s : s + 4000]),
                                end_A=means[s + 4000],
                                end_sd=sd[(s + 4000) // LIFE],
                            )
                        )
                for start, end in windows + (later if neutral else []):
                    base = dict(**keys, start=start, end=end)
                    idx = slice(start * LIFE, end * LIFE)
                    e = err[idx]
                    row = dict(
                        **base,
                        average_T=TARGET + e.mean(),
                        sd_T=e.std(),
                        rms=rms(e),
                        mean_A=means[idx].mean(),
                        average_sd=sd[start:end].mean(),
                        n_paused=int(missed[idx].sum()),
                        total_paused=int(missed[: end * LIFE].sum()),
                    )
                    phases = [("all", slice(start, end))]
                    if condition in P:
                        p = P[condition]
                        step = p // LIFE
                        assert start % step == 0 and end % step == 0 and step % 4 == 0
                        phases = [
                            ("min", slice(start + 3 * step // 4, end, step)),
                            ("max", slice(start + step // 4, end, step)),
                        ]
                        if rule != "fixed":
                            sine = np.exp(-2j * np.pi * np.arange(p) / p)
                            first = means[idx].reshape(-1, p).mean(0) @ sine
                            row.update(
                                lag=-np.angle(
                                    first
                                    / (light[start * LIFE : start * LIFE + p] @ sine)
                                )
                                * p
                                / (2 * np.pi),
                                amplitude=2 * abs(first) / p,
                            )
                    stats.append(row)
                    if rule == "fixed":
                        continue
                    for phase, ti in phases:
                        v = means[::LIFE][ti]
                        d = sd[ti]
                        h = hist[ti, :].sum(0)
                        assert h.sum() == N * len(v)
                        counts.append(
                            dict(
                                **base,
                                phase=phase,
                                samples=len(v),
                                mean_A=v.mean(),
                                within=d.mean(),
                                pooled=np.sqrt(v.var() + np.mean(d**2)),
                                **{f"b{i:02}": s for i, s in enumerate(h)},
                            )
                        )
            combined = paired(trials["down"], trials["up"])
            threshold = combined[0] / 2
            crossing = np.flatnonzero(combined <= threshold)
            cross.append(
                dict(
                    arm=rule,
                    seed=seed,
                    initial=combined[0],
                    half_updates=crossing[0] if crossing.size else np.inf,
                    minimum=combined.min(),
                    first=combined[1],
                    after10=combined[100],
                    signed_down=trials["down"][-10000:].mean(),
                    signed_up=trials["up"][-10000:].mean(),
                )
            )
    x, y = pd.DataFrame(stats), pd.DataFrame(cross)
    for name, obj in [
        ("windows", x),
        ("last", pd.DataFrame(final)),
        ("early", pd.DataFrame(early)),
        ("paired", y),
        ("counts", pd.DataFrame(counts)),
        ("repeated", pd.DataFrame(blocks)),
        ("table", table(x, y)),
        ("late_neutral", table(x, y, NEUTRAL)),
    ]:
        obj.to_csv(out / (name + ".csv"), float_format="%.14g", index=False)
    print(table(x, y).round(3).to_string(index=False))
    print(table(x, y, NEUTRAL).round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path)
    parser.add_argument("data", type=Path)
    a = parser.parse_args()
    run(a.paths, a.data)
