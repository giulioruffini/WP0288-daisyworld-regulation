"""Read the actual populations and evaluate the exact one-update response.

Both the unmodified populations at the end of preparation and their matched
copies are analyzed. The comparison never fits a response to a histogram.
"""

from argparse import ArgumentParser
import csv
from pathlib import Path
import sys

import numpy as np

from simulate import ARMS, BINS, HERE, LIMIT, PREP, RISE, SEEDS, STEPS, WINDOW, irradiance, sw

sys.path.insert(0, str(Path(sw.__file__).resolve().parent))
from rechallenge import match_mean  # noqa: E402

R = sw.D / sw.N
ERRORS = np.linspace(-12.0, 12.0, 97)  # Kelvin relative to the growth optimum.
EDGES = np.linspace(0.0, 1.0, BINS + 1)


def response(a, errors=ERRORS):
    """Expected signed change in albedo for each prescribed temperature error."""
    x = a - a.mean()
    w = np.maximum(0.0, 1 - sw.K * (np.asarray(errors)[:, None] - sw.Q * x) ** 2)
    if np.any(w.sum(axis=1) < 1e-9):
        raise ValueError("A proposed trial has no eligible parent")
    return R * (w * x).sum(axis=1) / w.sum(axis=1)


def moments(a):
    x = a - a.mean()
    v, third = np.mean(x * x), np.mean(x**3)
    den = 1 - sw.K * sw.Q**2 * v
    assert np.max(sw.K * (sw.Q * x) ** 2) < 1 and den > 0
    chi = 2 * R * sw.K * sw.Q * v / den
    bias = -R * sw.K * sw.Q**2 * third / den
    return dict(mean=a.mean(), sd=a.std(), variance=v, third=third, chi=chi, bias=bias)


def check_curve(a, curve, stats):
    """Use the prospective parents directly, then check the moment expansion."""
    mean = a.mean()
    for e, observed in zip(ERRORS[::8], curve[::8]):
        L = sw.SIG * (sw.TOPT + e) ** 4 / (sw.S * (1 - mean))
        t = (sw.S * L * (1 - mean) / sw.SIG) ** 0.25
        w = np.maximum(0, 1 - sw.K * (t + sw.Q * (mean - a) - sw.TOPT) ** 2)
        assert abs(R * (np.average(a, weights=w) - mean) - observed) < 1e-12
        if w.min() > 0:
            den = 1 - sw.K * (e * e + sw.Q**2 * stats["variance"])
            expected = R * sw.K * sw.Q * (2 * e * stats["variance"] - sw.Q * stats["third"]) / den
            assert abs(observed - expected) < 1e-12
    h = 1e-4
    left, right = response(a, [-h, h])
    assert abs((right - left) / (2 * h) - stats["chi"]) < 2e-11
    assert abs(curve[len(curve) // 2] - stats["bias"]) < 1e-13


def step_test(a, seed):
    """Apply the two-update criterion to fresh copies. Keep the two signs paired."""
    errors = []
    for sign in (-1, 1):
        x = a.copy()
        level = sw.L0 * (1 + sign * 0.12)
        rng = np.random.default_rng([288, 181204, seed])
        trial = []
        for t in range(3):
            temp = (sw.S * level * (1 - x.mean()) / sw.SIG) ** 0.25
            trial.append(temp - sw.TOPT)
            if t < 2:
                before = sw.update(x, level, rng, False)
                assert before is not None and abs(temp - before) < 1e-10
        errors.append(trial)
    e0, e1, e2 = np.sqrt(np.mean(np.square(errors), axis=0))
    return dict(error0=e0, error1=e1, error2=e2, rapid=int(e2 <= 0.5 * e0))


def load(folder=HERE / "data"):
    """Read paired exposures, verifying the state before and after preparation."""
    records = {}
    for name in ARMS:
        with np.load(folder / f"{name}.npz") as f:
            np.testing.assert_array_equal(f["seeds"], SEEDS)
            done, x, y = f["completed"], f["final"], f["prepared"]
            assert x.shape == y.shape == (len(SEEDS), sw.N)
            assert all(((a >= 0) & (a <= 1)).all() for a in (x, y))
            assert (done == STEPS + PREP).all(), (name, done)
            end = f["continued"]
            assert end.shape == (len(SEEDS),)
            if name in ("smooth", "strong"):
                assert (end == LIMIT).all()
            elif name == "alternating":
                np.testing.assert_array_equal(np.quantile(end, [0, 0.5, 1]), [2379, 2543, 2739])
            else:
                assert (end == STEPS).all()  # No continuation for these six arms.
            assert f["hist"].shape == (len(SEEDS), WINDOW, BINS)
            assert (f["hist"].sum(axis=2) == sw.N).all()
        for i, seed in enumerate(SEEDS):
            assert np.isin(y[i], x[i]).all()  # No mutation during preparation.
            matched, factor = match_mean(y[i])
            assert abs(matched.mean() - sw.OPT) < 1e-12
            assert abs(matched.std() - factor * y[i].std()) < 1e-12
            records[name, seed] = (y[i], matched, factor)
    return records


def measurements(folder=HERE / "data"):
    records = load(folder)
    for (name, seed), (original, matched, factor) in records.items():
        levels = irradiance(name, seed)
        if name == "strong":
            mild = irradiance("smooth", seed)
            np.testing.assert_allclose(
                levels - sw.L0, (mild - sw.L0) * (0.40 / 0.24), rtol=0, atol=1e-15
            )
        if name == "alternating":
            smooth = irradiance("smooth", seed)
            np.testing.assert_array_equal(
                np.sort(levels.reshape(-1, 30), axis=1), np.sort(smooth.reshape(-1, 30), axis=1)
            )
        for corrected, a in enumerate((original, matched)):
            stats = moments(a)
            curve = response(a)
            check_curve(a, curve, stats)
            counts = np.histogram(a, bins=EDGES)[0]
            assert counts.sum() == sw.N
            yield dict(
                history=name,
                seed=seed,
                matched=corrected,
                factor=factor if corrected else 1.0,
                **stats,
                dim_12=curve[0],
                bright_12=curve[-1],
                full_rms=np.sqrt(np.mean((levels[RISE:STEPS] / sw.L0 - 1) ** 2)),
                **step_test(a, seed),
            )


def analyze(folder, output):
    import pandas as pd

    rows = list(measurements(folder))
    d = pd.DataFrame(rows)
    for matched in [0, 1]:
        grouped = d.loc[d.matched == matched]
        summary = grouped.groupby("history").median().loc[list(ARMS)]
        print("Matched means" if matched else "Original means")
        print(summary[["mean", "sd", "chi", "bias", "dim_12", "bright_12"]].to_string())
        wide = grouped.pivot(index="seed", columns="history", values="chi")
        ratio = wide["alternating"] / wide["smooth"]
        assert (wide["strong"] > wide["smooth"]).all()
        assert (wide["alternating"] > wide["strong"]).all()
        higher = wide["strong"] / wide["smooth"]
        assert round(float(higher.median()), 2) == (5.54 if matched else 4.83)
        print("Stronger / weaker smooth cycles, median ratio", higher.median())
        if matched:
            np.testing.assert_allclose(grouped.error0, grouped.error0.iloc[0], rtol=0, atol=1e-10)
        for arm, expected in (("smooth", 0), ("alternating", 48), ("strong", 48)):
            tests = grouped[grouped.history == arm]
            assert len(tests) == 48 and tests.rapid.sum() == expected
            print(
                arm,
                "rapid",
                expected,
                "of 48, median error at 0 and 2",
                tests.error0.median(),
                tests.error2.median(),
            )
        assert (ratio > 1).all()
        assert round(float(ratio.median()), 2) == (9.55 if matched else 8.47)
        assert np.allclose(
            grouped[grouped.history.isin(["slow", "smooth", "alternating", "combined"])].full_rms,
            0.24 / np.sqrt(2),
            rtol=0,
            atol=1e-14,
        )
        print(
            "Alternating / smooth, paired slopes:",
            int((ratio > 1).sum()),
            "of",
            len(ratio),
            "larger. Ratio quantiles",
            np.quantile(ratio, [0, 0.1, 0.5, 0.9, 1]),
        )
    reference = HERE / "data" / "summary.csv"
    if reference.is_file():
        pd.testing.assert_frame_equal(
            pd.read_csv(reference), d, check_exact=False, rtol=0, atol=1e-12
        )
    if output:
        with output.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    elif not reference.is_file():
        raise FileNotFoundError(reference)
    print("Checked", len(rows), "one-update response curves.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--out", type=Path, help="Save a new table in addition to checking the archive.")
    opt = p.parse_args()
    analyze(opt.data, opt.out)
