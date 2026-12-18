"""Verify the table and the comparisons on inherited mutation sizes in S1.11."""
from pathlib import Path
import argparse
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
SCANS = HERE.parent / "studies" / "mutator"
STAGES = ("steady", "3 lifetimes", "20 lifetimes", "steady again")
FIXED = (.002, .004, .008, .016, .032, .064, .128, .2)
EXPECTED = {
    "clip": (0.128, [0.46, 13.27, 6.59, 0.42, 8.12], [0.50, 15.56, 5.47, 0.52, 9.04]),
    "reflect": (0.064, [0.45, 13.27, 6.28, 0.41, 8.05], [0.46, 15.32, 7.88, 0.47, 9.44]),
}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def climates(path):
    """Check all paired runs, the time weights and the choice of a single fixed size."""
    rows = read(path)
    assert len(rows) == 2 * 9 * 12
    sizes = ["heritable"] + [f"fixed {m:g}" for m in FIXED]
    for mode, (winner, first, second) in EXPECTED.items():
        scores = {}
        for version in sizes:
            group = [r for r in rows if r["shades"] == mode and r["version"] == version]
            group.sort(key=lambda r: int(r["seed"]))
            assert [int(r["seed"]) for r in group] == list(range(12))
            x = np.array([[float(r["error: " + k]) for k in (*STAGES, "all")] for r in group])
            # Pool squared errors in proportion to the duration of each stage.
            rms = np.sqrt(np.average(x[:, :4]**2, axis=1, weights=[600, 900, 900, 600]))
            np.testing.assert_allclose(rms, x[:, 4], atol=1e-12, rtol=0.)
            scores[version] = x
            if version in ("heritable", f"fixed {winner:g}"):
                assert not any(int(r["skipped: all"]) for r in group)
            if version == "heritable" and mode == "clip":
                m = np.array([[float(r["size: " + k]) for k in STAGES] for r in group])
                np.testing.assert_array_equal(np.median(m[:, 1:], axis=0).round(3),
                                              [0.004, 0.036, 0.002])
        best = min(sizes[1:], key=lambda k: np.median(scores[k][:, 4]))
        assert best == f"fixed {winner:g}"
        assert all(np.all(scores["heritable"][:, 4] < scores[k][:, 4]) for k in sizes[1:])
        for name, printed in [("heritable", first), (best, second)]:
            actual = np.median(scores[name], axis=0).round(2)
            np.testing.assert_array_equal(actual, printed)
            print(mode, name, actual)


def groups(path):
    rows = read(path)
    assert len(rows) == 72
    for wave, count in (("both_0", 24), ("slow_rms", 24), ("slow_peak", 0)):
        subset = [r for r in rows if r["wave"] == wave]
        assert sorted(int(r["seed"]) for r in subset) == list(range(12, 36))
        assert not any(int(r["skipped"]) for r in subset)
        assert all(r["rule"] == "reflect" for r in subset)
        assert sum(float(r["both"]) >= .90 for r in subset) == count
        print(wave, count, "of 24 populations sustained two peaks")


def memory(path, pilot):
    calibration = [r for r in read(pilot) if r["rule"] == "reflect" and not r["fixed"]]
    def readings(wave):
        a = [float(r["geometric"]) for r in calibration if r["wave"] == wave]
        assert len(a) == 12
        return a
    threshold = np.sqrt(max(readings("slow_rms")) * min(readings("both_0")))
    assert round(threshold, 4) == .0259
    rows = read(path)
    for elapsed, correct in [(0, 48), (100, 26), (600, 24)]:
        by_wave = {}
        for wave in ("both_0", "slow_rms"):
            sample = [r for r in rows if r["wave"] == wave and int(r["elapsed"]) == elapsed]
            assert sorted(int(r["seed"]) for r in sample) == list(range(36, 60))
            assert not any(int(r["missed"]) for r in sample)
            by_wave[wave] = np.array([float(r["geometric"]) for r in sample])
        mixed, single = by_wave.values()
        assert (mixed > threshold).sum() + (single <= threshold).sum() == correct
        assert bool(mixed.min() > single.max()) == (elapsed < 600)
        print(elapsed // 10, "lifetimes of steady light,", correct, "of 48 histories identified")


def categories(path):
    selected = [r for r in read(path) if (r["fast"], r["slow"]) == ("40", "11")]
    assert sorted(int(r["seed"]) for r in selected) == list(range(12))
    assert not any(int(r["skipped"]) for r in selected)
    matches = [r for r in selected if int(r["dates_both"]) == 24]
    assert len(matches) == 6
    assert all(int(r["dates_cells"]) == int(r["dates_split"]) == 24 for r in matches)
    print("Both shade classes met the criterion at every date in 6 of 12 histories.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scans", type=Path, default=SCANS)
    parser.add_argument("--data", type=Path, default=HERE)
    args = parser.parse_args()
    climates(args.scans / "across.csv")
    groups(args.data / "confirm_hybrid.csv")
    memory(args.data / "readout.csv", args.data / "hybrid.csv")
    categories(args.scans / "four_detail.csv")
