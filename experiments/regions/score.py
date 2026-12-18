"""Score one- and two-update temperature predictions on held-out histories.

Run with a directory containing the six files from run.py. Forecasts use
only pre-replacement data. The observed paths are joined here for scoring.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from run import FIRST, NEW

KEY = ["seed", "date", "sign", "rule"]


def rmse(e):
    return float(np.mean(np.square(e)) ** .5)


def contrast(x):
    y = x.unstack("rule")
    return y["both"] - y["west"]


def scores(folder):
    pre = pd.read_csv(folder / "forecasts.csv").set_index(KEY)
    truth = pd.read_csv(folder / "responses.csv").query('climate == "shared"')
    truth = truth.set_index(KEY)
    assert pre.index.is_unique and truth.index.is_unique
    truth = truth.loc[pre.index]
    assert set(pre.columns) == {"current", "pred1", "pred2"}
    np.testing.assert_array_equal(pre.current, truth.temp0)
    np.testing.assert_array_equal(contrast(pre.current), 0)
    assert not set(FIRST).intersection(NEW)
    assert set(pre.index.get_level_values("seed")) == set(FIRST).union(NEW)
    assert len(pre) == (len(FIRST) + len(NEW)) * 2 * 2 * 2
    for date in ("cycles", "steady"):
        rows = pre.xs(date, level="date").copy()
        real = truth.xs(date, level="date")
        for horizon in (1, 2):
            col = f"temp{horizon}"
            predicted = rows[f"pred{horizon}"]
            linear = pd.Series(index=rows.index, dtype=float)
            for _, group in rows.groupby(["rule", "sign"]):
                assert set(group.index.get_level_values("seed")) == set(FIRST).union(NEW)
                training = group[group.index.get_level_values("seed").isin(FIRST)]
                values = training.current.to_numpy()
                design = np.column_stack((np.ones(len(values)), values - values.mean()))
                a, b = np.linalg.lstsq(design, real.loc[training.index, col], rcond=None)[0]
                linear.loc[group.index] = a + b * (group.current - values.mean())
            take = rows.index.get_level_values("seed").isin(NEW)
            for model, guess in [("persistence", rows.current), ("line", linear),
                                 ("shades", predicted)]:
                e = guess[take] - real[col][take]
                assert len(e) == len(NEW) * 4 and np.isfinite(e).all()
                yield dict(date=date, horizon=horizon, model=model, histories=len(NEW),
                           absolute_K=rmse(e), contrast_K=rmse(contrast(e)),
                           paused_through_horizon=int(real[f"wait{horizon}"][take]
                                                      .groupby("seed").max().gt(0).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = pd.DataFrame(scores(args.folder))
    print(result.round(4).to_string(index=False))
    if args.out:
        result.to_csv(args.out, index=False, mode="x", float_format="%.9g")
