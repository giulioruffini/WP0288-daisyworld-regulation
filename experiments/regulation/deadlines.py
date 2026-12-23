"""Compare deadlines within each original gradual history at the same dates."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def dates(x, stage):
    """First check from which the property holds (or stays absent) to the end."""
    out = pd.DataFrame(index=x.index)
    criteria = dict(peaks=x.split.eq(1), two=2*x.E2 <= x.E0, nine=2*x.E9 <= x.E0)
    for name, criterion in criteria.items():
        required = criterion if stage == "exposure" else ~criterion
        assert required.columns.to_list() == list(range(0, required.columns.max() + 1, 3))
        # During acquisition a failed preparation breaks a streak of successes.
        # The ending requirement holds at the last date for every seed.
        sustained = required.iloc[:, ::-1].cummin(axis=1).iloc[:, ::-1]
        assert sustained.iloc[:, -1].all() and (~sustained.iloc[:, 0]).all()
        out[name] = sustained.idxmax(axis=1)
    return out


def compare(location):
    df = pd.read_csv(location / "lifetimes.csv.gz")
    # File rounding of the archived kelvin readings cannot affect a classification.
    for col in ("E2", "E9"):
        assert (2*df[col] - df.E0).abs().min() > 1e-8
    histories = []
    for stage, group in df.groupby("stage"):
        x = group.pivot(index="seed", columns="lifetime", values=["E0","E2","E9","split"])
        assert len(x) == 83
        t = dates(x, stage)
        missing = x.E0.isna().any(axis=1)
        assert not x.split.isna().any().any()
        assert x.E0.isna().equals(x.E2.isna()) and x.E0.isna().equals(x.E9.isna())
        print(stage, "median date in lifetimes", t.median().to_dict())
        print("  earlier or tied for nine vs two", (t.nine < t.two).sum(), (t.nine == t.two).sum())
        if stage == "exposure":
            assert t.median().tolist() == [48,75,48]
            assert ((t.nine < t.two) == ~missing).all() and missing.sum() == 4
            assert t.loc[~missing].median().tolist() == [48,75,48]
            assert (t.two == t.nine).sum() == 4
            assert (t.peaks < t.two).sum() == 77 and (t.peaks > t.two).sum() == 6
        else:
            assert not missing.any() and t.median().tolist() == [111,36,90]
            assert (t.two < t.nine).all() and (t.two < t.peaks).all()
            # S4.14 compares loss dates within each population. Peak counts
            # refer to the evolving population before its test copy is prepared.
            lag = t.peaks - t.nine
            order = (int((lag > 0).sum()), int((lag == 0).sum()), int((lag < 0).sum()))
            print("  Peak merger after, at or before loss at nine updates", order)
            assert order == (81, 1, 1)
            for seed, loss in t.iterrows():
                # The nine-update test still passes when the faster response is lost.
                assert 2*x.E9.at[seed, loss.two] <= x.E0.at[seed, loss.two]
                if lag.at[seed] > 0:
                    assert x.split.at[seed, loss.nine] == 1
        t["failed_preparation"] = missing.astype(int)
        histories.append(t.add_prefix(stage + "_"))
    results = pd.concat(histories,axis=1)
    assert len(results) == 83 and results.notna().all().all()
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with verification enabled (without -O).")
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    table = compare(args.data)
    file = args.data / "deadline_dates.csv"
    output = table.to_csv(index_label="seed", lineterminator="\n")
    if args.write:
        file.write_text(output)
    else:
        assert file.read_text() == output
