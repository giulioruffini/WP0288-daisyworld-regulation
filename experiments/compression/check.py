"""Recompute the reported coding and phase comparisons from the saved trials."""
from pathlib import Path

import numpy as np
import pandas as pd

import after
import compare
import interactions

DATA = Path(__file__).resolve().parent / "data"


def summary(name, rows):
    """Allow for rounding the archived real-valued means to 12 significant digits."""
    result = pd.DataFrame(rows)
    expected = pd.read_csv(DATA / name)
    assert result.columns.equals(expected.columns) and result.shape == expected.shape
    for field in expected:
        a, b = result[field], expected[field]
        if b.dtype.kind == "f":
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-9, err_msg=field)
        else:
            assert a.tolist() == b.tolist(), (name, field)
    return result


def code_lengths(audit):
    original = pd.read_csv(DATA / "records.csv")
    extra = pd.read_csv(DATA / "interactions.csv")
    records = pd.concat([original, extra], ignore_index=True)
    assert len(records) == 3796 and records.n.eq(540).all()
    assert (records.last_bin - records.first_bin + 1).equals(records.span_bins)
    widths = (records.span_bins - 1).map(lambda span: int(span).bit_length())
    assert widths.equals(records.fixed_bits_per_reading)
    headers = 2 * records.bin_K.map(lambda step: (int(np.ceil(512 / step)) - 1).bit_length())
    assert (widths * 540 + headers).equals(records.fixed_record_bits)
    np.testing.assert_allclose(records.lz78_record_bits / 540, records.lz78_bpr, rtol=1e-10)
    assert records.groupby(["series", "seed", "arm"]).bin_K.nunique().eq(4).all()
    assert set(records.bin_K) == set(compare.WIDTHS)
    for series in ("fresh", "sine"):
        complete = audit.query("series == @series and isolated_complete == 1")
        assert set(extra.query("series == @series and arm == 'separate'").seed) == set(complete.seed)
    base = summary("summary.csv", compare.summarize(original))
    top = base.query("series == 'gradual' and bin_K == 1").iloc[0]
    assert (top.pairs, top.shorter_living_records) == (83, 83)
    assert (round(top.reference_mean_bpr, 2), round(top.living_mean_bpr, 2)) == (8.88, 7.76)
    assert round(top.mean_saving_bpr * 540) == 603
    pairs = summary("paired.csv", interactions.summary(records[records.series.isin(["fresh","sine"])]))
    fields = ["pairs", "reference_rms_K", "intact_rms_K", "reference_bpr", "intact_bpr", "difference_bpr"]
    expected = {
        ("fresh", "fixed"):     (100, 15.3, 11.5, 7.99, 7.35,  0.64),
        ("fresh", "inherited"): (100, 15.3, 11.5, 7.99, 7.35,  0.64),
        ("fresh", "separate"):  (33,  31.3, 11.5, 9.58, 7.35,  2.23),
        ("sine",  "fixed"):     (100, 15.2, 11.6, 4.38, 6.37, -1.99),
        ("sine",  "inherited"): (100, 15.2, 11.6, 4.54, 6.37, -1.84),
        ("sine",  "separate"):  (100, 28.5, 11.6, 9.10, 6.37,  2.73),
    }
    one = pairs.query("bin_K == 1").set_index(["series", "reference"])
    for key, values in expected.items():
        saved = one.loc[key, fields].tolist()
        assert tuple(round(x, n) for x, n in zip(saved, (0,1,1,2,2,2))) == values, key
    assert (pairs.lower_rms == pairs.pairs).all()
    noisy = pairs.query("series == 'fresh'")
    assert (noisy.shorter == noisy.pairs).all()
    print("Verified 3,796 coded records, four resolutions and all six comparisons at 1 K.")


def phase_trials(audit):
    trials = pd.read_csv(DATA / "after.csv.gz")
    assert len(trials) == 25980
    assert not trials.duplicated(["series", "seed", "evolution", "test", "phase"]).any()
    assert trials.groupby(["series", "seed", "phase"]).light_sha256.nunique().eq(1).all()
    assert trials.phase.between(1, 30).all()
    assert trials.completed_updates.between(0, 30).all()
    assert trials.success.eq(trials.completed_updates.eq(30) & trials.rms_K.lt(trials.gray_rms_K)).all()
    after.check_smooth(trials, DATA.parents[1] / "regulation/data/feedback_cycles.csv.gz")
    summary("after_summary.csv", after.summarize(trials))
    live = trials.query("series == 'fresh' and test == 'closed'")
    intact = live.query("evolution == 'closed'").set_index(["seed", "phase"])
    restored = live.query("evolution == 'separate'").set_index(["seed", "phase"])
    sites = live.query("evolution == 'inherited'")
    assert len(intact) == intact.success.sum() == 3000
    assert len(sites) == 3000 and sites.success.sum() == 2897
    assert sites.completed_updates.eq(0).sum() == 103
    complete = audit.query("series == 'fresh' and isolated_complete == 1")
    assert set(restored.index.get_level_values("seed")) == set(complete.seed)
    assert len(restored) == 990 and restored.completed_updates.eq(0).sum() == 489
    paired = restored.join(intact.rms_K.rename("intact_K"), validate="1:1").dropna(subset=["rms_K"])
    assert len(paired) == restored.success.sum() == 501
    assert paired.rms_K.lt(paired.intact_K).sum() == 495
    print("Verified 25,980 phase trials. In noisy light, 33 of 100 histories reached restoration.")
    print("Of their 990 starts, 489 failed at onset. Error was lower in 495 of 501 completed pairs.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    audit = pd.read_csv(DATA / "interruptions.csv")
    assert len(audit) == 200 and not audit.duplicated(["series", "seed"]).any()
    assert audit.groupby("series").isolated_complete.sum().to_dict() == {"fresh": 33, "sine": 100}
    assert audit.isolated_complete.eq(audit.isolated_completed_updates.eq(1380)).all()
    code_lengths(audit)
    phase_trials(audit)
