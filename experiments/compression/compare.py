"""Reproduce the temperature coding comparisons in WP0288 Sections 3.1 and S5.7."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src/daisyworld"))
WIDTHS = (0.5, 1.0, 2.0, 5.0)  # kelvins
COUNTS = {"sine": 100, "fresh": 100, "gradual": 83, "late": 25}


def companion(repo):
    """Read the same simulation rules and bitstream codec as the original paper."""
    from integrity import check_model
    check_model(repo)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / "experiments/controls"))
    import replay
    from coding import BitReader, BitWriter, exact_lz78_bits

    assert replay.LAST == 540 and replay.sw.PERIOD == 30
    return replay, BitReader, BitWriter, exact_lz78_bits


def fixed_length(bins, alphabet, reader, writer):
    """Send the extrema once and use a common number of bits for each offset."""
    lo, hi = min(bins), max(bins)
    header_width = (alphabet - 1).bit_length()
    width = (hi - lo).bit_length()
    stream = writer()
    stream.write(lo, header_width)
    stream.write(hi, header_width)
    for j in bins:
        stream.write(j - lo, width)
    # The bin width and the number of observations are known in both arms.
    read = reader(stream.bits)
    low = read.read(header_width)
    high = read.read(header_width)
    decoded = [low + read.read((high - low).bit_length()) for _ in bins]
    assert decoded == bins and read.i == len(stream) == 2 * header_width + len(bins) * width
    return width, len(stream)


def records(series, seed, arm, values, library):
    replay, reader, writer, lz78 = library
    assert len(values) == replay.LAST and np.isfinite(values).all()
    assert 0 <= min(values) <= max(values) < 512
    rms = np.sqrt(np.mean((values - replay.sw.TOPT) ** 2))
    for step in WIDTHS:
        bins = np.floor(values / step).astype(int).tolist()
        alphabet = math.ceil(512 / step)
        width, cost = fixed_length(bins, alphabet, reader, writer)
        bits, _ = lz78(bins, alphabet)  # verifies decoding of every symbol
        yield dict(series=series, seed=seed, arm=arm, bin_K=step, n=len(values),
                   rms_K=rms, first_bin=min(bins), last_bin=max(bins),
                   span_bins=max(bins) - min(bins) + 1, fixed_bits_per_reading=width,
                   fixed_record_bits=cost, lz78_record_bits=bits, lz78_bpr=bits / len(values))


def gray(sw, levels):
    return (sw.S * levels * (1 - sw.OPT) / sw.SIG) ** 0.25


def matched(repo, library):
    """Repeat the two 29% schedules, preserving the original random draws."""
    replay = library[0]
    sw = replay.sw
    data = pd.read_csv(repo / "experiments/temperature/data/histories.csv", float_precision="round_trip")
    runs = data[data.series.isin(["sine", "fresh"]) & data.signal.eq("closed")]
    seeds = set(range(12001, 12101))
    assert len(runs) == 200 and runs.amplitude.eq(0.36).all()
    for series in ("sine", "fresh"):
        assert set(runs[runs.series.eq(series)].seed) == seeds
    assert runs.groupby("seed").draws_sha256.nunique().eq(1).all()
    for n, run in enumerate(runs.itertuples(), 1):
        a, light, rng = replay.starting(run.seed, "gradual", amplitude=run.amplitude,
                                        noisy=run.series == "fresh")
        assert replay.digest(light) == run.light_sha256
        temperatures = []
        for level in light:
            t = sw.update(a, level, rng, True)
            assert t is not None, (run.series, run.seed, len(temperatures))
            temperatures.append(t)
        assert run.strict == 1 and run.missed == 0 and run.first_miss == len(light)
        assert replay.digest(a) == run.sha256
        assert replay.digest(rng.random(8)) == run.draws_sha256
        living = np.asarray(temperatures[-replay.LAST:])
        fixed = gray(sw, light[-replay.LAST:])
        if run.series == "sine":
            assert len(np.unique(np.floor(fixed).reshape(18, sw.PERIOD), axis=0)) == 1
        for arm, values, expected in (("closed", living, run.rms), ("fixed", fixed, run.fixed_rms)):
            for row in records(run.series, run.seed, arm, values, library):
                assert abs(row["rms_K"] - expected) < 1e-10
                yield row
        if n % 50 == 0:
            print(f"Verified {n} of 200 histories at 29% amplitude.", flush=True)


def original(repo, library):
    """Read the 50% runs and compare both surfaces with the archived code lengths."""
    base = repo / "src/daisyworld"
    info = pd.read_csv(base / "results/gray/information.csv")
    grids = [f"{step:g}K" for step in WIDTHS]
    season = info[info.episode.eq("seasonal") & info.grid.isin(grids)]
    index = season.set_index(["history", "seed", "grid"])
    assert index.index.is_unique
    with np.load(base / "data/gray/trajectories.npz") as trajectories:
        for series, seed in sorted(set(zip(season.history, season.seed))):
            key = f"{series}_{seed}_"
            fixed = gray(library[0].sw, trajectories[key + "L"])
            for arm, values in (("closed", trajectories[key + "T"]), ("fixed", fixed)):
                prefix = "living" if arm == "closed" else "fixed"
                for row in records(series, seed, arm, values, library):
                    ref = index.loc[(series, seed, f"{row['bin_K']:g}K")]
                    assert row["lz78_record_bits"] == ref[prefix + "_bits"]
                    assert abs(row["rms_K"] - ref[prefix + "_rms"]) < 1e-10
                    yield row


def summarize(data):
    assert not data.duplicated(["series", "seed", "arm", "bin_K"]).any()
    assert len(data) == 2 * len(WIDTHS) * sum(COUNTS.values())
    for (series, step), sample in data.groupby(["series", "bin_K"]):
        fixed = sample[sample.arm.eq("fixed")].set_index("seed").sort_index()
        living = sample[sample.arm.eq("closed")].set_index("seed").sort_index()
        assert fixed.index.equals(living.index) and len(fixed) == COUNTS[series]
        delta = fixed.lz78_bpr - living.lz78_bpr
        assert living.rms_K.lt(fixed.rms_K).all() and living.span_bins.lt(fixed.span_bins).all()
        if series == "sine":
            assert delta.lt(0).all()
        else:
            assert delta.gt(0).all()
        if series == "gradual" and step == 1:
            assert fixed.fixed_bits_per_reading.eq(7).all()
            assert living.fixed_bits_per_reading.eq(6).all()
            assert (fixed.fixed_record_bits - living.fixed_record_bits).eq(540).all()
            assert (fixed.span_bins.min(), fixed.span_bins.max()) == (84, 92)
            assert (living.span_bins.min(), living.span_bins.max()) == (45, 51)
        yield dict(series=series, bin_K=step, comparator="fixed", pairs=len(living),
                   reference_mean_rms_K=fixed.rms_K.mean(), living_mean_rms_K=living.rms_K.mean(),
                   reference_mean_span=fixed.span_bins.mean(), living_mean_span=living.span_bins.mean(),
                   reference_mean_bpr=fixed.lz78_bpr.mean(), living_mean_bpr=living.lz78_bpr.mean(),
                   mean_saving_bpr=delta.mean(), shorter_living_records=int((delta > 0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True, help="A new output directory")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so that all replay checks are enabled.")
    if args.out.exists():
        raise FileExistsError(args.out)
    repo = args.repo.resolve()
    library = companion(repo)
    rows = list(matched(repo, library))
    rows.extend(original(repo, library))
    data = pd.DataFrame(rows).sort_values(["series", "seed", "arm", "bin_K"])
    report = pd.DataFrame(summarize(data))
    args.out.mkdir(parents=True)
    for name, table in (("records", data), ("summary", report)):
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n")
    print(report[report.bin_K.eq(1)].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
