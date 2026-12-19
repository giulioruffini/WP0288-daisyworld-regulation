"""Assemble the follow-up tables and reconcile the earlier observation windows."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from step import ARMS, END, LIGHT, SEEDS, SLOW, UPDATES, s
from measure import WINDOWS, discrepancy, distributions, w1, window
from cycles import BLOCK, EXTRA, NBLOCK, RAMP

HERE = Path(__file__).resolve().parent
CODE = Path(s.__file__).resolve().parent
BASE = SLOW / "data"


def trained(inputs, out, original):
    z = [np.load(inputs / f"after_cycles_{i:02}.npz") for i in range(SEEDS)]
    numbers = np.array([int(f["seed"]) for f in z])
    store = dict(seed=numbers, scale=np.array([float(f["scale"]) for f in z]))
    rows = []
    with np.load(original / "densities.npz") as hist:
        for sign in LIGHT:
            traces, early, fast, bins = [
                np.stack([f[f"{sign}_{field}"] for f in z])
                for field in ("trace", "early", "fast", "counts")
            ]
            assert all(int(f[sign + "_updates"]) == UPDATES * END for f in z)
            assert np.allclose(traces[:, 0, 0], s.OPT, rtol=0.0, atol=1.0e-12)
            store[sign + "_trace"], store[sign + "_early"], store[sign + "_fast"] = (
                traces,
                early,
                fast,
            )
            store[sign] = bins.sum(axis=0, dtype=np.int32)
            store[sign + "_integrated"] = np.stack(
                [bins[:, window(l, r)].sum(axis=1, dtype=np.int32) for l, r in WINDOWS], axis=1
            )
            p = distributions(store, sign)
            for start in ("direct", "grown"):
                base = distributions(hist, "coupled_" + start + "_" + sign)
                print(
                    sign,
                    start,
                    "late distance from past cycles",
                    discrepancy(p[:, -1], base[:, -1]),
                )
            print(sign, "late windows after cycles", discrepancy(p[:, -1], p[:, -2]))
            for i, seed in enumerate(numbers):
                f = fast[i]
                crossed = np.flatnonzero(abs(f) <= 0.5 * abs(f[0]))
                a = traces[i, window(3000, 4000)]
                rows.append(
                    dict(
                        sign=sign,
                        seed=seed,
                        first_half=crossed[0] if len(crossed) else np.nan,
                        initial=f[0],
                        e1=f[1],
                        e2=f[2],
                        e10=f[10],
                        sd0=traces[i, 0, 1],
                        sd400=traces[i, 80, 1],
                        mean=a[:, 0].mean(),
                        sd=a[:, 1].mean(),
                        rms=np.mean(a[:, 2] ** 2) ** 0.5,
                        split=a[:, 5].mean(),
                    )
                )
    for f in z:
        f.close()
    tab = pd.DataFrame(rows)
    print(tab.groupby("sign").median().round(5).to_string())
    print("first halves (updates)", tab.groupby(["sign", "first_half"]).size())
    tab.to_csv(out / "trained.csv", index=False)
    np.savez_compressed(out / "trained.npz", **store)


def main_histories(inputs, out):
    old = pd.read_csv(CODE / "data" / "gray" / "outcomes.csv")
    old = old[old.arm == "seasonal"]
    assert len(old) == 108 and old.complete.sum() == 98
    rows, detail = [], {}
    for rec in old.itertuples(index=False):
        name = f"main_{rec.history}_{rec.seed:03}"
        with np.load(inputs / (name + ".npz")) as z:
            assert min(z["continued_updates"], s.LENGTH) == rec.steps
            if rec.complete:
                np.testing.assert_allclose(
                    z["continued_at120"], [rec.mean, rec.sd, rec.score], rtol=0, atol=5.0e-15
                )
            for arm in ("continued", "clean"):
                array = z[arm]
                count = int(z[arm + "_updates"])
                assert len(array) == count // s.PERIOD
                detail[name + "_" + arm] = array
                # A cycle ends after the 30th replacement at falling-to-rising mean light.
                rows.append(
                    dict(
                        history=rec.history,
                        seed=rec.seed,
                        arm=arm,
                        updates=count,
                        completed_cycles=len(array),
                        failed_light=z[arm + "_level"].item(),
                        final_sd=array[-1, 2] if len(array) else np.nan,
                        split_fraction=(array[:, 3] > 0.35).mean() if len(array) else np.nan,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "survival.csv", index=False)
    np.savez_compressed(out / "survival.npz", **detail)
    for k, g in df.groupby(["history", "arm"]):
        print(
            k,
            {
                cycle: int((g.completed_cycles >= cycle).sum())
                for cycle in (0, 120, 240, 480, 600, 900, 1200)
            },
        )
    for k, g in df.groupby("arm"):
        print(
            k,
            dict(
                complete=int((g.completed_cycles == EXTRA).sum()),
                median=g.completed_cycles.median(),
                min_split_fraction=g.split_fraction.min(),
            ),
        )


def periods(inputs, out, baseline=None):
    rows, arrays, stats = [], {}, []
    prev = pd.read_csv(BASE / "slow.csv")
    if baseline:
        strong = pd.read_csv(baseline)
    else:
        strong = pd.read_csv(BASE / "rates.csv")
    for amp, period in ((12, 1000), (50, 1000), (50, 40)):
        for arm in ARMS if amp == 12 else ARMS[:2]:
            group = f"smooth_{amp}_{period}_{arm}"
            entries = []
            for seed in range(SEEDS):
                name = group + f"_{seed:02}"
                with np.load(inputs / (name + ".npz")) as z:
                    assert int(z["steps"]) == RAMP + NBLOCK * BLOCK
                    scores, bins = z["blocks"], z["bins"]
                assert (bins.sum(axis=-1) == s.N * (BLOCK // period)).all()
                entries.append(bins)
                if amp == 12:
                    old = prev[(prev.arm == arm) & (prev.seed == seed)]
                    if "history" in old:
                        old = old[old.history == "weak"]
                    score = scores[1]
                else:
                    old = strong[
                        (strong.arm == arm) & (strong.seed == seed) & (strong.period == period)
                    ]
                    score = scores[0]
                assert len(old) == 1
                np.testing.assert_allclose(
                    score[:3], old[["rms", "end_A", "end_sd"]].values[0], rtol=0, atol=1.0e-12
                )
                for i, (rms, A, sd, depth) in enumerate(scores):
                    rows.append(
                        dict(
                            amp=amp,
                            period=period,
                            arm=arm,
                            seed=seed,
                            block=i + 1,
                            rms=rms,
                            end_A=A,
                            end_sd=sd,
                            depth=depth,
                        )
                    )
            counts = np.stack(entries)
            arrays[group] = counts
            p = counts / counts.sum(axis=-1, keepdims=True)
            mu = p.mean(axis=0)
            for b in range(NBLOCK):
                dist = w1(mu[b], mu[-1])
                split = w1(p[: SEEDS // 2, b].mean(axis=0), p[SEEDS // 2 :, b].mean(axis=0))
                stats.append(
                    dict(
                        amp=amp,
                        period=period,
                        arm=arm,
                        block=b + 1,
                        mean_distance=dist.mean(),
                        max_distance=dist.max(),
                        split_half=split.mean(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "periods.csv", index=False)
    pd.DataFrame(stats).to_csv(out / "phases.csv", index=False)
    np.savez_compressed(out / "phases.npz", **arrays)
    print(df.groupby(["amp", "period", "arm", "block"]).rms.median().unstack().round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("trained", "periods", "main"))
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.study == "trained":
        trained(args.inputs, args.out, args.out)
    elif args.study == "periods":
        periods(args.inputs, args.out, args.baseline)
    else:
        main_histories(args.inputs, args.out)


if __name__ == "__main__":
    main()
