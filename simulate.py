"""Optional simulation batches for reproduce.py. Every batch writes to a new directory."""
import gzip
import filecmp

import numpy as np


def compare(original, fresh):
    if original.suffix == ".npz":
        with np.load(original, allow_pickle=False) as a, np.load(fresh, allow_pickle=False) as b:
            assert set(a.files) == set(b.files), original.name
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key], strict=True, err_msg=key)
    elif original.suffix == ".gz":
        with gzip.open(original) as a, gzip.open(fresh) as b:
            assert a.read() == b.read(), original.name
    elif original.suffix == ".csv":
        assert original.read_text() == fresh.read_text(), original.name
    else:
        assert filecmp.cmp(original, fresh, shallow=False), original.name
    print("Matched", original.name, flush=True)


def check_folder(original, fresh, patterns=("*.csv", "*.gz", "*.npz")):
    files = [p for pat in patterns for p in sorted(original.glob(pat))]
    if not files:
        raise ValueError(f"No records selected in {original.name}")
    for p in files:
        compare(p, fresh / p.name)


def additional(run, exp, folder, n, requested):
    workers = ["--workers", n]
    selected = set(requested)
    if "all" in selected:
        selected = {"modifiers", "learning", "extensions", "feedback", "levels", "controls", "training", "tasks", "competition", "plateaus", "disconnection"}

    if "disconnection" in selected:
        study = exp / "disconnection"
        target = folder / "disconnection"
        run(study, "extend.py", target / "paths", *workers)
        run(study, "measure.py", target / "paths", target / "data")
        run(study, "timing.py", target / "paths", "--save", target / "data/timing.csv")
        run(study, "response_cycle.py", "--paths", target / "paths", "--data", target / "data")
        check_folder(study / "data", target / "data")

    if "plateaus" in selected:
        study = exp / "plateaus"
        target = folder / "plateaus"
        run(study, "replay.py", target, *workers)
        check_folder(study / "data", target / "data")

    if "competition" in selected:
        study = exp / "competition"
        target = folder / "competition"
        run(study, "exposure.py", target, *workers)
        run(study, "counts.py", target / "counts.csv", *workers)
        run(study, "separation.py", "--output", target / "regions.csv", *workers)
        run(study, "endpoints.py", "--out", target / "binary", *workers)
        run(study, "slow.py", target / "slow", *workers)
        run(study, "rates.py", target / "rates.csv", *workers)
        run(study, "cooperation.py", target / "trials.csv", *workers)
        run(study, "western_replay.py", target / "trials.csv", target / "magnitudes.csv", n)
        run(study, "western_check.py", target / "trials.csv", target / "summary.csv")
        run(study, "sensitivity.py", target / "trials.csv", target / "slopes.csv", n)
        with gzip.open(study / "data" / "trials.csv.gz") as stream:
            assert stream.read() == (target / "trials.csv").read_bytes()
        for filename in ("regions.csv", "rates.csv", "exposure.csv", "traces.npz", "counts.csv",
                         "magnitudes.csv", "summary.csv", "slopes.csv"):
            compare(study / "data" / filename, target / filename)
        for sub, filenames in [("binary", ("endpoints.npz", "probes.csv")),
                               ("slow", ("slow.csv", "slow.npz"))]:
            for filename in filenames:
                compare(study / "data" / filename, target / sub / filename)

    if "training" in selected:
        study = exp / "training"
        target = folder / "training"
        run(study, "pilot.py", "--replay", folder / "training-pilot.csv", *workers)
        run(study, "simulate.py", target, *workers)
        run(study, "analysis.py", "--data", target, "--out", target / "summary.csv")
        run(study, "sources.py", target / "sources.csv", *workers)
        run(study, "entropies.py", "--data", target, "--out", target / "entropies.csv")
        run(study, "continuity.py", "--out", target / "continuity.csv", *workers)
        check_folder(study / "data", target,
                     ("*.npz", "summary.csv", "sources.csv", "entropies.csv", "continuity.csv"))

    if "tasks" in selected:
        study = exp / "training"
        target = folder / "tasks"
        original = folder / "training" if "training" in selected else study / "data"
        run(study, "tasks.py", target / "tasks.csv", "--data", original, *workers)
        run(study, "confirm_tasks.py", target / "confirmation.csv", *workers)
        run(study, "within_hold.py", target / "within_hold.csv", "--data", original,
            "--scores", target / "tasks.csv", *workers)
        check_folder(study / "data", target, ("tasks.csv", "confirmation.csv", "within_hold.csv"))

    if selected & {"profiles", "modifiers"}:
        target = folder / "modifiers"
        target.mkdir()
        study = exp / "modifier"
        run(study, "split_course.py", "--replay", target / "split_course.npz")
        run(study, "confirm_hybrid.py", target / "confirm_hybrid.csv", "--run",
            "--profiles", target / "final_profiles.npz", *workers)
        for f in ("split_course.npz", "confirm_hybrid.csv", "final_profiles.npz"):
            compare(study / f, target / f)

    if "modifiers" in selected:
        scan = exp / "studies" / "mutator"
        for name in ("across", "four_detail"):
            f = name + ".csv"
            run(scan, name + ".py", target / f)
            compare(scan / f, target / f)
        compare(scan / "four_detail.npz", target / "four_detail.npz")
        for name in ("hybrid", "readout"):
            f = name + ".csv"
            run(study, name + ".py", target / f, "--run", *workers)
            compare(study / f, target / f)
        run(study, "summary.py", "--data", target, "--scans", target)

    if "learning" in selected:
        target = folder / "learning"
        target.mkdir()
        run(exp / "paired", "transfer.py", target / "paired", *workers)
        check_folder(exp / "paired" / "data", target / "paired")
        study = exp / "studies" / "more_starts"
        run(study, "survival.py", target / "survival.csv")
        run(study, "pairs.py", target / "survival.csv", target / "pairs.csv")
        check_folder(study, target, ("*.csv",))
        study = exp / "studies" / "learning_curve"
        run(study, "curve.py", "run", target / "curve.csv")
        compare(study / "curve.csv", target / "curve.csv")
        study = exp / "learning"
        for name in ("course", "matched"):
            run(study, "readings.py", name, target / (name + ".csv.gz"), *workers)
        run(study, "relearning.py", target / "relearning.csv", *workers)
        run(study, "check.py", "--data", target)
        check_folder(study / "data", target)

    if "extensions" in selected:
        target = folder / "extensions"
        target.mkdir()
        study = exp / "extensions"
        run(study, "replay_pilot.py", target / "checks.csv", *workers)
        run(study, "matched.py", target / "matched.csv", *workers)
        run(study, "check.py", "--data", target)
        check_folder(study / "data", target)

    if "feedback" in selected:
        target = folder / "temperature"
        target.mkdir()
        study = exp / "temperature"
        run(study, "compare.py", target / "histories.csv", *workers)
        run(study, "independent.py", target / "histories.csv", "--out", target / "phase.csv",
            "--sensitivity", target / "sensitivity.csv")
        check_folder(study / "data", target)
        run(study, "optimum.py")
        target = folder / "recovery"
        target.mkdir()
        study = exp / "recovery"
        for name in ("returns", "equal", "history", "course"):
            run(study, name + ".py", target / (name + ".csv"), *workers)
        run(study, "check.py", "--data", target)
        check_folder(study / "data", target)
        study = exp / "regions"
        run(study, "implicit.py", "--regenerate", target / "implicit.csv", *workers)
        compare(study / "implicit.csv", target / "implicit.csv")

    if "levels" in selected:
        target = folder / "levels"
        target.mkdir()
        study = exp / "levels"
        for name in ("screen", "refine", "confirm", "spacing", "more", "beyond"):
            extra = ["--selection-dir", target] if name in ("confirm", "beyond") else []
            run(study, "excursions.py", name, target / ("grid" if name == "screen" else name),
                *extra, *workers)
        run(study, "parents.py", target / "parents.csv.gz", *workers)
        run(study, "durations.py", target / "durations.csv", *workers)
        run(study, "check.py", "--data", target, "--save")
        check_folder(study / "data", target, ("*.npz", "*.gz", "*.sha256"))

    if "controls" in selected:
        target = folder / "controls"
        target.mkdir()
        study = exp / "controls"
        for script, names in [("replay", ("histories", "fast", "switches")),
                              ("scale", ("size", "long")),
                              ("contexts", ("budget", "ground", "telegraph"))]:
            for name in names:
                run(study, script + ".py", name, target / (name + ".csv"), *workers)
        for name in ("asymmetric", "bounds", "challenge", "confirm", "consequence",
                     "coupled", "disconnect", "distribution", "drivers", "duration",
                     "entry", "reexposure", "sampling", "sequence"):
            run(study, name + ".py", target / (name + ".csv"), *workers)
        for script, flag, name in (("coupled", "--shared-only", "shared_only"),
                                   ("bounds", "--moderate", "moderate"),
                                   ("duration", "--phase", "offsets")):
            run(study, script + ".py", flag, target / (name + ".csv"), *workers)
        run(study, "phase_noise.py", target / "noise.csv", *workers)
        run(study, "profiles.py", "images", target / "profiles.npz", *workers)
        run(study, "profiles.py", "recovery", target / "recovery.csv", *workers)
        run(study, "groups.py", target, *workers)
        run(study, "fitness.py", "--source", target / "removal.csv", target / "fitness.csv", *workers)
        run(study, "verification.py", "--data", target)
        check_folder(study / "data", target)
