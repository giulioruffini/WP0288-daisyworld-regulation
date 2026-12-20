"""Verify WP0288 against the supplied observations and redraw the figures."""
import argparse
from hashlib import file_digest
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CORE = ROOT / "src" / "daisyworld"
EXP = ROOT / "experiments"
PYTHON = sys.executable
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate_inputs():
    manifest = ROOT / "results" / "SHA256SUMS"
    files = 0
    for row in manifest.read_text().splitlines():
        expected, name = row.split("  ", 1)
        if checksum(ROOT / name) != expected:
            raise ValueError(f"Changed reference file: {name}")
        files += 1
    print(f"Verified the SHA-256 digests of {files} reference files.", flush=True)


def run(directory, *args):
    print("\n+", directory.relative_to(ROOT), *args, flush=True)
    subprocess.run([PYTHON, "-B", *map(str, args)], check=True, cwd=directory, env=ENV)


def table_checks(folder):
    run(ROOT, "results/summarize.py")
    run(CORE, "-m", "unittest", "-v", "test_core")
    for study, names in [
        ("controls", ["verification"]),
        ("training", ["check_tasks"]),
        ("competition", ["check", "western_check", "separation", "endpoints"]),
        ("plateaus", ["check"]),
        ("levels", ["check"]),
        ("regions", ["implicit"]),
        ("extensions", ["check"]),
        ("fast_cycles", ["verify", "check_clocks", "check_thermal"]),
        ("dynamics", ["check_dynamics"]),
        ("modifier", ["test_study", "test_hybrid", "summary"]),
    ]:
        for name in names:
            run(EXP / study, name + ".py")
    for name in ["study", "competition", "followup", "hybrid", "confirm_hybrid", "readout"]:
        src = {"study": "check.csv", "followup": "."}.get(name, name + ".csv")
        run(EXP / "modifier", name + ".py", src)
    run(EXP / "local_cooling", "pairing.py", folder / "pairing")
    for filename in ["steps.csv", "sites.csv"]:
        expected = EXP / "local_cooling" / "data" / filename
        if checksum(folder / "pairing" / filename) != checksum(expected):
            raise ValueError(f"Different table in {filename}")
    run(EXP / "alignment", "alignment.py", folder / "alignment.csv")
    run(EXP / "alignment", "check.py", folder / "alignment.csv")
    if checksum(EXP / "alignment" / "data" / "alignment.csv") != checksum(folder / "alignment.csv"):
        raise ValueError("Different one-vacancy comparisons")


def independent(n):
    run(EXP / "timing", "verify_history.py")
    run(EXP / "timing", "verify_periods.py")
    run(EXP / "timing" / "exposure", "verify.py", "data", "--workers", n)
    run(EXP / "intervals", "check_readings.py")
    run(EXP / "levels", "screens.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for replays and figures. The default is temporary.")
    parser.add_argument("--workers", type=int, default=4, help="Workers for simulations with a configurable pool.")
    parser.add_argument("--full", action="store_true", help="Repeat the main histories, both founder treatments and the regional experiment from seed.")
    parser.add_argument("--independent", action="store_true", help="Run the independent implementations of the timing and level tests.")
    parser.add_argument("--map", choices=["sample", "all"], help="Replay six or all 990 settings in the period survey.")
    parser.add_argument("--redraw-artwork", action="store_true", help="Rebuild the two diagrams with the TeX fonts and librsvg.")
    parser.add_argument("--simulate", nargs="+", choices=["profiles", "modifiers", "learning", "extensions", "feedback", "levels", "controls", "training", "tasks", "competition", "plateaus", "disconnection", "all"], help="Repeat additional simulations. See EXPERIMENTS.md for run times and scope.")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Enable Python assertions by unsetting PYTHONOPTIMIZE and running without -O.")
    if args.workers < 1:
        parser.error("--workers must be positive")
    validate_inputs()
    with tempfile.TemporaryDirectory(prefix="daisyworld-") as tmp:
        folder = Path(tmp)
        if args.out:
            folder = args.out.resolve()
            folder.mkdir(parents=True, exist_ok=False)
        table_checks(folder)
        options = ["--workers", args.workers]
        if not args.full:
            options.append("--analysis-only")
        if args.redraw_artwork:
            options.append("--redraw-artwork")
        run(CORE, "reproduce.py", folder / "replay", *options)
        figures = folder / "replay" / "figures"
        run(CORE, "companion.py", "--out", figures)
        page = "WP0288_irradiance.html"
        if checksum(figures / page) != checksum(ROOT / "figures" / page):
            raise ValueError("The offline irradiance explorer differs from its reference copy.")
        originals = sorted((ROOT / "figures").glob("*.pdf"))
        if len(originals) != 27:
            raise ValueError("Expected 27 figure and table graphics.")
        different = []
        import pymupdf
        for p in originals:
            copy = figures / p.name
            if checksum(p) != checksum(copy):
                different.append(p.name)
                with pymupdf.open(copy) as a, pymupdf.open(p) as b:
                    if len(a) != 1 or a[0].rect != b[0].rect:
                        raise ValueError(f"Different page dimensions in {p.name}")
        if different:
            print("PDF encoding or rendering differs. Inspect the following figures:", different)
        else:
            print(f"All {len(originals)} figure PDFs matched byte for byte.")
        if args.independent or args.full:
            independent(args.workers)
        if args.map:
            run(CORE, "phase.py", "--workers", args.workers, *(["--full"] if args.map == "all" else []))
        if args.simulate:
            from simulate import additional
            additional(run, EXP, folder, args.workers, args.simulate)
        print("Numerical checks passed.", flush=True)
        if args.out:
            print("Output:", folder)


if __name__ == "__main__":
    main()
