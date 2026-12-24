"""Verification and replays for the evolution and restoration experiments."""
from pathlib import Path

import tables

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
REG = EXP / "regulation"
CODE = EXP / "compression"
ART = EXP / "figures"
PERSISTENCE = EXP / "persistence"


def check_observations(run, out):
    """Check all starting populations, matched trials, time points and coding comparisons."""
    for script in ("cohorts", "check_scores", "deadlines", "check_optical"):
        run(REG, script + ".py")
    run(CODE, "check.py")
    run(REG, "eligibility_report.py", "--out", out / "reproduction.html")


def replay(run, out, n):
    """Reconstruct individual histories before comparing any errors or code lengths."""
    workers = ["--workers", n]
    run(ROOT / "src/daisyworld", "exposure_inputs.py", *workers)
    run(ART, "polarization.py", "--out", out / "polarization", *workers)
    for name in ("turnover", "replay_evidence", "feedback_history", "check_feedback_history",
                 "factorial", "shade_cycles", "eligibility", "check_factorial",
                 "long_starts", "cover_test", "surface_area"):
        run(REG, name + ".py", *workers)

    for amplitude in ("0.36", "0.63"):
        run(PERSISTENCE, "failure_modes.py", amplitude, n, 100, "--out", out / "persistence")
        file = f"failure_{amplitude}.csv.gz"
        tables.check(PERSISTENCE / "data" / file, out / "persistence" / file)
    run(PERSISTENCE, "evolution_gaps.py", *workers)

    def verify(output, *names):
        for name in names:
            tables.check(CODE / "data" / name, output / name)

    records = out / "coding"
    runs = out / "interactions"
    phases = out / "after"
    run(CODE, "compare.py", "--out", records)
    verify(records, "records.csv", "summary.csv")
    run(CODE, "interactions.py", "--records", records / "records.csv", "--out", runs, *workers)
    verify(runs, "interruptions.csv", "interactions.csv", "paired.csv")
    run(CODE, "after.py", "--audit", runs / "interruptions.csv", "--out", phases, *workers)
    verify(phases, "after.csv.gz", "after_summary.csv")
    run(CODE, "check_after.py", "--data", CODE / "data", *workers)


def check_graphics(originals, rendered, count, label):
    """Check page geometry and content. Fonts and PDF compression can vary by platform."""
    import pymupdf

    files = sorted(originals.glob("*.pdf"))
    if len(files) != count or {p.name for p in files} != {p.name for p in rendered.glob("*.pdf")}:
        raise ValueError(f"Expected {count} {label} PDFs in both {originals} and {rendered}")
    changed = []
    for p in files:
        copy = rendered / p.name
        if p.read_bytes() == copy.read_bytes():
            continue
        changed.append(p.name)
        with pymupdf.open(copy) as a, pymupdf.open(p) as b:
            if len(a) != 1 or len(b) != 1 or a[0].rect != b[0].rect:
                raise ValueError(f"Different page dimensions in {p.name}")
            if a[0].get_pixmap(colorspace=pymupdf.csGRAY).is_unicolor:
                raise ValueError(f"Blank page in {p.name}")
    print(f"Checked {count} {label} PDFs. {count-len(changed)} byte identical.")
    if changed:
        print("PDF encoding or rendering differs. Inspect:", ", ".join(changed))


def redraw(run, base):
    figures = base / "figures"
    for script in ("article_figures.py", "supplement_figures.py"):
        run(ART, script, "--out", figures)
    run(EXP / "healthy_life", "figures.py", "--out", figures)
    check_graphics(ROOT / "figures", figures, 29, "article and supplement")
    check_graphics(ART / "diagnostics", base / "diagnostics", 8, "diagnostic")
