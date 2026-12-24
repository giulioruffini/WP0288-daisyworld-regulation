"""Draw Figures S1–S20 and the panels of Table S20 from the archived observations."""
import argparse
from pathlib import Path
import sys

from article_figures import FIG, plt
from supplement_early import FIGURES as EARLY
from supplement_late import FIGURES as LATE

FIGURES = {**EARLY, **LATE}


def main(argv=None):
    if not __debug__:
        raise RuntimeError("Run without -O so that verification remains enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FIG)
    parser.add_argument("--only", choices=FIGURES, nargs="+")
    parser.add_argument("--preview", type=Path, help="Directory for PNG previews")
    parser.add_argument("--check", type=Path, help="Optional directory containing figcheck's overlap.py")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    if args.check:
        sys.path.insert(0, str(args.check))
        import overlap

    for name in args.only or FIGURES:
        draw, width, max_height = FIGURES[name]
        print(name, flush=True)
        fig = draw()
        w, h = fig.get_size_inches()
        if abs(w - width) > 1e-9 or h > max_height:
            raise ValueError(f"{name} exceeds the reserved print area")
        if args.check:
            issues = overlap.check(fig, name=name, textwidth_in=fig.get_tightbbox().width,
                                   min_pt=6.5, tol=.05, check_clipping=True)
            if issues:
                raise SystemExit(f"Review {name} before saving: {issues}")
        fig.savefig(args.out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        if args.preview:
            fig.savefig(args.preview / f"{name}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
