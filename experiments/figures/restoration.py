"""Regenerate Figure 4 with the shared article renderer."""
from argparse import ArgumentParser
from pathlib import Path

from article_figures import FIG, SURVEY, main as render, restoration as draw


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SURVEY)
    parser.add_argument("--out", type=Path, default=FIG)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--check", type=Path, help="Directory containing figcheck's overlap.py")
    args = parser.parse_args()
    command = ["--only", "restoration", "--out", str(args.out), "--data", str(args.data)]
    if args.preview:
        command.extend(["--preview", str(args.out)])
    if args.check:
        command.extend(["--check", str(args.check)])
    render(command)


if __name__ == "__main__":
    main()
