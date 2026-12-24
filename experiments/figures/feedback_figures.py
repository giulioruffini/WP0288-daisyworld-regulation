"""Draw Figures S3 and S16 with the same renderer as the complete supplement."""
from pathlib import Path
import sys

from supplement_figures import main


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--companion" in argv:
        index = argv.index("--companion")
        if Path(argv[index + 1]).resolve() != Path(__file__).resolve().parents[2]:
            raise SystemExit("Run the renderer in the requested companion checkout.")
        del argv[index:index + 2]
    main(["--only", "response", "communication", *argv])
