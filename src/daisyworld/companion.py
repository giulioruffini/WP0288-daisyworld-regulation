"""Build the Figure 4 companion from the archived histograms and survey counts."""
import argparse
import json
from pathlib import Path

from phase import HERE, SEEDS, load_map
from switch import N, D, L0

OUT = HERE.parents[1] / "figures"
STEM = "WP0288"


def render(stem=STEM):
    z = load_map()
    names = ("periods", "amps", "mut", "split", "failed", "slow", "fast",
             "observed", "scores", "pooled", "limits", "outside")
    data = {k: z[k].tolist() for k in names}
    data.update(n=SEEDS, mean=L0, lifetime=N/D, offsets=[round(k*60/8) for k in range(8)])
    template = (HERE / "irradiance.html.in").read_text()
    assert template.count("@@DATA@@") == 1
    return (template.replace("@@DATA@@", json.dumps(data, separators=(",", ":"), allow_nan=False))
            .replace("@@VERSION@@", stem.split("_")[-1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    stem = STEM
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / (stem + "_irradiance.html")
    path.write_text(render(stem))
    print(path)
