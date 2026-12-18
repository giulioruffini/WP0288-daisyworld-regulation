"""Plot measured response strength and errors. Run from this directory."""
import argparse
import csv
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"wp0288-mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, RUST, TEAL = "#275994", "#B24B21", "#05766F"
INK, GRID, GREY = "#172F42", "#DAE3E9", "#536F81"


def panels():
    records = {}
    with (HERE.parents[1]/"src/daisyworld/results/gray/response.csv").open() as f:
        for r in csv.DictReader(f):
            if r["stage"] not in ("assembled", "constant", "restore"):
                continue
            gain = float(r["derivative"])*295.5/(4*(1-float(r["mean"])))
            records.setdefault((r["history"], int(r["seed"])), {})[r["stage"]] = gain
    trajectory = np.array([[0, x["assembled"], x["constant"], x.get("restore", np.nan)]
                           for x in records.values()])
    assert trajectory.shape == (108, 4) and np.isnan(trajectory[:, -1]).sum() == 10
    paired = {}
    with (HERE/"data/seeds.csv").open() as f:
        for r in csv.DictReader(f):
            if r["matched"] != "1" or r["probe"] not in ("changed", "steady"):
                continue
            paired.setdefault(int(r["seed"]), {})[r["probe"]] = [float(r[h+"_rms"]) for h in ("gradual", "weather")]
    errors = np.array([[x["steady"], x["changed"]] for x in paired.values()])
    assert errors.shape == (83, 2, 2)
    assert np.all(errors[:, 0, 0] > errors[:, 0, 1]) and np.all(errors[:, 1, 0] < errors[:, 1, 1])
    return trajectory, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.set_defaults(check=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gain, err = panels()
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
        "axes.edgecolor": GREY, "axes.linewidth": .65, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 7,
        "pdf.fonttype": 42, "pdf.compression": 9, "figure.dpi": 130,
        "lines.solid_capstyle": "round"})
    f = plt.figure(figsize=(7, 2.8))
    a = f.add_axes([.065, .19, .40, .595])
    b = f.add_axes([.593, .19, .385, .595])
    for ax, x, name, subtitle in [(a, .005, "A   Strength of the response", "Correction per kelvin of warming (K/K)"),
                                  (b, .537, "B   Error at the tenth reading", "Root mean square deviation (K)")]:
        f.text(x, .985, name, size=10.6, weight="bold", va="top")
        f.text(x, .891, subtitle, size=8.9, color=GREY, va="top")
        ax.grid(axis="y", color=GRID, lw=.65)
    a.set(xlim=(-.28, 3.32), ylim=(-.015, .57), xticks=range(4),
          xticklabels=("Gray\nfounders", "Strong\nseasons", "Constant\nlight", "Seasons\nrestored"),
          yticks=(0, .1, .2, .3, .4, .5), yticklabels=("0", "0.1", "0.2", "0.3", "0.4", "0.5"))
    for i, column in enumerate(gain.T):
        vals = column[np.isfinite(column)]
        center = np.median(vals)
        x = i + .10*np.sin(np.arange(vals.size)*2.39996)
        a.scatter(x, vals, s=5, c=BLUE, alpha=.24, edgecolors="none", clip_on=False)
        text = ("0", "0.43", "0.013", "0.43")[i]
        assert abs(float(text)-center) < (.0005 if i==2 else .005)
        a.text(i, max(vals)+(.115 if i==2 else .032), text, ha="center", va="bottom", color=BLUE, weight="bold")
    a.plot(range(4), np.nanmedian(gain, axis=0), color=BLUE, lw=1.6, marker="o",
           ms=5, markeredgecolor="white", markeredgewidth=.8, clip_on=False)
    b.set(xlim=(-.32, 1.32), ylim=(-.15, 10.1), xticks=(0,1),
          xticklabels=("Steady light", "New changes\nin light"), yticks=(0,2,4,6,8,10))
    for j,(color,style,marker) in enumerate(((TEAL, "-", "o"), (RUST, "--", "s"))):
        values = err[:,:,j]
        center = np.median(values, axis=0)
        b.plot([0,1], center, color=color, ls=style, lw=1.6, marker=marker, ms=5,
               markeredgecolor="white", markeredgewidth=.7, zorder=4)
        for i,col in enumerate(values.T):
            b.scatter(i+.044*np.sin(2.39996*np.arange(len(col))), col, c=color, s=6,
                      alpha=.27, edgecolors="none", clip_on=False)
            dx, dy = { (0,0):(-.015,.82), (0,1):(.19,.035),
                       (1,0):(-.01,.85), (1,1):(0,1.3) }[i,j]
            b.text(i+dx, center[i]+dy, f"{center[i]:.2f}", color=color, weight="bold",
                   ha="left" if i==0 and j==1 else "center", va="bottom")
    for y, color, label, style, marker in ((9.06, RUST, "Weather only", "--", "s"),
                                          (7.02, TEAL, "Seasonal", "-", "o")):
        b.plot([-.265, -.10], [y,y], color=color, ls=style, lw=1.6)
        b.plot(-.1825, y, marker=marker, ms=5, color=color, markeredgecolor="white", markeredgewidth=.7)
        b.text(-.047, y, label, ha="left", va="center", color=color, weight="bold")
    f.savefig(args.out/"transfer.pdf", metadata={"CreationDate":None, "ModDate":None})
    plt.close(f)


if __name__ == "__main__":
    main()
