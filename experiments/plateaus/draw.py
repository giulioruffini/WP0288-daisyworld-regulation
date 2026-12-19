"""Plot a permanent change in light and the distributions under the new light."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from step import LIGHT, s, temperature
from measure import distributions

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
NAVY, TEAL, RED, BLUE, GRAY = "#162F44", "#00766F", "#BA4B2D", "#3B60A0", "#647785"
SAND, SILVER = "#DFAB45", "#DCE4E9"
COLORS = dict(
    coupled=TEAL,
    isolated=RED,
    reference=BLUE,
    private="#944179",
    direct=BLUE,
    grown=TEAL,
    trained=RED,
)
LABELS = dict(
    coupled="Shared climate",
    isolated="Individual radiative equilibrium",
    reference="Gray in planetary term",
    private="Gray in both terms",
    direct="Identical founders",
    grown="After steady light",
    trained="After cycles",
)
STYLES = dict(
    coupled="-",
    isolated=(0, (4, 2)),
    reference="-",
    private=(0, (4, 2)),
    direct=(0, (2, 1.4)),
    grown="-",
    trained=(0, (4, 1.6)),
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.7,
        "ytick.labelsize": 8.7,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.66,
        "text.color": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "axes.labelcolor": NAVY,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.axisbelow": True,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "legend.fontsize": 9.2,
    }
)


def axes_style(ax):
    ax.tick_params(length=2.6, width=0.6, pad=3.0)
    ax.grid(axis="y", color=SILVER, linewidth=0.55)


def legend(fig, arms, y=0.998):
    handles = [
        Line2D([], [], lw=1.85, ls=STYLES[k], color=COLORS[k], label=LABELS[k]) for k in arms
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        borderaxespad=0.0,
        ncol=len(arms),
        frameon=False,
        handlelength=2.5,
        handletextpad=0.5,
        columnspacing=1.65,
    )


def save(fig, out, name):
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def step_figure(out, controls=False):
    f, axis = plt.subplots(2, 2, figsize=(6.3, 4.0))
    f.subplots_adjust(left=0.101, right=0.972, top=0.818, bottom=0.131, wspace=0.206, hspace=0.694)
    arms = ("reference", "private") if controls else ("coupled", "isolated")
    legend(f, arms)
    with np.load(DATA / "course.npz") as trace, np.load(DATA / "densities.npz") as bins:
        for i, sign in enumerate(("dimmer", "brighter")):
            ax, bx = axis[:, i]
            end = 300 if controls else 40
            light = s.L0 * LIGHT[sign]
            target = s.gray_albedo(light)
            for x in (ax, bx):
                axes_style(x)
            ax.set_title(("A   12% dimmer" if i == 0 else "B   12% brighter"), loc="left", pad=5)
            bx.set_title(("C" if i == 0 else "D") + "   Final 1,000 lifetimes", loc="left", pad=5)
            ax.axhline(0, lw=0.82, color=GRAY, zorder=1)
            bx.axvline(target, color=GRAY, lw=1.0, ls=(0, (1.6, 2)), zorder=1)
            for arm in arms:
                key = arm + "_grown_" + sign
                color, style = COLORS[arm], STYLES[arm]
                early = trace[key + "_early"][:, : end + 1]
                err = temperature(early, light) - s.TOPT
                ax.plot(
                    np.arange(end + 1), err.mean(axis=0), color=color, lw=1.8, ls=style, zorder=3
                )
                # Pool over independently started populations and five-lifetime censuses.
                # Neighboring 0.005 bins give a displayed width of 0.01.
                p = distributions(bins, key)[:, -1].mean(axis=0).reshape(-1, 2).sum(axis=1)
                assert abs(p.sum() - 1.0) < 1e-10
                edges = np.linspace(0, 1, len(p) + 1)
                bx.stairs(p * 100.0, edges, color=color, alpha=0.105, fill=True, zorder=1)
                bx.stairs(p * 100.0, edges, color=color, ls=style, lw=1.55, zorder=3)
            yt = [-150, -100, -50, 0, 50] if controls else [-10, -5, 0, 5, 10]
            ax.set(
                xticks=np.linspace(0, end, 4 if controls else 5),
                xlim=(0, end),
                yticks=yt,
                ylim=((-153, 80) if controls else (-10.5, 10.5)),
                xlabel="Lifetimes since the step",
            )
            bx.set(
                xlim=(0, 1),
                xticks=[0, 0.2, 0.4, 0.6, 0.8, 1],
                xlabel="Individual albedo",
                ylim=(0, 36 if controls else 20),
                yticks=[0, 10, 20, 30] if controls else [0, 5, 10, 15, 20],
            )
            if not i:
                ax.set_ylabel("Temperature error (K)")
                bx.set_ylabel("Daisies per 0.01 (%)")
    save(f, out, "reference_step" if controls else "step_distribution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    step_figure(args.out)
    if args.extra:
        step_figure(args.out, True)


if __name__ == "__main__":
    main()
