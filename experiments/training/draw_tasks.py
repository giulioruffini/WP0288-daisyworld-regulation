"""Plot errors by task and by time since a switch, using all matched copies."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from draw import HERE, NAMES, ARMS, BLUE, SIENNA, INK, SLATE, LIGHT, plt, Line2D
from tasks import TASKS, sw, SWING
from within_hold import verify

W, H = 476, 416


def plot(folder, out):
    scores = pd.read_csv(folder / "tasks.csv")
    phases = pd.read_csv(folder / "within_hold.csv")
    verify(phases, scores)
    averages = (
        scores[scores.matched == 1].groupby(["history", "task"]).rms.median().unstack()
    )
    body = averages.loc[list(ARMS), list(TASKS)].to_numpy()
    fixed = np.sqrt(
        np.mean((sw.TOPT * (np.array([1 - SWING, 1 + SWING]) ** 0.25 - 1)) ** 2)
    )
    fig = plt.figure(figsize=(W / 72, H / 72))

    def txt(x, y, label, *, size=9.4, color=INK, bold=False, center=False):
        fig.text(
            x / W,
            1 - y / H,
            label,
            ha="center" if center else "left",
            va="center",
            size=size,
            weight="bold" if bold else "normal",
            color=color,
        )

    def rule(x1, x2, y, col=LIGHT, lw=0.6):
        fig.add_artist(
            Line2D(
                [x1 / W, x2 / W],
                [1 - y / H] * 2,
                transform=fig.transFigure,
                color=col,
                lw=lw,
            )
        )

    def box(x, y, w, h, fill):
        fig.add_artist(
            plt.Rectangle(
                (x / W, 1 - (y + h) / H),
                w / W,
                h / H,
                transform=fig.transFigure,
                facecolor=fill,
                edgecolor="none",
                zorder=-1,
            )
        )

    txt(2, 8, "A", bold=True, size=11)
    txt(21, 8, "RMS temperature error on seven tests (K)", size=10.6, bold=True)
    txt(2, 45, "Prior exposure", size=9.4, bold=True)
    xvals = [158, 204, 248, 291, 334, 377, 441]
    txt(312.5, 26, "Updates at each level", center=True, size=9.1, color=SLATE)
    rule(229, 397, 34)
    for x, label in zip(
        xvals, ("Mean", "Step", "8", "4", "2", "1", "Shuffled"), strict=True
    ):
        txt(x, 45, label, center=True, bold=True)
    rule(2, 474, 55, SLATE, 0.85)
    for i, values in enumerate(np.vstack([body, [0] + [fixed] * 6])):
        y = 65 + 16 * i
        color = {3: BLUE, 4: SIENNA}.get(i, INK)
        if i < 9:
            if i % 2 == 0:
                box(2, y - 8, 472, 16, "#F3F6F8")
            txt(5, y, chr(65 + i), bold=True, color=color)
            txt(20, y, NAMES[i], color=color, size=9.25)
        else:
            rule(2, 474, y - 8)
            txt(5, y, "Fixed gray", color=SLATE)
        for j, (x, n) in enumerate(zip(xvals, values, strict=True)):
            marked = i == 4 and j in [2, 3]
            if marked:
                box(x - 20, y - 7.5, 40, 15, "#CBE8E2" if j == 2 else "#F9DDCB")
            txt(x, y, f"{n:.2f}", center=True, bold=marked)
    rule(2, 474, 218, SLATE, 0.85)
    mark = [
        ("smooth", BLUE, "o", "D   Smooth cycle"),
        ("alternating", SIENNA, "s", "E   Reordered cycle"),
    ]
    for x, (_, c, marker, label) in zip((44, 205), mark, strict=True):
        fig.add_artist(
            Line2D(
                [x / W, (x + 18) / W],
                [1 - 237 / H] * 2,
                transform=fig.transFigure,
                color=c,
                lw=1.6,
            )
        )
        fig.add_artist(
            Line2D(
                [(x + 9) / W],
                [1 - 237 / H],
                transform=fig.transFigure,
                color=c,
                marker=marker,
                ms=4.2,
            )
        )
        txt(x + 24, 237, label, color=c, bold=True, size=9.1)
    fig.add_artist(
        Line2D(
            [369 / W, 391 / W],
            [1 - 237 / H] * 2,
            transform=fig.transFigure,
            color=SLATE,
            ls="--",
            lw=1,
        )
    )
    txt(397, 237, "Fixed gray", color=SLATE, size=9.1)
    for left, right, key, n, tag, s in [
        (44, 174, "four", 4, "B", "Four"),
        (213, 473, "eight", 8, "C", "Eight"),
    ]:
        txt(left - 1, 261, tag, size=10.7, bold=True)
        txt(left + 15, 261, s + " updates per level", bold=True, size=9.55)
        ax = fig.add_axes([left / W, (H - 371) / H, (right - left) / W, 97 / H])
        ax.set(
            xlim=(-0.43, n - 0.57),
            ylim=(0, 20),
            xticks=range(n),
            yticks=[0, 5, 10, 15, 20],
        )
        ax.tick_params(pad=2, length=2.3, color=LIGHT)
        ax.grid(axis="y", color="#DAE3E9", lw=0.58)
        ax.axhline(fixed, color=SLATE, ls="--", lw=1.0)
        if key == "four":
            ax.set_ylabel("RMS error (K)", labelpad=3.3, fontsize=9.5)
        for history, c, marker, _ in mark:
            a = (
                phases[(phases.task == key) & (phases.history == history)]
                .groupby("elapsed")
                .rms.median()
            )
            assert len(a) == n
            ax.plot(
                a.index,
                a,
                color=c,
                marker=marker,
                lw=1.55,
                ms=4.3 if marker == "o" else 5.7,
                zorder=4 if marker == "o" else 3,
                markeredgewidth=0.55,
                markeredgecolor="white",
                clip_on=False,
            )
    txt(256, 404, "Completed updates since the light switched", size=9.7, center=True)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "tasks.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--out", type=Path, required=True)
    opt = p.parse_args()
    plot(opt.data, opt.out)
