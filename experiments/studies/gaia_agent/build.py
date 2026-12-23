"""Draw the supplemental diagram of Gaia and the individual daisy."""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None      # before the change of directory
ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)                                    # print_rules resolves its inputs from the project root
spec = importlib.util.spec_from_file_location("print_rules", ROOT / "src/tools/print_rules.py")
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)
art, text = pr.art, pr.text
NAVY, INK, SLATE, TEAL, RUST, GOLD, SERIF = pr.NAVY, pr.INK, pr.SLATE, pr.TEAL, pr.RUST, pr.GOLD, pr.SERIF
W, H = 1248, 592
SKY, SOIL, THREAD = "#EEF4FA", "#F4EFE6", RUST


def heading(x, y, letter, title):
    return pr.group(x, y, f'<circle cx="19" cy="19" r="17.5" fill="white" stroke="{NAVY}" stroke-width="2.5"/>'
                    + text(19, 27, letter, 23, NAVY, "middle", 700) + text(51, 29, title, 30, NAVY, weight=700))


def star(cx, cy, r=30):
    out = f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#F2B33D" stroke="{art.GOLD}" stroke-width="2"/>'
    for i in range(10):
        a = np.radians(i * 36)
        out += (f'<line x1="{cx+(r+7)*np.cos(a):.1f}" y1="{cy+(r+7)*np.sin(a):.1f}" x2="{cx+(r+17)*np.cos(a):.1f}" '
                f'y2="{cy+(r+17)*np.sin(a):.1f}" stroke="{art.GOLD}" stroke-width="2.5" stroke-linecap="round"/>')
    return out


def thread(d, width):
    return f'<path d="{d}" fill="none" stroke="{THREAD}" stroke-width="{width}" stroke-linecap="round" opacity=".9"/>'


def strand(xs, ys):
    """A smooth line through the points."""
    d = f"M{xs[0]:.1f} {ys[0]:.1f}"
    for i in range(1, len(xs) - 1):
        d += f" Q{xs[i]:.1f} {ys[i]:.1f} {(xs[i]+xs[i+1])/2:.1f} {(ys[i]+ys[i+1])/2:.1f}"
    return d + f" L{xs[-1]:.1f} {ys[-1]:.1f}"


def mycelium(roots, ground, lo, hi, depth, seed):
    """Threads below the ground that join every root to two common strands."""
    rng = np.random.default_rng(seed)
    out, level = "", []
    for share, wobble, width, knots in ((.50, 8, 3.2, 11), (.88, 6, 2.4, 9)):
        xs = np.linspace(lo, hi, knots)
        ys = ground + share * depth + rng.uniform(-wobble, wobble, knots)
        level.append((xs, ys))
        out += thread(strand(xs, ys), width)
    upper = lambda x: float(np.interp(x, *level[0]))
    lower = lambda x: float(np.interp(x, *level[1]))
    for x in roots:
        xj = x + rng.uniform(-20, 20)
        out += thread(f"M{x:.1f} {ground:.1f} Q{x+rng.uniform(-12, 12):.1f} {ground+.28*depth:.1f} {xj:.1f} {upper(xj):.1f}", 2.2)
        side = rng.choice([-1, 1])
        out += thread(f"M{x:.1f} {ground+.13*depth:.1f} q{side*8:.1f} 9 {side*rng.uniform(15, 26):.1f} {rng.uniform(10, 19):.1f}", 1.5)
        out += f'<circle cx="{xj:.1f}" cy="{upper(xj):.1f}" r="3.6" fill="{THREAD}"/>'
    links = max(3, int((hi - lo) / 70))
    for x in np.linspace(lo + 30, hi - 30, links) + rng.uniform(-12, 12, links):
        xl = x + rng.uniform(-24, 24)
        out += thread(f"M{x:.1f} {upper(x):.1f} Q{(x+xl)/2+rng.uniform(-10, 10):.1f} {(upper(x)+lower(xl))/2:.1f} {xl:.1f} {lower(xl):.1f}", 1.8)
        # a fine twig off the lower strand
        xt = xl + rng.uniform(-30, 30)
        out += thread(f"M{xt:.1f} {lower(xt):.1f} q{rng.uniform(-8, 8):.1f} 7 {rng.uniform(-18, 18):.1f} {rng.uniform(9, 15):.1f}", 1.3)
    return out


def gaia():
    x0, y0, w, h, ground = 160, 112, 580, 368, 300
    out = (f'<clipPath id="gaia"><rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="26"/></clipPath>'
           f'<g clip-path="url(#gaia)"><rect x="{x0}" y="{y0}" width="{w}" height="{ground-y0}" fill="{SKY}"/>'
           f'<rect x="{x0}" y="{ground}" width="{w}" height="{y0+h-ground}" fill="{SOIL}"/></g>'
           f'<path d="M{x0} {ground} H{x0+w}" stroke="{art.STEEL}" stroke-width="2"/>')
    roots = [205 + 61.25 * k for k in range(9)]
    out += mycelium(roots, ground, x0 + 22, x0 + w - 22, 96, 7)
    for x, dark in zip(roots, (1, 0, 1, 1, 0, 1, 0, 0, 1)):
        out += art.daisy(x, ground - 19, 17, art.DARK if dark else art.LIGHT)
    out += (f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="26" fill="none" stroke="{TEAL}" stroke-width="2.6" '
            f'stroke-dasharray="10 7"/>')
    out += text(x0 + 18, y0 + 32, "Gaia", 27, TEAL, weight=700) + text(x0 + 18, y0 + 58, "living surface and atmosphere", 21, TEAL, weight=500)
    out += text(450, 436, "Temperature of the planet", 24, RUST, "middle", 700)
    out += text(450, 464, "set by all the daisies, felt by each", 21, INK, "middle")
    # the World and the three flows across the boundary
    out += text(10, 72, "World: star and space", 22, SLATE, weight=600)
    out += star(70, 158) + text(70, 226, "Star", 22, GOLD, "middle", 600)
    out += art.arrow(108, 172, 252, 248, art.GOLD, 3, 10) + art.arrow(98, 192, 196, 250, art.GOLD, 3, 10)
    out += text(10, 262, "Starlight in", 22, GOLD, weight=600)
    out += art.arrow(450, 258, 522, 70, art.STEEL, 3, 10) + text(536, 68, "Reflected light out", 22, SLATE, weight=600)
    for j, x in enumerate((604, 632, 660)):
        out += art.heat(x, 252 - 9 * (j % 2), RUST, 9, 17, 2.6)
    out += text(676, 100, "Infrared out", 22, RUST, weight=600)
    return out


def daisy_agent():
    x, y, ground = 880, 236, 322
    out = (f'<rect x="806" y="{ground}" width="142" height="74" rx="6" fill="{SOIL}"/>'
           f'<path d="M806 {ground} H948" stroke="{art.STEEL}" stroke-width="2"/>')
    out += mycelium([x], ground, 816, 938, 60, 11)
    out += f'<path d="M{x} {y+40} V{ground}" stroke="#4E7A4B" stroke-width="4" stroke-linecap="round"/>'
    out += art.daisy(x, y, 44, art.DARK)
    out += art.arrow(914, 204, 948, 160, art.STEEL, 3, 10)
    out += text(962, 150, "Reflects a fixed fraction", 22, SLATE, weight=600) + text(962, 177, "of the incident light", 22, SLATE, weight=600)
    out += text(962, 238, "Its temperature sets", 22, TEAL, weight=600) + text(962, 265, "its reproductive weight", 22, TEAL, weight=600)
    out += art.arrow(856, 372, 856, 292, RUST, 3, 10)
    out += text(962, 350, "Darker than average,", 22, RUST, weight=600) + text(962, 377, "so warmer than the planet", 22, RUST, weight=600)
    return out


def diagram():
    lines_a = ("Gaia returns reflected starlight and emits infrared radiation.",
               "Its temperature links the daisies as a mycelium links the roots of plants.")
    lines_b = ("A daisy keeps its shade for life.", "Its share of births can change as the",
               "planet warms or cools.")
    body = heading(3, 5, "A", "Gaia is the agent") + gaia() + heading(790, 5, "B", "The daisy is a sub-agent") + daisy_agent()
    body += "".join(text(3, 520 + 27 * j, t, 22, INK, weight=400, family=SERIF) for j, t in enumerate(lines_a))
    body += "".join(text(790, 520 + 27 * j, t, 22, INK, weight=400, family=SERIF) for j, t in enumerate(lines_b))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">'
            f'<rect width="100%" height="100%" fill="white"/>{body}</svg>')


if __name__ == "__main__":
    pr.diagram = diagram                      # print with the rules diagram's fonts and PDF settings
    pr.render(OUT)
    pr.inspect(OUT)
