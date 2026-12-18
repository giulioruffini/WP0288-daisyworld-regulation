"""Shared vector elements for the two diagrams."""
import math

NAVY, INK, MUTED = "#001A4D", "#2A2C33", "#545A68"
TEAL, RUST, BLUE, GOLD = "#05766F", "#B24B21", "#275994", "#A06C11"
STEEL, GROUND = "#627887", "#B9C2B0"
CENTER = "#E0A526"
MONO = "font-family: 'IBM Plex Mono', Menlo, monospace"
HEAD = "font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif"

# Model constants (Section 2 of the paper).
S, SIGMA, L0 = 917.0, 5.67e-8, 1.26
TOPT, K, Q = 295.5, 0.003265, 20.0
HALF = 1 / math.sqrt(K)                      # 17.5 K, where growth stops
GRAY = 1 - SIGMA * TOPT ** 4 / (S * L0)      # 0.626

MAIN = dict(replaced=0.1, lifetime=10, cycle=30, cycles=46, response=2, split=480, gray=1440)


def temperature(albedo, light=L0):
    return (S * light * (1 - albedo) / SIGMA) ** 0.25


def growth(T):
    return max(0.0, 1 - K * (T - TOPT) ** 2)


def petal(albedo):
    """Petal color for an albedo: the dark group is near 0.14, the light group near 0.96."""
    u = min(1.0, max(0.0, (albedo - 0.14) / (0.96 - 0.14)))
    lo, hi = (0x1E, 0x22, 0x30), (0xFF, 0xFF, 0xFF)
    return "rgb(" + ",".join(str(round(a + u * (b - a))) for a, b in zip(lo, hi)) + ")"


DARK, LIGHT = petal(0.14), petal(0.96)


def daisy(cx, cy, r, fill, edge="#7C8595", opacity=1.0):
    parts = [f'<g style="opacity: {opacity};">']
    for i in range(8):
        ang = i * 45
        x = cx + 0.52 * r * math.cos(math.radians(ang))
        y = cy + 0.52 * r * math.sin(math.radians(ang))
        parts.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{0.46*r:.1f}" ry="{0.2*r:.1f}" '
                     f'transform="rotate({ang} {x:.1f} {y:.1f})" style="fill: {fill}; stroke: {edge}; stroke-width: 1;"></ellipse>')
    parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{0.3*r:.1f}" style="fill: {CENTER}; stroke: #8A6410; stroke-width: 1;"></circle></g>')
    return "".join(parts)


def arrow(x1, y1, x2, y2, color, width=2.5, head=8):
    ang = math.atan2(y2 - y1, x2 - x1)
    a1, a2 = ang + math.radians(150), ang - math.radians(150)
    hx1, hy1 = x2 + head * math.cos(a1), y2 + head * math.sin(a1)
    hx2, hy2 = x2 + head * math.cos(a2), y2 + head * math.sin(a2)
    return (f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f} M{hx1:.1f} {hy1:.1f} L{x2:.1f} {y2:.1f} L{hx2:.1f} {hy2:.1f}" '
            f'style="fill: none; stroke: {color}; stroke-width: {width}; stroke-linecap: round; stroke-linejoin: round;"></path>')


def heat(x, y, color, n=3, step=13, width=2.4):
    """A wavy arrow pointing up from (x, y): heat leaving the surface."""
    d = f"M{x:.1f} {y:.1f}"
    for i in range(n):
        d += f" q {7 if i % 2 == 0 else -7} {-step/2:.1f} 0 {-step:.1f}"
    top = y - n * step
    return (f'<path d="{d}" style="fill: none; stroke: {color}; stroke-width: {width}; stroke-linecap: round;"></path>'
            + arrow(x, top + 2, x, top - 9, color, width, 7))


def text(x, y, s, size=15, fill=MUTED, anchor="start", weight=400, spacing=1, family=MONO):
    return (f'<text x="{x:.1f}" y="{y:.1f}" style="{family}; font-size: {size}px; font-weight: {weight}; '
            f'letter-spacing: {spacing}px; fill: {fill}; text-anchor: {anchor};">{s}</text>')


def svg(w, h, body, label):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}" '
            f'style="width: 100%; height: auto; display: block; overflow: visible;">{body}</svg>')


# Panel 1: the star, the daisy-covered surface, and the three flows of energy.
def panel_planet():
    b = []
    w, h = 600, 250
    curve = lambda x: (1 - x / w) ** 2 * 236 + 2 * (x / w) * (1 - x / w) * 150 + (x / w) ** 2 * 236
    sx, sy = 58, 52
    b.append(f'<circle cx="{sx}" cy="{sy}" r="29" style="fill: #F2B33D; stroke: {GOLD}; stroke-width: 2;"></circle>')
    for i in range(10):
        a = math.radians(i * 36)
        b.append(f'<line x1="{sx+36*math.cos(a):.1f}" y1="{sy+36*math.sin(a):.1f}" x2="{sx+46*math.cos(a):.1f}" '
                 f'y2="{sy+46*math.sin(a):.1f}" style="stroke: {GOLD}; stroke-width: 2.5; stroke-linecap: round;"></line>')
    b.append(text(sx, 118, "STAR", 14, GOLD, "middle", 500, 2))
    b.append(f'<path d="M0 236 Q {w/2} 150 {w} 236 L {w} {h} L 0 {h} Z" style="fill: {GROUND}; stroke: {STEEL}; stroke-width: 2;"></path>')
    shades = [0.14, 0.96, 0.14, 0.96, 0.96, 0.14, 0.96, 0.14, 0.14, 0.96]
    for i, a in enumerate(shades):
        x = 40 + 57.8 * i
        b.append(daisy(x, curve(x) - 13, 15, petal(a)))
    # incoming light
    for x1, y1, x2, y2 in ((112, 62, 214, 148), (128, 40, 262, 142)):
        b.append(arrow(x1, y1, x2, y2, GOLD, 3))
    b.append(text(190, 30, "INCOMING RADIATION", 14, GOLD, "start", 500, 2))
    b.append(text(190, 49, "stellar irradiance", 14, GOLD, "start"))
    # reflected light
    for x1, y1, x2, y2 in ((312, 140, 368, 62), (352, 142, 408, 64)):
        b.append(arrow(x1, y1, x2, y2, STEEL, 2.4))
    b.append(text(420, 30, "REFLECTED", 14, STEEL, "start", 500, 2))
    b.append(text(420, 49, "the fraction A,", 14, STEEL, "start"))
    b.append(text(420, 66, "the mean shade", 14, STEEL, "start"))
    # emitted heat
    for x in (486, 520, 554):
        b.append(heat(x, curve(x) - 34, RUST))
    b.append(text(520, 104, "HEAT EMITTED", 14, RUST, "middle", 500, 2))
    b.append(text(w / 2, 222, "the surface absorbs the rest and warms", 14, NAVY, "middle", 500))
    b.append(text(w / 2, 242, "one temperature T for the whole planet", 14, NAVY, "middle"))
    return svg(w, h, "".join(b), "Light from the star reaches a surface covered by dark and light daisies; part is reflected, the rest is absorbed, and the planet emits heat at one temperature")


# Panel 2: the temperature of the planet against irradiance and surface albedo, and of a patch against the planet.
def panel_replacement():
    b = []
    xs = [150 + 46 * i for i in range(10)]
    shades = [0.14, 0.96, 0.14, 0.96, 0.96, 0.14, 0.96, 0.14, 0.96, 0.14]
    gap, parent = 6, 2
    # death
    for i, (xx, a) in enumerate(zip(xs, shades)):
        if i == gap:
            b.append(daisy(xx, 30, 15, petal(a), opacity=0.28))
            b.append(f'<circle cx="{xx}" cy="30" r="19" style="fill: none; stroke: {RUST}; stroke-width: 2; stroke-dasharray: 4 3;"></circle>')
        else:
            b.append(daisy(xx, 30, 15, petal(a)))
    b.append(text(0, 26, "1", 22, RUST, "start", 500, 0))
    b.append(text(22, 26, "DEATH", 15, RUST, "start", 500, 2))
    b.append(text(22, 44, "at random", 14, INK, "start", 500))
    one_in = {10: "ten", 20: "twenty", 5: "five"}[round(1 / MAIN["replaced"])]
    b.append(text(22, 68, f"at each update one site in {one_in} is vacated", 14, INK, "start"))
    # birth
    y2 = 120
    for i, (xx, a) in enumerate(zip(xs, shades)):
        if i == gap:
            b.append(daisy(xx, y2, 15, petal(shades[parent])))
            b.append(f'<circle cx="{xx}" cy="{y2}" r="19" style="fill: none; stroke: {TEAL}; stroke-width: 2;"></circle>')
        else:
            b.append(daisy(xx, y2, 15, petal(a)))
    b.append(f'<path d="M{xs[parent]} {y2-20} Q {(xs[parent]+xs[gap])/2} {y2-52} {xs[gap]-6} {y2-22}" style="fill: none; stroke: {TEAL}; stroke-width: 2.4; stroke-linecap: round;"></path>')
    b.append(arrow(xs[gap] - 12, y2 - 28, xs[gap] - 5, y2 - 21, TEAL, 2.4, 7))
    b.append(text(0, y2 - 4, "2", 22, TEAL, "start", 500, 0))
    b.append(text(22, y2 - 4, "BIRTH", 15, TEAL, "start", 500, 2))
    b.append(text(22, y2 + 14, "by growth", 14, INK, "start", 500))
    b.append(text(22, y2 + 38, "the offspring of a parent drawn by its growth fills the site", 14, INK, "start"))
    # inheritance
    y3 = 200
    b.append(text(0, y3 + 2, "3", 22, NAVY, "start", 500, 0))
    b.append(text(22, y3 + 2, "INHERITANCE", 15, NAVY, "start", 500, 2))
    b.append(daisy(xs[0] + 24, y3 - 4, 15, petal(0.30)))
    b.append(arrow(xs[0] + 50, y3 - 4, xs[0] + 82, y3 - 4, NAVY, 2.2, 7))
    b.append(daisy(xs[0] + 108, y3 - 4, 15, petal(0.38)))
    b.append(text(22, y3 + 20, "of the shade", 14, INK, "start", 500))
    b.append(text(22, y3 + 44, "the offspring has its parent's shade, slightly changed", 14, INK, "start"))
    return svg(600, 250, "".join(b), "At each update one site in ten is vacated at random; the vacancy is filled by the offspring of a parent drawn in proportion to its growth; the offspring inherits its parent's shade with a small random change")


# Panel 5: the two opposing responses.
def panel_pushpull():
    b = []
    for cx, col, lab, fill, who, change, why, verb, vcol, up in (
            (118, BLUE, "COLD PLANET", DARK, "dark daisies", "the surface darkens", "and absorbs more", "it warms", RUST, True),
            (366, RUST, "HOT PLANET", LIGHT, "light daisies", "the surface lightens", "and reflects more", "it cools", BLUE, False)):
        b.append(text(cx, 18, lab, 15, col, "middle", 500, 2))
        b.append(daisy(cx, 50, 18, fill))
        b.append(text(cx, 88, who, 15, INK, "middle", 500))
        b.append(text(cx, 106, "leave more offspring", 14, INK, "middle"))
        b.append(arrow(cx, 116, cx, 130, col, 2.2, 7))
        b.append(text(cx, 150, change, 14, INK, "middle"))
        b.append(text(cx, 168, why, 14, INK, "middle"))
        b.append(arrow(cx, 178, cx, 192, col, 2.2, 7))
        ax = cx - 52
        b.append(arrow(ax, 224, ax, 202, vcol, 4, 10) if up else arrow(ax, 202, ax, 224, vcol, 4, 10))
        b.append(text(ax + 16, 220, verb, 18, vcol, "start", 500))
    b.append(f'<line x1="242" y1="6" x2="242" y2="226" style="stroke: #D6CCBA; stroke-width: 1.5;"></line>')
    return svg(484, 230, "".join(b), "On a cold planet dark daisies leave more offspring, the surface darkens, absorbs more and the planet warms; on a hot planet light daisies leave more offspring, the surface lightens, reflects more and the planet cools")


# Panel 6: the durations of the main experiment on a logarithmic scale of daisy lifetimes.
