"""Compare a recomputed table with its archived copy, allowing for rounding.

Mathematical libraries round the last digits differently. Labels, counts and
the shape of a table must agree exactly. Two decimal numbers agree when they
differ by at most one part in 10^9, or by 10^-9 near zero.
"""
import csv
import json
import math

TOLERANCE = 1e-9


def values(path):
    """List every entry of a CSV or JSON file with its position."""
    if path.suffix == ".json":
        def walk(node, place):
            if isinstance(node, dict):
                yield place, sorted(node)
                for key in node:
                    yield from walk(node[key], place + (key,))
            elif isinstance(node, list):
                yield place, len(node)
                for i, item in enumerate(node):
                    yield from walk(item, place + (i,))
            else:
                yield place, node
        return list(walk(json.loads(path.read_text()), ()))
    with path.open(newline="") as stream:
        return [((i, j), cell) for i, row in enumerate(csv.reader(stream)) for j, cell in enumerate(row)]


def decimal(value):
    """Return a finite number written with a decimal point or exponent, else None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str) and any(mark in value for mark in ".eE"):
        try:
            number = float(value)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def largest_difference(original, fresh):
    """Return the largest rounding difference. Raise ValueError at any other difference."""
    if original.read_bytes() == fresh.read_bytes():
        return 0.0
    old, new = values(original), values(fresh)
    if [place for place, _ in old] != [place for place, _ in new]:
        raise ValueError(f"Different layout in {original.name}")
    largest = 0.0
    for (place, a), (_, b) in zip(old, new):
        if a == b or (a != a and b != b):
            continue
        x, y = decimal(a), decimal(b)
        if x is None or y is None or not math.isclose(x, y, rel_tol=TOLERANCE, abs_tol=TOLERANCE):
            raise ValueError(f"Different entry in {original.name} at {place}: {a!r} and {b!r}")
        largest = max(largest, abs(x - y))
    return largest


def check(original, fresh):
    """Print whether two tables are identical or agree up to rounding."""
    gap = largest_difference(original, fresh)
    print(f"Verified {original.name}" + (f", rounding differences up to {gap:.1e}" if gap else ", identical"), flush=True)
