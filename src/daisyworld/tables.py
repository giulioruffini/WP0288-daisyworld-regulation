"""Compare regenerated measurements without mistaking rounding for a new result.

Names, dimensions, counts, integer tokens and missing entries must match.
Allow decimal values to differ by at most one part in 10^9, or 10^-9 near zero.
"""
import csv
import gzip
from io import StringIO
from itertools import zip_longest
import json
import math

import numpy as np

TOLERANCE = 1e-9


def decimal(value):
    """Return a finite real when a token has a decimal point or exponent."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str) and any(mark in value for mark in ".eE"):
        try:
            number = float(value)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def value_gap(a, b, name, place):
    if type(a) is type(b) and (a == b or (a != a and b != b)):
        return 0.
    x, y = decimal(a), decimal(b)
    if x is None or y is None or not math.isclose(x, y, rel_tol=TOLERANCE, abs_tol=TOLERANCE):
        raise ValueError(f"Different entry in {name} at {place}: {a!r} and {b!r}")
    return abs(x - y)


def json_gap(a, b, name, path=()):
    if isinstance(a, (dict, list)):
        if type(a) is not type(b) or len(a) != len(b) or (isinstance(a, dict) and a.keys() != b.keys()):
            raise ValueError(f"Different layout in {name} at {path}")
        keys = a.keys() if isinstance(a, dict) else range(len(a))
        return max((json_gap(a[k], b[k], name, path + (k,)) for k in keys), default=0.)
    return value_gap(a, b, name, path)


def csv_gap(old, new, name):
    """Compare one row at a time, retaining column boundaries and empty rows."""
    largest = 0.
    for i, (a, b) in enumerate(zip_longest(csv.reader(old), csv.reader(new)), 1):
        if a is None or b is None or len(a) != len(b):
            raise ValueError(f"Different layout in {name} on row {i}")
        if a != b:
            for j, (x, y) in enumerate(zip(a, b), 1):
                largest = max(largest, value_gap(x, y, name, (i, j)))
    return largest


def check_csv_bytes(original, raw):
    """Compare a CSV held in memory under the same rules as a file on disk."""
    opener = gzip.open if original.suffix == ".gz" else open
    with opener(original, "rb") as stream:
        saved = stream.read()
    if saved != raw:
        gap = csv_gap(StringIO(saved.decode()), StringIO(raw.decode()), original.name)
        print(f"Verified {original.name}, rounding differences up to {gap:.1e}", flush=True)


def largest_difference(original, fresh):
    if original.read_bytes() == fresh.read_bytes():
        return 0.
    if original.suffix == ".json":
        return json_gap(json.loads(original.read_text()), json.loads(fresh.read_text()), original.name)
    if original.suffix == ".csv" or original.name.endswith(".csv.gz"):
        opener = gzip.open if original.suffix == ".gz" else open
        with opener(original, "rt", newline="") as a, opener(fresh, "rt", newline="") as b:
            return csv_gap(a, b, original.name)
    if original.suffix == ".gz" and gzip.decompress(original.read_bytes()) == gzip.decompress(fresh.read_bytes()):
        return 0.
    raise ValueError(f"Different file: {original.name}")


def check(original, fresh):
    gap = largest_difference(original, fresh)
    print(f"Verified {original.name}" + (f", rounding differences up to {gap:.1e}" if gap else ", identical values"), flush=True)


def compare(original, fresh):
    if original.suffix != ".npz":
        return check(original, fresh)
    with np.load(original, allow_pickle=False) as a, np.load(fresh, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError(f"Different arrays in {original.name}")
        for key in a.files:
            x, y = a[key], b[key]
            if x.dtype.kind == "f":
                np.testing.assert_allclose(y, x, rtol=TOLERANCE, atol=TOLERANCE, strict=True, err_msg=key)
            else:
                np.testing.assert_array_equal(x, y, strict=True, err_msg=key)
    print(f"Verified arrays in {original.name}", flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    compare(args.reference, args.replay)
