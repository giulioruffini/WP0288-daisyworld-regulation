"""Read the same archived inputs in a checkout or an unpacked source tree."""
from functools import cache
from hashlib import file_digest, sha256
from pathlib import Path


@cache
def manifest(root):
    entries = {}
    for line in (root / "results/SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in entries or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid manifest entry: {name}")
        entries[name] = digest
    if not entries:
        raise ValueError("Empty reference manifest")
    return entries


def verify(root, name, actual):
    if actual != manifest(root).get(name):
        raise ValueError(f"Changed or missing reference in manifest: {name}")


def checked_bytes(root, name):
    """Check the data or model code before use, including in worker processes."""
    data = (root / name).read_bytes()
    verify(root, name, sha256(data).hexdigest())
    return data


def check_model(root):
    for name in ("src/daisyworld/switch.py", "src/daisyworld/coding.py",
                 "src/daisyworld/exposure_inputs.py", "src/daisyworld/inputs/exposure.npz",
                 "experiments/controls/replay.py", "experiments/controls/coupled.py",
                 "experiments/fast_cycles/gray_cycles.py"):
        checked_bytes(root, name)


def validate_inputs(root):
    files = manifest(root)
    for name in files:
        with (root / name).open("rb") as stream:
            verify(root, name, file_digest(stream, "sha256").hexdigest())
    print(f"Verified the SHA-256 digests of {len(files)} reference files.", flush=True)
