"""Compare reading ten with the state after update ten in WP0288.

Use the saved founders, words and random streams. Check the entire archived
trajectory before using its one additional albedo after the last update.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[2] / "src" / "daisyworld"
sys.path.insert(0, str(CODE))
from binary import BLOCK, HIGH, LOW, M, classes, enter, identical_jobs
from switch import D, N, OPT, PERIOD, update


def replay(job):
    reference, bits, founders = job
    seed = reference["seed"]
    key = f'{reference["history"]}_{seed}_'
    a = enter(founders, seed)
    rng = np.random.default_rng([20261216, seed, 2])
    readings = np.empty((M, BLOCK, 2))
    after = np.empty(M)
    for j, light in enumerate(np.where(bits, HIGH, LOW)):
        for t in range(BLOCK):
            readings[j, t, 0] = a.mean()
            temp = update(a, light, rng, mutate=True)
            if temp is None:
                raise RuntimeError(f"Reproduction stopped in {key}, interval {j+1}")
            readings[j, t, 1] = temp
        after[j] = a.mean()
    with np.load(CODE / "data/gray/binary.npz") as archive:
        np.testing.assert_array_equal(bits, archive[key+"bits"])
        # Different math libraries can round a mean or a fourth root to
        # adjacent floats. Check every classification separately and exactly.
        mean, temp = readings[:, :, 0], readings[:, :, 1]
        stored_mean, stored_temp = archive[key+"A"], archive[key+"T"]
        np.testing.assert_array_max_ulp(mean, stored_mean, maxulp=1)
        np.testing.assert_array_max_ulp(temp, stored_temp, maxulp=1)
        np.testing.assert_array_equal(mean > OPT, stored_mean > OPT)
        np.testing.assert_array_equal(classes(temp), classes(stored_temp))
        changes = int((mean != stored_mean).sum()), int((temp != stored_temp).sum())
        np.testing.assert_array_equal(after[:-1], archive[key+"A"][1:, 0])
    before, temp = readings[:, -1, :].T
    assert (classes(temp) == 1).all()
    for albedo in (before, after):
        assert (albedo != OPT).all()
        np.testing.assert_array_equal(albedo > OPT, bits)
    if key == "gradual_7_":
        sample = np.column_stack((bits, temp, 100*before, 100*after))[10:14]
        np.testing.assert_array_equal(np.rint(sample), [
            [0, 295, 57, 57], [1, 294, 68, 68], [0, 295, 57, 56], [1, 292, 69, 69]])
    triples = (bits[:-2] == bits[2:]) & (bits[:-2] != bits[1:-1])
    for albedo in (before, after):
        assert (albedo[2:][triples] != albedo[:-2][triples]).all()
    return int(triples[:-1].sum()), int(triples[-1]), *changes


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so the checks remain enabled.")
    assert (N, D, PERIOD, BLOCK, M) == (8000, 800, 30, 10, 256)
    with ProcessPoolExecutor(max_workers=3) as pool:
        counts = list(pool.map(replay, identical_jobs(CODE / "data")))
    assert len(counts) == 108
    stored, extra, means, temps = np.sum(counts, axis=0)
    assert (stored, extra) == (6625, 27)
    print(f"All {len(counts)*M*BLOCK:,} albedo and temperature classifications matched.")
    print(f"One rounding step apart: {means} mean albedos and {temps} temperatures.")
    print(f"Both samples identified the light in all {len(counts)*M:,} intervals.")
    print(f"Alternating triples after update ten: {stored:,} archived, {extra} more by replay.")
