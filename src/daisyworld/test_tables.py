"""A different last digit may pass. A different observation must fail."""
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import tables


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_numeric_csv(self):
        a, b = self.root / "a.csv", self.root / "b.csv"
        raw = "seed,arm,x,n\n12001,closed,0.25000000000001,800\n"
        a.write_text(raw)
        b.write_text(raw.replace("0.25000000000001", "0.25"))
        self.assertLess(tables.largest_difference(a, b), 1e-12)
        for old, new in (("seed","id"), ("closed","separate"), ("12001","12002"), ("800","799"),
                         ("0.25000000000001","0.250001"), ("0.25000000000001",""),
                         ("0.25000000000001","NaN"), ("0.25000000000001","inf"),
                         ("0.25000000000001,", ""), (raw, raw.splitlines()[0]), (raw, raw + "\n")):
            with self.subTest(value=new), self.assertRaises(ValueError):
                b.write_text(raw.replace(old,new))
                tables.largest_difference(a,b)

    def test_in_memory_replay(self):
        a = self.root / "example.csv.gz"
        saved = b"seed,T,count,state\n12001,297.2,800,healthy\n"
        a.write_bytes(gzip.compress(saved))
        tables.check_csv_bytes(a, saved.replace(b"297.2", b"297.2000000001"))
        for old, new in ((b"12001", b"12002"), (b"297.2", b"297.3"),
                         (b"800", b"799"), (b"healthy", b"stopped")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                tables.check_csv_bytes(a, saved.replace(old, new))

    def test_compressed_csv(self):
        a, b = self.root / "a.csv.gz", self.root / "b.csv.gz"
        a.write_bytes(gzip.compress(b"v,n\n1.0,2\n", mtime=1))
        b.write_bytes(gzip.compress(b"v,n\n1.00000000001,2\n", mtime=2))
        self.assertLess(tables.largest_difference(a,b), 1e-9)
        b.write_bytes(gzip.compress(b"v,n\n1.0,3\n"))
        with self.assertRaises(ValueError):
            tables.largest_difference(a,b)

    def test_json(self):
        a, b = self.root / "a.json", self.root / "b.json"
        a.write_text('{"a":[1,1.0],"b":true}')
        b.write_text('{"b":true,"a":[1,1.00000000001]}')
        self.assertLess(tables.largest_difference(a,b), 1e-9)
        for other in ['{"a":[1,1.0],"b":1}', '{"a":[1,1.0]}', '{"a":[1,1.01],"b":true}']:
            b.write_text(other)
            with self.assertRaises(ValueError):
                tables.largest_difference(a,b)

    def test_arrays(self):
        a, b = self.root / "a.npz", self.root / "b.npz"
        np.savez(a, temperature=[298.0], count=[800])
        np.savez(b, temperature=[298.0 + 1e-11], count=[800])
        tables.compare(a,b)
        for t, n in (([298.001],[800]), ([298.0],[799]), ([298.0],[800.0]), ([np.nan],[800])):
            np.savez(b, temperature=t, count=n)
            with self.assertRaises(AssertionError):
                tables.compare(a,b)


if __name__ == "__main__":
    unittest.main()
