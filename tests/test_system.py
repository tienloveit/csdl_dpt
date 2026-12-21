"""Regression tests for original Colab vectors and exact benchmark split."""
import sqlite3
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from catalog import Catalog, Index, evaluate
from vision import DIMENSIONS, extract, prepare

class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat = Catalog(ROOT/'instance'/'trees.db')

    def test_split_and_precision(self):
        self.assertEqual(sum(self.cat.counts().values()),610)
        self.assertEqual(len(self.cat.feature_rows()),488)
        report=evaluate(self.cat)
        self.assertEqual(report['queries'],122)
        self.assertEqual(report['database'],488)
        self.assertEqual(report['hits_combined'],156)
        self.assertAlmostEqual(report['overall'][-1],0.2557377049180328,places=12)

    def test_upload_features_match_shapes(self):
        con=sqlite3.connect(ROOT/'instance'/'trees.db')
        rel=con.execute("SELECT Relative_Path FROM images WHERE split_type='query' LIMIT 1").fetchone()[0]
        root=ROOT/'Dataset_CSDLDPT_512-20261120T163644Z-1-001'/'Dataset_CSDLDPT_512'
        feat=extract(prepare((root/rel).read_bytes()))
        self.assertEqual(tuple(len(x) for x in feat),DIMENSIONS)
        self.assertTrue(all(np.isfinite(x).all() for x in feat))
        self.assertEqual(len(Index(self.cat.feature_rows()).search(feat)),5)
        con.close()

if __name__ == '__main__': unittest.main()
