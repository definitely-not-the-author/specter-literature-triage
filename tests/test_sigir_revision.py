"""Regression tests for the SIGIR 2027 revision. Run: python -m unittest discover tests"""
import importlib.util
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import triage_metrics as tm  # noqa: E402

_s = importlib.util.spec_from_file_location("h05", SRC / "05h_nested_stacking.py")
h = importlib.util.module_from_spec(_s)
_s.loader.exec_module(h)


class MetricFixture(unittest.TestCase):
    y = [1, 0, 1, 0, 1]
    s = [5, 4, 3, 2, 1]  # already in rank order

    def test_hand_checked(self):
        self.assertAlmostEqual(tm.average_precision(self.y, self.s), float(Fraction(34, 45)))
        self.assertEqual(tm.precision_at_k(self.y, self.s, 2), 0.5)
        self.assertEqual(tm.depth_at_recall(self.y, self.s, 0.5), 3)
        self.assertEqual(tm.depth_at_recall(self.y, self.s, 0.9), 5)

    def test_zero_positives_and_small_pool(self):
        self.assertTrue(math.isnan(tm.average_precision([0, 0], [1, 2])))
        self.assertTrue(math.isnan(tm.depth_at_recall([0, 0], [1, 2], 0.9)))
        self.assertEqual(tm.precision_at_k([1, 0], [2, 1], 100), 0.01)  # divide by k

    def test_float_ceiling_guard(self):
        y = [1] * 10  # 0.7 * 10 = 7.000000000000001 must still need 7
        self.assertEqual(tm.depth_at_recall(y, list(range(10, 0, -1)), 0.7), 7)

    def test_ties_deterministic_by_input_order(self):
        self.assertEqual(tm.average_precision([1, 0], [1, 1]), 1.0)
        self.assertEqual(tm.average_precision([0, 1], [1, 1]), 0.5)

    def test_direction_higher_score_ranks_first(self):
        self.assertEqual(tm.average_precision([1, 0], [0.1, 0.9]), 0.5)


def synthetic(n=200, pos=30, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, int)
    y[rng.choice(n, pos, replace=False)] = 1
    vocab = [f"w{i}" for i in range(40)]
    words = [" ".join(rng.choice(vocab[:10] if t else vocab[10:], 12)) + " common shared"
             for t in y]
    df = pd.DataFrame({"record_id": [f"#{i}" for i in range(n)], "title": words,
                       "abstract": words, "is_relevant": y})
    for c in h.LEXICAL + h.SEMANTIC:
        df[c] = rng.random(n) + 0.5 * y
    return df, y, (df["title"] + " " + df["abstract"])


class NestedStacking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.y, cls.text = synthetic()
        cls.models = {h.LR: h.legacy.make_models()[h.LR]}
        cls.folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(cls.df, cls.y))

    def test_splits_disjoint_one_prediction_per_record(self):
        seen = np.concatenate([te for _, te in self.folds])
        self.assertEqual(sorted(seen), list(range(len(self.df))))
        for tr, te in self.folds:
            self.assertFalse(set(tr) & set(te))

    def test_outer_test_labels_not_used(self):
        tr, te = self.folds[0]
        a = h.run_outer_fold(self.df, self.y, self.text, tr, te, 42, "nested",
                             h.FEATURE_SETS, self.models)
        y2 = self.y.copy()
        y2[te] = 1 - y2[te]  # perturb only outer-test labels
        b = h.run_outer_fold(self.df, y2, self.text, tr, te, 42, "nested",
                             h.FEATURE_SETS, self.models)
        for k in a[0]:
            np.testing.assert_array_equal(a[0][k], b[0][k])
        for k in a[1]:
            pd.testing.assert_frame_equal(a[1][k], b[1][k])
        np.testing.assert_array_equal(a[2], b[2])

    def test_feature_groups_removed_completely(self):
        tr, te = self.folds[0]
        _, X, _, _ = h.run_outer_fold(self.df, self.y, self.text, tr, te, 42, "nested",
                                      h.FEATURE_SETS, self.models)
        for name, cols in h.FEATURE_SETS.items():
            for gone in set(h.ORDER) - set(cols):
                self.assertFalse([c for c in X[name].columns if c.startswith(gone)],
                                 f"{name} leaks {gone}")
        no_sem = X["tar_lexical"].columns
        self.assertFalse({"dense_score_mean", "lexical_minus_dense"} & set(no_sem))

    def test_pct_rank_matches_pandas(self):
        v = np.array([3.0, 1.0, 2.0, 2.0, 5.0])
        pct, _ = h.pct_rank(v, v)
        np.testing.assert_allclose(pct, pd.Series(v).rank(pct=True).to_numpy())


_c = importlib.util.spec_from_file_location("i05", SRC / "05i_cal_simulation.py")
cal = importlib.util.module_from_spec(_c)
_c.loader.exec_module(cal)


class CalSequential(unittest.TestCase):
    def test_picks_depend_only_on_observed_labels(self):
        df, y, text = synthetic(n=120, pos=20, seed=1)
        X = cal.TfidfVectorizer().fit_transform(text).tocsr()
        start = df["bm25_score"].to_numpy()
        a = cal.simulate(X, y, start, 10, np.random.default_rng(0))
        t = 40  # flip every label not screened in the first t picks
        y2 = y.copy()
        y2[a[t:]] = 1 - y2[a[t:]]
        b = cal.simulate(X, y2, start, 10, np.random.default_rng(0))
        np.testing.assert_array_equal(a[:t + 10], b[:t + 10])  # batch t+1 chosen before seeing them
        self.assertEqual(sorted(a), list(range(len(y))))


_k = importlib.util.spec_from_file_location("c07", SRC / "07c_sigir_contrasts.py")
c07 = importlib.util.module_from_spec(_k)
_k.loader.exec_module(c07)


class Stats(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(c07.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_two_sided_symmetric(self):
        d = np.array([-1.0, 1.0, 2.0, 3.0])
        self.assertEqual(c07.two_sided(d), c07.two_sided(-d))


if __name__ == "__main__":
    unittest.main()
