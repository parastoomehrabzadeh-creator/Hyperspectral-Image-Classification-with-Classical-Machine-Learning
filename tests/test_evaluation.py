"""Tests for splitting and metrics in hsi_classification (synthetic data only).

Run with:  python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hsi_classification as hc  # noqa: E402
from test_hsi_reader import write_dat  # noqa: E402


class SplitTest(unittest.TestCase):
    def test_leave_one_image_out_has_no_shared_image(self):
        groups = np.array(["a"] * 5 + ["b"] * 3 + ["c"] * 4)
        splits = hc.leave_one_image_out(groups)
        self.assertEqual([s[0] for s in splits], ["a", "b", "c"])
        for image, train_idx, test_idx in splits:
            self.assertTrue(np.all(groups[test_idx] == image))
            self.assertFalse(np.any(groups[train_idx] == image))
            self.assertEqual(train_idx.size + test_idx.size, groups.size)

    def test_needs_two_images(self):
        with self.assertRaises(ValueError):
            hc.leave_one_image_out(np.array(["a", "a"]))

    def test_overlap_guard_detects_leak(self):
        groups = np.array(["a", "a", "b", "b"])
        with self.assertRaises(RuntimeError):
            hc.assert_no_group_overlap(groups, np.array([0, 2]), np.array([1, 3]))
        hc.assert_no_group_overlap(groups, np.array([0, 1]), np.array([2, 3]))


class MetricTest(unittest.TestCase):
    def test_metrics_match_hand_computation(self):
        # positive (target) label is 0
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 0, 0, 1, 1, 1, 1])
        score = np.array([.9, .8, .7, .2, .6, .5, .1, .1, .1, .1])
        m = hc.evaluate_predictions(y_true, y_pred, score, positive_label=0, negative_label=1)
        self.assertEqual((m["TP"], m["FP"], m["FN"], m["TN"]), (3, 2, 1, 4))
        self.assertAlmostEqual(m["Precision"], 3 / 5)
        self.assertAlmostEqual(m["Sensitivity"], 3 / 4)
        self.assertAlmostEqual(m["Specificity"], 4 / 6)
        self.assertAlmostEqual(m["F1"], 2 * 3 / (2 * 3 + 2 + 1))
        self.assertAlmostEqual(m["Balanced_Accuracy"], (3 / 4 + 4 / 6) / 2)
        self.assertAlmostEqual(m["Accuracy"], 7 / 10)
        # ranking: positives at 0.9,0.8,0.7 then negatives 0.6,0.5, then positive 0.2
        self.assertAlmostEqual(m["PR_AUC"], (1 + 1 + 1 + 4 / 6) / 4)

    def test_always_background_baseline(self):
        y = np.array([0] * 4 + [1] * 96)
        X = np.zeros((100, 2))
        model = hc.build_models()[hc.BASELINE_NAME].fit(X, y)
        pred = model.predict(X)
        m = hc.evaluate_predictions(y, pred, hc.score_for_label(model, X, 0))
        self.assertEqual((m["TP"], m["FP"], m["FN"], m["TN"]), (0, 0, 4, 96))
        self.assertTrue(np.isnan(m["Precision"]))
        self.assertEqual(m["F1"], 0.0)
        self.assertAlmostEqual(m["Accuracy"], 0.96)
        self.assertAlmostEqual(m["Balanced_Accuracy"], 0.5)
        self.assertAlmostEqual(m["PR_AUC"], 0.04)  # = prevalence for a constant score


class ConvertTest(unittest.TestCase):
    def test_convert_keeps_positions_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            n_x, n_y, n_b = 6, 4, 100  # reader keeps bands 8..99 -> 92
            rng = np.random.default_rng(0)
            write_dat(tmp / "img.dat", rng.uniform(0.1, 1.0, (n_x, n_y, n_b)))
            mask = np.zeros((n_y, n_x, 3), np.uint8)
            mask[1:3, 2:4] = 255  # 4 target pixels
            cv2.imwrite(str(tmp / "img_mask.png"), mask)

            self.assertEqual(hc.convert_dat_to_npz(tmp, tmp / "npz", hc.CubeConfig()), 1)
            ds = hc.load_npz_dataset(tmp / "npz")
            self.assertEqual(ds.X.shape, (n_x * n_y, 92))
            self.assertEqual(int((ds.y == 0).sum()), 4)
            self.assertTrue(np.all(ds.groups == "img"))
            positions, shape = ds.positions["img"]
            self.assertEqual(shape, (n_y, n_x))
            target_pos = positions[ds.y == 0]
            np.testing.assert_array_equal(np.sort(target_pos), [1 * n_x + 2, 1 * n_x + 3, 2 * n_x + 2, 2 * n_x + 3])


if __name__ == "__main__":
    unittest.main()
