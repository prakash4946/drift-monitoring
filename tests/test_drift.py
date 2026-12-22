
import unittest
import numpy as np

from src.data import make_reference, make_window
from src.drift import (alert_level, evaluate_detector, feature_report,
                       ks_pvalue, ks_statistic,
                       population_stability_index, window_alerts)


class TestPSI(unittest.TestCase):
    def test_identical_distributions_near_zero(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, 5000)
        self.assertLess(population_stability_index(x, x.copy()), 1e-9)

    def test_shifted_distribution_large_psi(self):
        rng = np.random.default_rng(0)
        psi = population_stability_index(rng.normal(0, 1, 5000),
                                         rng.normal(1.5, 1, 5000))
        self.assertGreater(psi, 0.25)

    def test_constant_feature_returns_zero(self):
        self.assertEqual(population_stability_index(np.ones(100), np.ones(50)), 0.0)


class TestKS(unittest.TestCase):
    def test_identical_samples_zero(self):
        x = np.arange(100.0)
        self.assertEqual(ks_statistic(x, x.copy()), 0.0)

    def test_disjoint_samples_one(self):
        self.assertEqual(ks_statistic(np.arange(50.0), np.arange(100.0, 150.0)), 1.0)

    def test_pvalue_extremes(self):
        self.assertEqual(ks_pvalue(0.0, 100, 100), 1.0)
        self.assertLess(ks_pvalue(0.9, 500, 500), 1e-6)


class TestPolicy(unittest.TestCase):
    def test_alert_bands(self):
        self.assertEqual(alert_level(0.05), "stable")
        self.assertEqual(alert_level(0.15), "warning")
        self.assertEqual(alert_level(0.30), "alert")

    def test_clean_window_no_alert_drifted_alerts(self):
        ref = make_reference(4000, seed=7)
        self.assertFalse(window_alerts(ref, make_window(600, seed=998, drift=0.0)))
        self.assertTrue(window_alerts(ref, make_window(600, seed=999, drift=0.85)))

    def test_report_shape_and_evaluation_keys(self):
        ref = make_reference(2000, seed=1)
        report = feature_report(ref, make_window(500, seed=2, drift=0.5))
        self.assertEqual(len(report), 4)
        ev = evaluate_detector(ref, [(make_window(500, seed=3, drift=0.9), True, 0.9),
                                     (make_window(500, seed=4, drift=0.0), False, 0.0)])
        self.assertEqual(ev["true_positives"] + ev["false_negatives"], 1)
        self.assertIn("precision", ev)


class TestInputValidation(unittest.TestCase):
    def test_psi_rejects_empty_non_finite_and_unbounded_bins(self):
        x = np.random.default_rng(0).normal(0, 1, 100)
        for args in (([], x), (x, [np.nan] * 10), ([np.inf] * 10, x)):
            with self.assertRaises(ValueError):
                population_stability_index(*args)
        with self.assertRaisesRegex(ValueError, "bins"):
            population_stability_index(x, x, bins=10**9)
        with self.assertRaisesRegex(ValueError, "eps"):
            population_stability_index(x, x, eps=0)

    def test_ks_rejects_empty_and_bad_pvalue_inputs(self):
        with self.assertRaises(ValueError):
            ks_statistic([], [1.0])
        with self.assertRaises(ValueError):
            ks_statistic([np.nan], [1.0])
        with self.assertRaises(ValueError):
            ks_pvalue(0.5, 0, 10)
        with self.assertRaises(ValueError):
            ks_pvalue(2.0, 10, 10)

    def test_report_rejects_missing_feature_and_data_bounds(self):
        ref = make_reference(100, seed=1)
        with self.assertRaisesRegex(ValueError, "missing"):
            feature_report(ref, ref.drop(columns=["age"]))
        with self.assertRaises(ValueError):
            make_window(0)
        with self.assertRaises(ValueError):
            make_reference(10**9)


if __name__ == "__main__":
    unittest.main()
