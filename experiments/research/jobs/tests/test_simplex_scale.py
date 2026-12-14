"""Scalable fusion must keep the original objective, masks and weak branches."""
from unittest import TestCase
from unittest.mock import patch
import runpy
import numpy as np
from bigfive._simplex_large import simplex_least_squares_large
from bigfive.fusion import simplex_least_squares, fit_convex_fusion, predict_convex_fusion
from experiments.research.protocol import ROOT


class ScalableSimplexTests(TestCase):
    def test_public_dispatch_keeps_small_historical_results_bit_exact(self):
        old = runpy.run_path(str(ROOT / 'docs/autonomy/research/revisions/20261210_compute_budget_v4/large_ensemble_solver/before/bigfive/fusion.py'))
        rng = np.random.default_rng(128)
        for n in (2, 4, 8):
            A = rng.normal(size=(90, n)) / 10; b = rng.normal(size=90) / 10
            Q, c = A.T @ A / len(A), A.T @ b / len(A)
            expected, _ = old['simplex_least_squares'](Q, c)
            actual, _ = simplex_least_squares(Q, c)
            np.testing.assert_array_equal(actual, expected)

    def test_public_fusion_accepts_large_pool_and_reports_actual_solver(self):
        rng = np.random.default_rng(173)
        X = rng.uniform(0, 100, size=(100, 14, 5))
        y = .4 * X[:, 0] + .6 * X[:, -1]; y[::9, 2] = np.nan
        for mode in ('global', 'trait'):
            fit = fit_convex_fusion(y, X, mode)
            self.assertIn('SLSQP', fit['solver'])
            self.assertEqual(fit['weights'].shape, (5, 14))
            np.testing.assert_allclose(predict_convex_fusion(fit, X),
                .4 * X[:, 0] + .6 * X[:, -1], atol=1e-5, rtol=0)

    def test_matches_small_exact_reference_including_collinear_branches(self):
        rng = np.random.default_rng(815)
        for n in (2, 4, 8):
            for duplicate in (False, True):
                A = rng.normal(size=(90, n)) / 10
                if duplicate:
                    A[:, -1] = A[:, 0]
                b = rng.normal(size=90) / 10
                Q, c = A.T @ A / len(A), A.T @ b / len(A)
                reference, _ = simplex_least_squares(Q, c)
                actual, evidence = simplex_least_squares_large(Q, c)
                np.testing.assert_allclose(A @ actual, A @ reference, atol=1e-7, rtol=0)
                self.assertLessEqual(evidence['kkt_violation'], 1e-7)

    def test_large_ensemble_recovers_complementary_weak_branches(self):
        rng = np.random.default_rng(619)
        for n in (12, 40, 100):
            A = rng.normal(size=(300, n)) / 10
            weights = np.zeros(n); weights[[0, n//3, n//2, n-1]] = [.2, .3, .15, .35]
            b = A @ weights
            fitted, _ = simplex_least_squares_large(A.T @ A / len(A), A.T @ b / len(A))
            np.testing.assert_allclose(A @ fitted, b, atol=1e-7, rtol=0)
            self.assertEqual(len(fitted), n)
            self.assertTrue((fitted >= 0).all())
            self.assertAlmostEqual(fitted.sum(), 1.)

    def test_masks_zero_targets_duplicates_and_no_observed_trait_pruning(self):
        rng = np.random.default_rng(237)
        X = rng.uniform(0, 100, size=(100, 14, 5)); X[:, -1] = X[:, 2]
        y = .2 * X[:, 0] + .3 * X[:, 3] + .5 * X[:, 7]
        y[::7, 0] = np.nan; y[::11, 3] = np.nan; y[2, 1] = 0
        with patch('bigfive.fusion.simplex_least_squares', simplex_least_squares_large):
            for mode in ('global', 'trait'):
                fit = fit_convex_fusion(y, X, mode)
                self.assertEqual(fit['observed_labels'], np.isfinite(y).sum(0).tolist())
                self.assertEqual(fit['weights'].shape, (5, 14))
                self.assertTrue(np.isfinite(predict_convex_fusion(fit, X)).all())
                for evidence in fit['diagnostics']:
                    self.assertLessEqual(evidence['kkt_violation'], 1e-7)
