import unittest

import numpy as np

from baselines.representation_diagnostics import correlation, residual_table


class ResidualDiagnosticsTest(unittest.TestCase):
    def test_correlations_use_observed_external_errors_keep_zero_and_honor_population_mask(self):
        y = np.arange(30, dtype=float).reshape(6, 5)
        y[1, 0] = np.nan
        a = np.ones_like(y) * 5
        b = np.ones_like(y) * 10
        table = residual_table(y, a, b)
        self.assertEqual(table.iloc[0]['n_observados'], 5)
        self.assertAlmostEqual(table.iloc[0]['pearson_residuos'], 1.0)
        expected = np.sqrt(np.mean((y[np.isfinite(y[:, 0]), 0] - 5)**2))
        self.assertAlmostEqual(table.iloc[0]['RMSE_roberta'], expected)
        subset = residual_table(y, a, b, np.array([True, False, True, True, False, False]))
        self.assertTrue((subset['n_observados'] == 3).all())
        self.assertTrue(np.isnan(correlation(np.ones(4), np.arange(4))))


if __name__ == '__main__':
    unittest.main()
