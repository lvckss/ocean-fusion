from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import KFold

from baselines.late_fusion import (convex_weights, fuse_predictions, calibration_oof,
                                   outer_fusion, inner_grid, base_grams)
from baselines.lexical import raw_count_vectorizer
from baselines.common import SEMILLA


class LateFusionTest(unittest.TestCase):
    def test_convex_weights_recover_mixture_ignore_missing_labels_and_keep_zero_targets(self):
        rng = np.random.default_rng(42)
        left = rng.uniform(0, 100, size=(30, 5))
        right = rng.uniform(0, 100, size=(30, 5))
        expected = np.array([0, 0.25, 0.5, 0.75, 1])
        y = fuse_predictions(left, right, expected)
        y[::3, 1] = np.nan
        np.testing.assert_allclose(convex_weights(y, left, right), expected, atol=1e-14)
        y_zero = np.zeros_like(y)
        np.testing.assert_array_equal(convex_weights(y_zero, np.zeros_like(y), np.ones_like(y)), np.zeros(5))
        np.testing.assert_array_equal(convex_weights(y_zero, left, left), np.zeros(5))

    @staticmethod
    def toy_bases(directory):
        rng = np.random.default_rng(12)
        E = rng.normal(size=(27, 8))
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        texts = [f'word{i} quiet reading friend {i % 3} planning' for i in range(len(E))]
        counts = {'words': raw_count_vectorizer().fit_transform(texts)}
        left = {'kind': 'lexical', 'counts': counts, 'weights': {'words': 1.0},
                'contexts': {'words': {'fixture': 1}}, 'min_df': 1, 'max_features': 50,
                'cache_dir': Path(directory) / 'grams', 'cv_cache': Path(directory) / 'cv_left'}
        right = {'kind': 'roberta', 'encoder': {'K_train': E @ E.T, 'empty_train': np.zeros(len(E), bool),
                                               'manifest_source': {'fixture': 'frozen_encoder'}},
                 'cv_cache': Path(directory) / 'cv_right'}
        y = rng.uniform(5, 95, size=(len(E), 5))
        y[0, 0] = np.nan
        return [left, right], y

    def test_meta_holdout_label_cannot_affect_its_base_prediction_or_alpha(self):
        with tempfile.TemporaryDirectory() as tmp:
            bases, y = self.toy_bases(tmp)
            indices = np.arange(21)
            seed = 41
            alphas = np.array([0.1, 10.0])
            before, folds, tuning_before = calibration_oof(bases, y, indices, seed, alphas)
            changed = y.copy()
            heldout = indices[folds == 0]
            changed[heldout] = 100 - changed[heldout]
            after, _, tuning_after = calibration_oof(bases, changed, indices, seed, alphas)
            np.testing.assert_array_equal(before[folds == 0], after[folds == 0])
            self.assertEqual(tuning_before[:2], tuning_after[:2])

    def test_outer_labels_never_influence_weights_alphas_or_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            bases, y = self.toy_bases(tmp)
            fit, valid = np.arange(21), np.arange(21, 27)
            alphas = np.array([0.1, 10.0])
            with patch('baselines.late_fusion.inner_grid', wraps=inner_grid) as tune:
                before = outer_fusion(bases, y, fit, valid, fold=0, alphas=alphas)
            expected_fit = [fit[a] for a, _ in KFold(n_splits=3, shuffle=True,
                                                     random_state=SEMILLA + 1).split(fit)]
            for fold in range(3):
                for base in range(2):
                    np.testing.assert_array_equal(tune.call_args_list[fold * 2 + base].args[2], expected_fit[fold])
            changed = y.copy()
            changed[valid] = 100 - changed[valid]
            with patch('baselines.late_fusion.base_grams', wraps=base_grams) as grams:
                after = outer_fusion(bases, changed, fit, valid, fold=0, alphas=alphas)
            for call in grams.call_args_list:
                self.assertTrue(set(call.args[1]).issubset(set(fit)))
                self.assertTrue(set(call.args[1]).isdisjoint(set(call.args[2])))
            np.testing.assert_array_equal(before['weights'], after['weights'])
            np.testing.assert_array_equal(before['predictions'], after['predictions'])
            self.assertEqual(before['selected'], after['selected'])


if __name__ == '__main__':
    unittest.main()
