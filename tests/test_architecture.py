"""Numerical regression checks for the promoted components and saved ensemble."""

import hashlib
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

from bigfive.corpus import TRAITS, assign_folds, read_authors, normalize, result_flags
from bigfive.features import COLUMNS, GROUPS, manual_features
from bigfive.models import fit_final_ridge, convex_weights, fuse_predictions, metrics
from bigfive.pipeline import fit_tfidf, fit_manual, predict, load, predict_features, ensemble

ROOT = Path(__file__).resolve().parents[1]


class ArchitectureTests(unittest.TestCase):
    def test_core_imports_without_historical_packages(self):
        subprocess.run([sys.executable, '-c',
                        "import bigfive.pipeline, sys; "
                        "assert not any(k.split('.')[0] in ('baselines', 'features', 'preprocessing', 'experiments') for k in sys.modules)"],
                       cwd=ROOT, check=True, capture_output=True, text=True)

    def test_author_masks_and_folds_match_saved_protocol(self):
        authors = read_authors(ROOT / 'data/authors_train.csv', 'train')
        folds = pd.read_csv(ROOT / 'data/features_v3/tfidf_full/folds.csv')
        self.assertEqual([a['username'] for a in authors], folds.username.tolist())
        np.testing.assert_array_equal(assign_folds(len(authors)), folds.fold)
        y = np.asarray([a['labels'] for a in authors])
        np.testing.assert_array_equal(y, np.load(ROOT / 'data/features_v3/tfidf_full/targets_train.npy'))
        self.assertEqual(int(np.isnan(y).sum()), 36)

    def test_extractor_is_original_and_empty_rows_and_rates_are_preserved(self):
        original = ROOT / 'experiments/scripts/features/estilo.py'
        promoted = ROOT / 'bigfive/_estilo.py'
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        self.assertEqual(digest, '35ced6d72ceef4dc8af2b583ce7d9046f0e7e2db34906560d9857cb356d33880')
        self.assertEqual(promoted.read_bytes(), original.read_bytes())
        X = manual_features([[], ['happy sad'], ['happy sad', 'happy sad']])
        self.assertEqual(X.shape, (3, 85))
        np.testing.assert_array_equal(X[0], np.zeros(85))
        ids = [COLUMNS.index(c) for c in GROUPS['lexical66']]
        np.testing.assert_array_equal(X[1, ids], X[2, ids])
        self.assertEqual(X[1, COLUMNS.index('a_posemo')], .5)
        self.assertAlmostEqual(X[2, COLUMNS.index('logcnt')], np.log1p(2))

    def test_text_rules_keep_style_and_mbti_and_exclude_bigfive_results(self):
        text, urls, users = normalize('I LOVE this! https://example.org/a. u/alice')
        self.assertEqual(text, 'I LOVE this! <URL>. <USER>')
        self.assertEqual((urls, users), (1, 1))
        self.assertFalse(result_flags('My MBTI results say INFP; I like personality tests.'))
        self.assertTrue(result_flags('My Big Five results: O:20 C:40 E:60 A:80 N:10'))

    def test_masked_ridge_matches_sklearn_and_keeps_zero_labels(self):
        rng = np.random.default_rng(1288)
        X = sparse.csr_matrix(rng.normal(size=(24, 9)))
        V = sparse.vstack([X[:4], sparse.csr_matrix((1, 9))], format='csr')
        y = rng.uniform(0, 100, (24, 5)); y[0, 0] = 0; y[1, 1] = np.nan
        alphas = np.asarray([.1, 1., 10., 2., 3.])
        _, predictions = fit_final_ridge(X, V, y, alphas)
        for j in range(5):
            observed = np.isfinite(y[:, j])
            reference = Ridge(alpha=alphas[j], solver='svd').fit(X[observed].toarray(), y[observed, j])
            np.testing.assert_allclose(predictions[:4, j], np.clip(reference.predict(V[:4].toarray()), 0, 100), atol=1e-8)
        np.testing.assert_allclose(predictions[-1], np.nanmean(y, axis=0))

    def test_component_training_prediction_and_fusion_contract(self):
        posts = [['happy music'], ['sad work'], ['angry school'], ['great friend'],
                 ['nice family'], ['tired game'], ['plan routine'], ['love science']]
        y = np.random.default_rng(42).uniform(0, 100, (8, 5)); y[0, 0] = 0; y[2, 1] = np.nan
        lexical = fit_tfidf(posts, y, np.ones(5), min_df=1, max_features=100)
        manual = fit_manual(posts, y, [{'iterations': 4, 'depth': 2}] * 5, group='writing19')
        heldout = [[], ['novelheldouttoken!!']]
        self.assertNotIn('novelheldouttoken', lexical['vectorizers']['words'].vocabulary_)
        left, right = predict(lexical, heldout), predict(manual, heldout)
        np.testing.assert_allclose(left[0], np.nanmean(y, axis=0))
        np.testing.assert_allclose(right[0], np.nanmean(y, axis=0))
        combined = predict(ensemble(lexical, manual, np.full(5, .25)), heldout)
        np.testing.assert_allclose(combined, .75 * left + .25 * right)
        self.assertEqual(predict(lexical, []).shape, (0, 5))

    def test_fusion_calibration_and_common_metrics(self):
        rng = np.random.default_rng(9)
        left, right = rng.uniform(0, 100, (15, 5)), rng.uniform(0, 100, (15, 5))
        expected = np.asarray([0, .2, .5, .8, 1])
        y = fuse_predictions(left, right, expected); y[1, 1] = np.nan
        weights = convex_weights(y, left, right)
        np.testing.assert_allclose(weights, expected, atol=1e-14)
        scores = metrics(y, fuse_predictions(left, right, weights))
        self.assertLess(scores['RMSE_global'], 1e-12)
        self.assertEqual(list(scores['por_rasgo']), TRAITS)

    def test_saved_ensemble_reproduces_all_test_predictions(self):
        results = ROOT / 'experiments/results/v3/late_fusion_tfidf_estilo'
        features = ROOT / 'data/features_v3'
        if not (results / 'modelo.joblib').exists():
            self.skipTest('Saved model not available locally')
        model = load(results / 'modelo.joblib')
        views = {k: sparse.load_npz(features / 'tfidf_full' / k / 'X_test.npz') for k in ('words', 'chars')}
        manual = np.load(features / 'estilo/X_original_test.npy')
        empty = pd.read_csv(features / 'estilo/rows_test.csv').clean_posts.to_numpy() == 0
        actual = predict_features(model, views, manual, empty)
        np.testing.assert_allclose(actual, np.load(results / 'pred_test.npy'), rtol=0, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
