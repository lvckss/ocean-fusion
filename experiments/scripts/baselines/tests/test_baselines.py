import unittest
import tempfile

import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge

from baselines.common import result_tables, rmse_by_trait
from baselines.lexical import (raw_count_vectorizer, fold_tfidf,
                               gram_matrices, ridge_grid, fit_final_ridge,
                               combine_feature_blocks, multi_view_grams)
from features.tfidf import make_vectorizer


class BaselineTest(unittest.TestCase):
    def test_metrics_ignore_missing_labels_and_average_roots(self):
        y = np.arange(30, dtype=float).reshape(6, 5)
        y[:3, 0] = np.nan
        predictions = np.full_like(y, 10.0)
        datos = {'y_train': y, 'folds_train': np.array([0, 0, 1, 1, 2, 2]),
                 'posts_train': np.array([0, 1, 1, 1, 0, 1])}
        tables = result_tables('example', datos, predictions, 0.1)
        expected = [np.sqrt(np.mean((y[np.isfinite(y[:, j]), j] - 10) ** 2)) for j in range(5)]
        actual = tables['resumen'].iloc[0]
        self.assertAlmostEqual(actual['RMSE_OOF_medio'], np.mean(expected))
        self.assertNotAlmostEqual(actual['RMSE_OOF_medio'], actual['RMSE_OOF_global'])
        self.assertEqual(tables['por_rasgo'].iloc[0]['n_observados'], 3)
        self.assertEqual(tables['por_cobertura'].iloc[2]['n_autores'], 2)

    def test_cached_counts_match_direct_tfidf_even_with_ties_and_heldout_words(self):
        documents = ["I don't like crowds apple", 'apple quiet quiet banana',
                     'banana I prefer quiet', 'validationonly banana quiet',
                     'validationonly zzzzz', 'onlyvalidationword']
        counts = raw_count_vectorizer().fit_transform(documents)
        fit, validation = np.array([0, 1, 2]), np.array([3, 4, 5])
        for min_df, max_features in ((1, 5), (2, 200), (1, 1000)):
            with self.subTest(min_df=min_df, max_features=max_features):
                X, V, _, _ = fold_tfidf(counts, fit, validation, min_df, max_features)
                direct = make_vectorizer('words', max_features, min_df)
                expected_X = direct.fit_transform([documents[i] for i in fit])
                expected_V = direct.transform([documents[i] for i in validation])
                np.testing.assert_allclose(X.toarray(), expected_X.toarray(), atol=1e-7)
                np.testing.assert_allclose(V.toarray(), expected_V.toarray(), atol=1e-7)
                self.assertNotIn('validationonly', direct.vocabulary_)

    def test_dual_ridge_matches_sklearn_with_masked_labels_and_empty_prior(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(18, 8))
        V = rng.normal(size=(5, 8))
        V[0] = 0
        y = 40 + rng.normal(size=(18, 5)) * 5
        y[0, 1] = np.nan
        y[2:4, 3] = np.nan
        alphas = np.array([0.001, 0.1, 10.0])
        K, Kv = X @ X.T, V @ X.T
        predictions, _ = ridge_grid(K, Kv, y, np.array([True, False, False, False, False]), alphas)
        for j in range(5):
            observed = np.isfinite(y[:, j])
            for a, alpha in enumerate(alphas):
                reference = Ridge(alpha=alpha, solver='cholesky').fit(X[observed], y[observed, j]).predict(V)
                reference[0] = y[observed, j].mean()
                np.testing.assert_allclose(predictions[:, j, a], np.clip(reference, 0, 100), atol=1e-8)
        selected = np.array([0.001, 0.1, 10.0, 0.1, 10.0])
        model, pred_test = fit_final_ridge(sparse.csr_matrix(X), sparse.csr_matrix(V), y, selected)
        for j, alpha in enumerate(selected):
            a = int(np.flatnonzero(alphas == alpha)[0])
            np.testing.assert_allclose(pred_test[:, j], predictions[:, j, a], atol=1e-8)

    def test_character_counts_match_direct_fit_without_heldout_ngrams(self):
        documents = ['I like LOL!!!', 'I prefer quiet...', 'LOL!!! quiet', 'ΩΩΩ unique heldout', '']
        raw = raw_count_vectorizer('chars')
        counts = raw.fit_transform(documents)
        fit, validation = np.array([0, 1, 2]), np.array([3, 4])
        for min_df, max_features in ((1, 12), (2, 200)):
            X, V, columns, transformer = fold_tfidf(counts, fit, validation, min_df, max_features)
            direct = make_vectorizer('chars', max_features, min_df)
            expected_X = direct.fit_transform([documents[i] for i in fit])
            expected_V = direct.transform([documents[i] for i in validation])
            np.testing.assert_array_equal(raw.get_feature_names_out()[columns], direct.get_feature_names_out())
            np.testing.assert_allclose(X.toarray(), expected_X.toarray(), atol=1e-7)
            np.testing.assert_allclose(V.toarray(), expected_V.toarray(), atol=1e-7)
            np.testing.assert_allclose(transformer.idf_, direct.idf_, atol=1e-7)
            self.assertFalse(any('Ω' in term for term in direct.vocabulary_))

    def test_combined_cached_kernel_equals_weighted_feature_concatenation(self):
        documents = ['I like LOL!!!', 'Quiet ideas and reading', 'I prefer quiet...',
                     'LOL!!! books', 'heldout vocabulary ΩΩΩ', '']
        counts = {kind: raw_count_vectorizer(kind).fit_transform(documents)
                  for kind in ('words', 'chars')}
        fit, validation = np.array([0, 1, 2, 3]), np.array([4, 5])
        contexts = {kind: {'test_context': kind} for kind in counts}
        weights = {'words': 0.5, 'chars': 0.5}
        blocks = [fold_tfidf(counts[kind], fit, validation, min_df=1, max_features=100)
                  for kind in counts]
        X = combine_feature_blocks([block[0] for block in blocks], list(weights.values()))
        V = combine_feature_blocks([block[1] for block in blocks], list(weights.values()))
        expected_K, expected_V = gram_matrices(X, V)
        with tempfile.TemporaryDirectory() as tmp:
            K, Kv, empty, features, hits = multi_view_grams(
                counts, fit, validation, weights, contexts, tmp, min_df=1, max_features=100)
            self.assertEqual(hits, 0)
            np.testing.assert_allclose(K, expected_K, atol=1e-12)
            np.testing.assert_allclose(Kv, expected_V, atol=1e-12)
            np.testing.assert_array_equal(empty, V.getnnz(axis=1) == 0)
            self.assertEqual(sum(features.values()), X.shape[1])
            cached = multi_view_grams(counts, fit, validation, weights, contexts,
                                      tmp, min_df=1, max_features=100)
            self.assertEqual(cached[4], 2)
            np.testing.assert_array_equal(cached[0], K)
            y = np.arange(20, dtype=float).reshape(4, 5) + 30
            alphas = np.ones(5)
            model, predictions = fit_final_ridge(X, V, y, alphas, gram=(K, Kv))
            for j in range(5):
                reference = Ridge(alpha=1, solver='cholesky').fit(X.toarray(), y[:, j]).predict(V.toarray())
                reference[empty] = y[:, j].mean()
                np.testing.assert_allclose(predictions[:, j], reference, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
