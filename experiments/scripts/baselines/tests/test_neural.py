import tempfile
import unittest

import numpy as np
from scipy import sparse

from baselines.lexical import (raw_count_vectorizer, fold_tfidf, gram_matrices,
                               combine_feature_blocks, ridge_grid)
from baselines.neural import fusion_grams


class FrozenFusionTest(unittest.TestCase):
    def test_frozen_dense_embeddings_and_lexical_fusion_equal_explicit_features(self):
        texts = ['I enjoy quiet reading', 'Friends are fun!!!', 'I prefer planning.',
                 'I read new ideas', 'Quiet friends', '']
        counts = {kind: raw_count_vectorizer(kind).fit_transform(texts) for kind in ('words', 'chars')}
        rng = np.random.default_rng(42)
        E = rng.normal(size=(6, 4))
        E[4:] = 0
        E[:4] /= np.linalg.norm(E[:4], axis=1, keepdims=True)
        encoder = {'train': E, 'K_train': E @ E.T, 'empty_train': np.count_nonzero(E, axis=1) == 0}
        fit, validation = np.array([0, 1, 2, 3]), np.array([4, 5])
        weights = {'roberta': 0.5, 'words': 0.25, 'chars': 0.25}
        blocks = [fold_tfidf(counts[k], fit, validation, min_df=1, max_features=100) for k in counts]
        X = combine_feature_blocks([sparse.csr_matrix(E[fit]), *[b[0] for b in blocks]],
                                   list(weights.values()))
        V = combine_feature_blocks([sparse.csr_matrix(E[validation]), *[b[1] for b in blocks]],
                                   list(weights.values()))
        K_expected, V_expected = gram_matrices(X, V)
        with tempfile.TemporaryDirectory() as tmp:
            K, Kv, empty, features, _ = fusion_grams(
                encoder, counts, fit, validation, weights,
                {k: {'fixture': k} for k in counts}, tmp, min_df=1, max_features=100)
        np.testing.assert_allclose(K, K_expected, atol=1e-12)
        np.testing.assert_allclose(Kv, V_expected, atol=1e-12)
        np.testing.assert_array_equal(empty, V.getnnz(axis=1) == 0)
        self.assertFalse(empty[0])  # Lexical evidence survives an empty neural vector.
        self.assertTrue(empty[1])
        self.assertEqual(sum(features.values()), X.shape[1])
        y = 30 + np.arange(20).reshape(4, 5).astype(float)
        y[0, 1] = np.nan
        p, _ = ridge_grid(K, Kv, y, empty, [0.01, 1.0])
        reference, _ = ridge_grid(K_expected, V_expected, y, V.getnnz(axis=1) == 0, [0.01, 1.0])
        np.testing.assert_allclose(p, reference, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
