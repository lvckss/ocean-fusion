"""Exact reference order and fit isolation for stateless TFIDF count reuse."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.research.auxiliary import DocumentView
from experiments.research.jobs.count_documents import CountDocumentView
from experiments.research.protocol import ProtocolViolation


class CountDocumentTests(unittest.TestCase):
    def assert_reference(self, docs, kind, fit, valid, directory):
        raw = CountDocumentView(docs, kind, directory)
        reference = DocumentView(docs, kind)
        A, B, proof = raw.fold_features(fit, valid)
        X, Y, expected = reference.fold_features(fit, valid)
        self.assertEqual(raw.signature, reference.signature)
        self.assertEqual(proof, expected)
        np.testing.assert_array_equal(A.indptr, X.indptr)
        np.testing.assert_array_equal(A.indices, X.indices)
        np.testing.assert_array_equal(A.data, X.data)
        np.testing.assert_array_equal((A @ A.T).toarray(), (X @ X.T).toarray())
        np.testing.assert_array_equal((B @ A.T).toarray(), (Y @ X.T).toarray())
        return A, B, proof

    def test_exact_arbitrary_training_order_and_empty_author(self):
        docs = ['heldout-only leading tokens'] + [
            ' '.join(np.random.default_rng(i).permutation(['apples', 'bananas', 'oranges', 'melon', 'pear']))
            for i in range(10)] + ['']
        fit = np.array([8, 2, 5, 1, 7, 4, 11]); valid = np.array([0, 3, 6, 9, 10])
        with tempfile.TemporaryDirectory() as d:
            for kind in ('words', 'chars'):
                self.assert_reference(docs, kind, fit, valid, Path(d) / kind)

    def test_heldout_text_cannot_change_training_transform_or_order(self):
        docs = ['outside vocabulary'] + ['alpha beta gamma delta'] * 8 + ['']
        changed = docs.copy(); changed[0] = 'a wholly different validation vocabulary' * 20
        fit = np.arange(1, 9); valid = np.array([0, 9])
        with tempfile.TemporaryDirectory() as d:
            for kind in ('words', 'chars'):
                A, _, p = self.assert_reference(docs, kind, fit, valid, Path(d) / kind / 'one')
                B, _, q = self.assert_reference(changed, kind, fit, valid, Path(d) / kind / 'two')
                np.testing.assert_array_equal(A.indices, B.indices)
                np.testing.assert_array_equal(A.data, B.data)
                self.assertEqual(p, q)

    def test_changed_source_or_position_file_cannot_reuse_cache(self):
        docs = ['alpha beta gamma'] * 5
        with tempfile.TemporaryDirectory() as d:
            path = Path(d); CountDocumentView(docs, 'words', path)
            with self.assertRaises(ProtocolViolation):
                CountDocumentView(docs + ['different'], 'words', path)
            positions = np.load(path / 'first_positions.npy'); positions[0] += 1
            np.save(path / 'first_positions.npy', positions)
            with self.assertRaises(ProtocolViolation):
                CountDocumentView(docs, 'words', path)

    def test_exact_200000_feature_cap_with_frequency_ties(self):
        text = ' '.join('term' + str(i) for i in range(100005))
        docs = ['validation only'] + [text] * 4 + ['']
        with tempfile.TemporaryDirectory() as d:
            A, _, _ = self.assert_reference(docs, 'words', np.arange(1, 5), np.array([0, 5]), Path(d))
            self.assertEqual(A.shape[1], 200000)


if __name__ == '__main__':
    unittest.main()
