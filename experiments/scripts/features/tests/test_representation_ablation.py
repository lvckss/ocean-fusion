import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from features.representation_stats import mean_std_features
from features.post_context import (assemble_units, prepare_units, extract_contexts,
                                   prepare_author_features)


class RepresentationAblationTest(unittest.TestCase):
    def test_population_std_singletons_empty_authors_and_joint_normalization(self):
        vectors = np.array([[1., 2.], [3., 4.], [5., 7.]], dtype=np.float32)
        result, means, std = mean_std_features(vectors, np.array([0, 0, 1]), 3)
        np.testing.assert_array_equal(means, [[2, 3], [5, 7], [0, 0]])
        np.testing.assert_array_equal(std, [[1, 1], [0, 0], [0, 0]])
        expected = np.array([[2., 3., 1., 1.], [5., 7., 0., 0.], [0., 0., 0., 0.]])
        expected /= np.maximum(np.linalg.norm(expected, axis=1, keepdims=True), 1)
        np.testing.assert_allclose(result, expected, atol=1e-7)
        with self.assertRaises(ValueError):
            mean_std_features(np.array([[np.nan, 0]]), np.array([0]), 1)

    def test_contexts_retain_every_content_token_and_long_post_tail_without_cross_author_mix(self):
        posts = [np.arange(10, 32, dtype=np.int32), np.array([60, 61]), np.array([70, 71, 72])]
        rows = np.array([0, 0, 1])
        for mode in ('independent', 'packed'):
            units, authors, segments, counts = assemble_units(posts, rows, 2, mode, 0, 2, [0, 1, 2], max_tokens=8)
            recovered = [[] for _ in posts]
            for unit, post, begin, end, count in segments:
                values = [int(t) for t in units[unit][begin:end] if t not in (0, 1, 2)]
                self.assertEqual(len(values), count)
                self.assertEqual(authors[unit], rows[post])
                recovered[post].extend(values)
            for actual, expected in zip(recovered, posts):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(int(counts.sum()), sum(map(len, posts)))
            self.assertTrue(all(len(u) <= 8 for u in units))

    def test_segment_pooling_recovers_identical_posts_for_context_independent_encoder(self):
        class FakeEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))
                self.config = SimpleNamespace(hidden_size=2)

            def forward(self, input_ids, attention_mask):
                values = input_ids.float()
                return SimpleNamespace(last_hidden_state=torch.stack([values, values**2], dim=-1))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); selection = root / 'selection'; selection.mkdir()
            posts = [np.arange(10, 710, dtype=np.int32), np.array([20, 21, 22], np.int32), np.array([77], np.int32)]
            np.save(selection / 'tokens.npy', np.concatenate(posts))
            np.save(selection / 'offsets.npy', np.r_[0, np.cumsum([len(p) for p in posts])])
            np.save(selection / 'post_author_rows.npy', np.array([0, 0, 1], np.int32))
            np.save(selection / 'content_counts.npy', np.array([len(p) for p in posts]))
            manifest = {'signature': {'sources': [{'fixture': 1}], 'model': {'fixture': 'model'}, 'max_posts': 64},
                        'authors': 3, 'n_train': 2, 'n_test': 1, 'selected_posts': 3,
                        'content_tokens': 704, 'bos': 0, 'eos': 2, 'pad': 1, 'special_ids': [0, 1, 2]}
            (selection / 'manifest.json').write_text(json.dumps(manifest))
            with (selection / 'authors.csv').open('w', newline='') as f:
                writer = csv.writer(f); writer.writerow(['author_row', 'username', 'split'])
                writer.writerows([[0, 'Alice', 'train'], [1, 'Bob', 'train'], [2, 'Empty', 'test']])
            identities = []
            for mode in ('independent', 'packed'):
                units = root / f'{mode}_units'; encoded = root / f'{mode}_embeddings'
                unit_manifest = prepare_units(selection, units, mode)
                identities.append(unit_manifest['content_identity_sha256'])
                extract_contexts(selection, units, encoded, FakeEncoder(), 'cpu', {'fixture': 'model'}, batch_size=2)
                expected = np.asarray([[p.astype(float).mean(), (p.astype(float)**2).mean()] for p in posts], dtype=np.float32)
                np.testing.assert_array_equal(np.load(encoded / 'E_posts.npy'), expected)
                prepare_author_features(selection, encoded, units, root / mode, 'uniform_posts')
            self.assertEqual(*identities)
            np.testing.assert_array_equal(np.load(root / 'independent/E_train.npy'), np.load(root / 'packed/E_train.npy'))
            prepare_author_features(selection, root / 'packed_embeddings', root / 'packed_units', root / 'blocks', 'uniform_blocks')
            self.assertFalse(np.array_equal(np.load(root / 'blocks/E_train.npy')[0], np.load(root / 'packed/E_train.npy')[0]))
            np.testing.assert_array_equal(np.load(root / 'blocks/E_test.npy'), np.zeros((1, 2)))


if __name__ == '__main__':
    unittest.main()
