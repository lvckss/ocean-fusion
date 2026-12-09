import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from features.block_budgets import nested_block_masks, prepare_budget_features
from features.roberta import AuthorBlocks, aggregate_blocks
from features.tfidf import fingerprint


class BlockBudgetTest(unittest.TestCase):
    def test_nested_cached_subsets_match_direct_sampling_over_complete_histories(self):
        names = ['Álice', 'Bob', 'Empty']

        def pack(budget):
            packer = AuthorBlocks(names, 0, 2, [0, 1, 2], max_tokens=8, max_blocks=budget, seed=42)
            for i in range(300):
                packer.add_post(names[0], [10 + i, 400 + i, 800 + i])
            packer.add_post(names[1], [70, 71, 72])
            return packer.finish()

        cached = pack(64)
        rows, numbers = [], []
        for row, name in enumerate(names):
            for number, _ in cached[name]:
                rows.append(row)
                numbers.append(number)
        rows, numbers = np.asarray(rows), np.asarray(numbers)
        masks, _, _ = nested_block_masks(names, rows, numbers, (8, 16, 32, 64), 42)
        for budget, mask in masks.items():
            expected = pack(budget)
            for row, name in enumerate(names):
                actual = numbers[mask & (rows == row)]
                np.testing.assert_array_equal(actual, [number for number, _ in expected[name]])
        for lower, upper in ((8, 16), (16, 32), (32, 64)):
            self.assertTrue(np.all(~masks[lower] | masks[upper]))
        self.assertTrue(masks[64].all())
        self.assertFalse(np.array_equal(np.flatnonzero(masks[8])[:8], np.arange(8)))

    def test_persisted_features_keep_pooling_identity_and_reject_unavailable_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            vectors = np.array([[1., 0.], [0., 4.], [2., 3.], [5., 1.], [3., 4.]], dtype=np.float32)
            rows, numbers = np.array([0, 0, 0, 0, 1]), np.array([1, 7, 9, 12, 3])
            for name, value in (('E_blocks', vectors), ('author_rows', rows), ('block_numbers', numbers),
                                ('lengths', np.full(5, 8, dtype=np.int16))):
                np.save(source / f'{name}.npy', value)
            original = aggregate_blocks(vectors, rows, 3)
            np.save(source / 'E_train.npy', original[:2])
            np.save(source / 'E_test.npy', original[2:])
            for split, authors in (('train', [('Alice', 4), ('Bob', 1)]), ('test', [('Empty', 0)])):
                with (source / f'rows_{split}.csv').open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['username', 'selected_blocks'])
                    writer.writerows(authors)
            manifest = {'complete': True, 'signature': {'max_blocks': 4, 'seed': 42},
                        'authors': 3, 'n_train': 2, 'n_test': 1,
                        'block_embeddings': {'shape': [5, 2], 'hashes': {
                            name: fingerprint(source / name)['sha256'] for name in
                            ('E_blocks.npy', 'author_rows.npy', 'block_numbers.npy', 'lengths.npy')}}}
            (source / 'manifest.json').write_text(json.dumps(manifest))
            output = root / 'budgets'
            result = prepare_budget_features(source, output, (1, 2, 4))
            np.testing.assert_array_equal(np.load(output / 'k_04/E_train.npy'), original[:2])
            np.testing.assert_array_equal(np.load(output / 'k_04/E_test.npy'), original[2:])
            self.assertTrue(result['nested_masks_verified'])
            self.assertEqual(result['coverage'][0]['bloques_seleccionados'], 2)
            self.assertEqual(result['coverage'][1]['sin_bloques'], 1)
            self.assertEqual(prepare_budget_features(source, output, (1, 2, 4)), result)
            with self.assertRaisesRegex(ValueError, 'exceeds the cached sample'):
                prepare_budget_features(source, root / 'larger', (8,))


if __name__ == '__main__':
    unittest.main()
