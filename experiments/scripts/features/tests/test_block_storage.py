import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from features.roberta import aggregate_blocks, extract_embeddings
from features.matched_blocks import strict_block_text


class BlockStorageTest(unittest.TestCase):
    def test_pooling_preserves_block_magnitude_and_accepts_a_shared_mask(self):
        vectors = np.array([[1., 0.], [0., 10.], [3., 4.]], dtype=np.float32)
        rows = np.array([0, 0, 1])
        pooled = aggregate_blocks(vectors, rows, 3)
        np.testing.assert_allclose(pooled[0], np.array([1., 10.]) / np.sqrt(101), atol=1e-7)
        np.testing.assert_allclose(pooled[1], [0.6, 0.8], atol=1e-7)
        np.testing.assert_array_equal(pooled[2], [0, 0])
        masked = aggregate_blocks(vectors, rows, 3, np.array([True, False, True]))
        np.testing.assert_array_equal(masked[0], [1, 0])
        np.testing.assert_array_equal(vectors[1], [0, 10])

    def test_strict_text_keeps_unicode_and_boundaries_and_rejects_partial_bytes(self):
        vocabulary = {10: b'caf\xc3', 11: b'\xa9', 12: b' next', 13: b'word'}
        self.assertEqual(strict_block_text([0, 10, 11, 2, 13, 2], vocabulary), 'café\nword')
        self.assertEqual(strict_block_text([0, 13, 12, 2], vocabulary), 'word next')
        with self.assertRaises(UnicodeDecodeError):
            strict_block_text([0, 10, 2], vocabulary)

    def test_extraction_saves_raw_block_vectors_and_resumes_a_missing_author_checkpoint(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blocks, output = root / 'blocks', root / 'embeddings'
            blocks.mkdir()
            ids = np.array([[0, 10, 20, 2], [0, 30, 40, 2], [0, 50, 60, 2]], dtype=np.int32)
            np.save(blocks / 'input_ids.npy', ids)
            np.save(blocks / 'lengths.npy', np.full(3, 4, dtype=np.int16))
            np.save(blocks / 'author_rows.npy', np.array([0, 0, 1], dtype=np.int32))
            np.save(blocks / 'block_numbers.npy', np.array([1, 8, 3], dtype=np.int32))
            with (blocks / 'authors.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['username', 'selected_blocks'])
                writer.writerows([['Alice', 2], ['Bob', 1], ['Empty', 0]])
            manifest = {'signature': {'sources': [{'fixture': 1}], 'model': {'fixture': 'model'}},
                        'n_train': 2, 'n_test': 1, 'blocks': 3, 'special_ids': [0, 1, 2],
                        'elapsed_seconds': 0.1, 'authors_without_blocks': ['Empty']}
            (blocks / 'manifest.json').write_text(json.dumps(manifest))
            model = SimpleNamespace(config=SimpleNamespace(hidden_size=2))

            def pooled(model, input_ids, lengths, special_ids, device):
                return input_ids[:, 1:3].astype(np.float32)

            with patch('features.roberta.prepare_blocks', return_value=manifest), \
                    patch('features.roberta.load_encoder', return_value=(model, 'cpu', torch.float32)), \
                    patch('features.roberta.pooled_blocks', side_effect=pooled) as inference:
                result = extract_embeddings(root / 'model', blocks, output, batch_size=2,
                                            device='cpu', offline=True, max_tokens=4)
                self.assertEqual(inference.call_count, 2)
                expected = ids[:, 1:3].astype(np.float32)
                np.testing.assert_array_equal(np.load(output / 'E_blocks.npy'), expected)
                np.testing.assert_array_equal(np.load(output / 'author_rows.npy'), [0, 0, 1])
                aggregate = aggregate_blocks(expected, np.array([0, 0, 1]), 3)
                np.testing.assert_array_equal(np.load(output / 'E_train.npy'), aggregate[:2])
                np.testing.assert_array_equal(np.load(output / 'E_test.npy'), aggregate[2:])
                self.assertFalse(result['block_embeddings']['normalized'])
                result['complete'] = False
                (output / 'manifest.json').write_text(json.dumps(result))
                (output / 'block_checkpoints/0001.npy').unlink()
                inference.reset_mock()
                resumed = extract_embeddings(root / 'model', blocks, output, batch_size=2,
                                             device='cpu', offline=True, max_tokens=4)
                self.assertTrue(resumed['complete'])
                self.assertEqual(inference.call_count, 1)
                np.testing.assert_array_equal(np.load(output / 'E_blocks.npy'), expected)


if __name__ == '__main__':
    unittest.main()
