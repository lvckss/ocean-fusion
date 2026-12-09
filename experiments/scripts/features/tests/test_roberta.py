import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

from features.roberta import AuthorBlocks, pooled_blocks


class AuthorBlocksTest(unittest.TestCase):
    def test_packing_preserves_short_posts_and_long_post_tail(self):
        packer = AuthorBlocks(['alice', 'empty'], 0, 2, [0, 1, 2],
                              max_tokens=8, max_blocks=100, seed=42)
        first, second = [10, 11], list(range(20, 42))
        packer.add_post('alice', first)
        packer.add_post('alice', second)
        selected = packer.finish()
        recovered = [int(token) for _, block in selected['alice']
                     for token in block[1:-1] if token not in {0, 1, 2}]
        self.assertEqual(recovered, first + second)
        self.assertEqual(selected['empty'], [])
        self.assertTrue(all(len(block) <= 8 and block[0] == 0 and block[-1] == 2
                            for _, block in selected['alice']))
        self.assertGreater(len(selected['alice']), 1)

    def test_sampling_is_reproducible_capped_and_independent_between_authors(self):
        def pack(interleaved):
            value = AuthorBlocks(['alice', 'bob'], 0, 2, [0, 1, 2],
                                  max_tokens=8, max_blocks=3, seed=42)
            for i in range(50):
                value.add_post('alice', [10 + i, 100 + i, 200 + i])
                if interleaved:
                    value.add_post('bob', [700 + i, 800 + i])
            return value.finish(), value
        a, pa = pack(False)
        b, pb = pack(True)
        self.assertEqual(len(a['alice']), 3)
        self.assertGreater(pa.candidates['alice'], 3)
        self.assertEqual([i for i, _ in a['alice']], [i for i, _ in b['alice']])
        for (_, one), (_, two) in zip(a['alice'], b['alice']):
            np.testing.assert_array_equal(one, two)
        self.assertEqual(pa.posts['alice'], pb.posts['alice'])

    def test_blocks_with_only_special_tokens_are_not_evidence(self):
        packer = AuthorBlocks(['alice'], 0, 2, [0, 1, 2], max_tokens=8, max_blocks=3)
        packer.add_post('alice', [0, 2, 1])
        self.assertEqual(packer.finish()['alice'], [])
        self.assertEqual(packer.tokens['alice'], 0)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch is not installed')
    def test_pooling_excludes_padding_and_special_tokens(self):
        import torch

        class Model:
            def __call__(self, input_ids, attention_mask):
                values = input_ids.float()
                return SimpleNamespace(last_hidden_state=torch.stack([values, values**2], dim=-1))
        ids = np.asarray([[0, 10, 20, 2, 1, 1], [0, 30, 2, 1, 1, 1]], dtype=np.int32)
        result = pooled_blocks(Model(), ids, np.asarray([4, 3]), [0, 1, 2], 'cpu')
        np.testing.assert_allclose(result, [[15, 250], [30, 900]])

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                         'PyTorch and Transformers are not installed')
    def test_tiny_real_roberta_pooling_agrees_in_batched_and_single_execution(self):
        import torch
        from transformers import RobertaConfig, RobertaModel

        torch.manual_seed(42)
        config = RobertaConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1,
                                num_attention_heads=2, intermediate_size=32,
                                max_position_embeddings=514, pad_token_id=1,
                                bos_token_id=0, eos_token_id=2)
        model = RobertaModel(config, add_pooling_layer=False).eval().requires_grad_(False)
        ids = np.asarray([[0, 10, 20, 2, 1, 1], [0, 30, 40, 50, 2, 1]], dtype=np.int32)
        lengths = np.asarray([4, 5])
        together = pooled_blocks(model, ids, lengths, [0, 1, 2], 'cpu')
        separate = np.concatenate([pooled_blocks(model, ids[i:i+1], lengths[i:i+1],
                                                 [0, 1, 2], 'cpu') for i in range(2)])
        self.assertEqual(together.shape, (2, 16))
        self.assertTrue(np.isfinite(together).all())
        np.testing.assert_allclose(together, separate, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
