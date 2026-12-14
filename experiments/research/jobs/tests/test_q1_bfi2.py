"""Leakage/cache regressions for the new Q1 job, outside frozen legacy tests."""
import copy
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.research.jobs.q1_bfi2 import (SharedPointTabular, candidates,
    teacher_blocks, validate_response)
from experiments.research.inference.teacher import PromptFragment, signature, response_path, compatible_response_path, effective_records
from experiments.research.protocol import (ROOT, SPEC, Targets, ProtocolViolation,
    DependencyBlocked, digest)
from experiments.research.questionnaires import Inventory
from experiments.research.tabular import Candidate, TabularProcedure
from experiments.research.protocol import file_hash


class Q1Tests(unittest.TestCase):
    def test_two_empty_authors_in_same_batch_never_share_a_cache_record(self):
        inv = Inventory('bfi2-60', tuple('item' + str(i) for i in range(60)), 1, 5,
            domains=tuple(i // 12 for i in range(60)), facets=tuple(i // 4 for i in range(60)))
        contexts = {str(a): {'author_index': a, 'author_id': 'empty-author-' + str(a), 'fragments': []} for a in (0, 1)}
        sig = signature({'revision': 'pinned'}, inv, [], [0, 1], contexts, 'torch.bfloat16')
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d); (cache / 'responses').mkdir(); (cache / 'contexts').mkdir()
            for a in (0, 1):
                (cache / 'contexts' / f'{a}.json').write_text(json.dumps(contexts[str(a)]))
            legacy = cache / 'responses' / (digest(sig) + '.json')
            saved = {'signature': sig, 'author_index': 0}
            legacy.write_text(json.dumps(saved))
            self.assertNotEqual(response_path(cache, sig, 0), response_path(cache, sig, 1))
            for a in (0, 1):
                self.assertNotEqual(compatible_response_path(cache, sig, a, contexts), legacy)
            self.assertEqual(effective_records(cache)[0], {})
            for a in (0, 1):
                response_path(cache, sig, a).write_text(json.dumps({**saved, 'author_index': a}))
            records, ignored = effective_records(cache)
            self.assertEqual(set(records), {0, 1}); self.assertEqual(len(ignored), 1)

    def test_all44_and_no_partial_roster_substitution(self):
        configs = candidates(json.loads(SPEC.read_text())['grids'])
        self.assertEqual(len(configs), 44)
        self.assertEqual(len({c.name for c in configs}), 44)
        self.assertEqual(sum(c.algorithm == 'catboost' for c in configs), 16)
        # A partial teacher chunk cannot become an incomplete full-roster model.
        inv = Inventory(**json.loads((ROOT / 'experiments/results/research_bigfive_v1/inputs/bfi2-60.json').read_text()))
        with tempfile.TemporaryDirectory() as d:
            study = Path(d); cache = study / 'teacher_bfi2_v5'; cache.mkdir()
            (cache / 'binding.json').write_text(json.dumps({
                'author_order_sha256': digest(list(range(1611))), 'inventories': [inv.identity],
                'input_manifest_sha256': file_hash(ROOT / 'data/features_v3/post_embeddings/inputs/manifest.json'),
                'model_manifest_sha256': file_hash(ROOT / 'data/models/research/qwen3_1_7b/source.json'),
                'selector_source_sha256': file_hash(ROOT / 'experiments/research/selection.py'),
                'packing_source_sha256': file_hash(ROOT / 'experiments/research/contexts.py'),
                'prompt_payload_source_sha256': hashlib.sha256(inspect.getsource(PromptFragment).encode()).hexdigest()}))
            with patch('experiments.research.jobs.q1_bfi2.authors', return_value=([{}] * 1611, list(range(32)))), \
                 patch('experiments.research.jobs.q1_bfi2.inventory', return_value=[inv]), \
                 patch('experiments.research.jobs.q1_bfi2.asset_check', return_value={}):
                with self.assertRaisesRegex(DependencyBlocked, '1611 accepted authors'):
                    teacher_blocks(study)
                with self.assertRaisesRegex(DependencyBlocked, '1288 accepted training authors'):
                    teacher_blocks(study, require_test=False)

    def test_point_reuse_is_exact_and_training_mask_feature_scope_sensitive(self):
        rng = np.random.default_rng(16)
        X = rng.normal(size=(30, 4)); X[1, 0] = np.nan
        y = rng.uniform(0, 100, (24, 5)); y[0, 1] = np.nan; y[1, 2] = 0
        targets = Targets(np.arange(24), y)
        valid = np.arange(24, 30)
        c = Candidate('one', ('X',), alpha=1.)
        c2 = Candidate('two', ('X',), alpha=10.)
        reference = TabularProcedure({'X': X}, [c, c2]).predict(targets, valid, 123)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first = SharedPointTabular({'X': X}, [c], root / 'first', root / 'point')
            original = first.fixed(targets, valid, c, 123)
            second = SharedPointTabular({'X': X}, [c, c2], root / 'second', root / 'point')
            with patch('experiments.research.tabular.local_kernels', side_effect=AssertionError('unexpected refit')):
                reused = second.fixed(targets, valid, c, 123)
            np.testing.assert_array_equal(original['predictions'], reused['predictions'])
            actual = second.predict(targets, valid, 123)
            np.testing.assert_allclose(actual['predictions'], reference['predictions'], atol=1e-8, rtol=0)
            np.testing.assert_array_equal(actual['meta_folds'], reference['meta_folds'])
            # Mask changes, zeros, features and train scope must not hit stale point models.
            for block, scope in ((X, Targets(np.arange(24), np.nan_to_num(y))),
                                  (X + .25, targets), (X, targets.subset(np.arange(23)))):
                changed = SharedPointTabular({'X': block}, [c], root / 'changed', root / 'point')
                with patch('experiments.research.tabular.local_kernels', side_effect=RuntimeError('new scope')):
                    with self.assertRaisesRegex(RuntimeError, 'new scope'):
                        changed.fixed(scope, valid, c, 123)

    def test_response_generation_cannot_mix_author_context_or_model(self):
        inv = Inventory('bfi2-60', tuple('item' + str(i) for i in range(60)), 1, 5,
            domains=tuple(i // 12 for i in range(60)), facets=tuple(i // 4 for i in range(60)))
        f = PromptFragment('author-a', 7, 'source-hash', 0, 'my post')
        context = {'author_index': 0, 'author_id': 'author-a', 'fragments': [{
            'post_id': 7, 'body_sha256': 'source-hash', 'fragment_start': 0, 'fragment_text': 'my post'}]}
        contexts = {'0': context}
        source = {'revision': 'pinned-model'}
        saved = {'author_index': 0, 'target_labels_used': False,
            'signature': signature(source, inv, [f], [0], contexts, 'torch.bfloat16'),
            'grammar_callbacks': 12, 'input_tokens': 100, 'output_tokens': 100,
            'finite_items': 60, 'raw': json.dumps({'item_ids': list(range(1, 61)),
                'responses': [3] * 60, 'support_ids': [[7]] * 60})}
        self.assertEqual(validate_response(saved, context, 0, [0], contexts, inv, source, 'torch.bfloat16').shape, (60,))
        for field, value in (('author_index', 1), ('target_labels_used', True), ('grammar_callbacks', 0)):
            bad = copy.deepcopy(saved); bad[field] = value
            with self.assertRaises(ProtocolViolation):
                validate_response(bad, context, 0, [0], contexts, inv, source, 'torch.bfloat16')
        changed = copy.deepcopy(context); changed['fragments'][0]['fragment_text'] = 'another author'
        with self.assertRaises(ProtocolViolation):
            validate_response(saved, changed, 0, [0], {'0': changed}, inv, source, 'torch.bfloat16')

    def test_absent_or_future_test_features_do_not_change_cv_predictions(self):
        rng = np.random.default_rng(815)
        training = rng.normal(size=(36, 5)); y = rng.uniform(0, 100, size=(30, 5))
        y[1, 0] = 0; y[2, 1] = np.nan
        scope = Targets(np.arange(30), y); heldout = np.arange(30, 36)
        configs = [Candidate('a' + str(a), ('X',), alpha=a) for a in (.01, 1., 100.)]
        without_test = TabularProcedure({'X': training}, configs).predict(scope, heldout, 123)
        with_test = TabularProcedure({'X': np.r_[training, np.full((9, 5), 1e9)]}, configs).predict(scope, heldout, 123)
        self.assertEqual(without_test['selected'], with_test['selected'])
        np.testing.assert_array_equal(without_test['predictions'], with_test['predictions'])
        np.testing.assert_array_equal(without_test['fixed_candidate_calibration'], with_test['fixed_candidate_calibration'])


if __name__ == '__main__':
    unittest.main()
