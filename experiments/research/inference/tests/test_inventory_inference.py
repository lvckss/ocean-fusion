import copy
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from experiments.research.inference.inventories import verify_context, required_authors
from experiments.research.inference.teacher import response_path
from experiments.research.protocol import ProtocolViolation
from experiments.research.questionnaires import Inventory, parse_response
from experiments.research.structured import QuestionnaireGrammar


class AsciiTokenizer:
    eos_token_id = 0

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids if i)


class SourceCorpus:
    index = np.array([(12, 0)], dtype=[('source_post_id', 'i8'), ('author_index', 'i8')])

    def texts(self, rows):
        return ['I enjoy reading books.' for _ in rows]


class InventoryGenerationTests(unittest.TestCase):
    def test_inventory_specific_item_count_and_range_keep_zero_and_missing(self):
        tokenizer = AsciiTokenizer()
        for name, count, lower, upper in [('rome-mbti60', 60, -3, 3), ('ipip50', 50, 1, 5)]:
            inv = Inventory(name, tuple('Item ' + str(i) for i in range(count)), lower, upper)
            values = [lower, upper, None, 0 if lower < 0 else 3] + [None] * (count - 4)
            value = {'item_ids': list(range(1, count + 1)), 'responses': values,
                     'support_ids': [[12] if x is not None else [] for x in values]}
            raw = json.dumps(value, separators=(',', ':'))
            grammar = QuestionnaireGrammar(tokenizer, count, lower, upper, [12])
            prefix = []
            for token in tokenizer.encode(raw):
                self.assertIn(token, grammar.allowed(prefix))
                prefix.append(token)
            self.assertEqual(grammar.allowed(prefix), [tokenizer.eos_token_id])
            answers = parse_response(raw, inv, {12})
            self.assertEqual(np.isfinite(answers).sum(), 3)
            self.assertTrue(np.isnan(answers[2]))
            self.assertEqual(answers[3], values[3])
            value['responses'][0] = lower - 1
            with self.assertRaises(ProtocolViolation):
                parse_response(json.dumps(value), inv, {12})

    def test_empty_authors_have_distinct_storage_identity(self):
        signature = {'provenance': [], 'batch_members': [0, 1, 2, 3]}
        self.assertNotEqual(response_path(Path('/cache'), signature, 0),
                            response_path(Path('/cache'), signature, 1))

    def test_actual_body_owner_and_offsets_are_checked(self):
        body = 'I enjoy reading books.'
        context = {'author_index': 0, 'author_id': 'author-' + hashlib.sha256(b'alice').hexdigest()[:16],
                   'rows': [0], 'fragments': [{'post_id': 12, 'body_sha256': hashlib.sha256(body.encode()).hexdigest(),
                                              'fragment_start': 0, 'fragment_text': body}]}
        self.assertEqual(verify_context(SourceCorpus(), context, 0, 'alice'), 1)
        for key, changed in [('body_sha256', '0' * 64), ('fragment_start', 1), ('fragment_text', 'foreign text')]:
            corrupt = copy.deepcopy(context); corrupt['fragments'][0][key] = changed
            with self.assertRaises(ProtocolViolation):
                verify_context(SourceCorpus(), corrupt, 0, 'alice')
        with self.assertRaises(ProtocolViolation):
            verify_context(SourceCorpus(), context, 1, 'alice')
        with self.assertRaises(ProtocolViolation):
            verify_context(SourceCorpus(), context, 0, 'bob')

    def test_train_and_test_are_the_exact_disjoint_original_rosters(self):
        train = required_authors('train'); test = required_authors('test')
        self.assertEqual(len(train), 1288); self.assertEqual(len(test), 323)
        self.assertFalse(train & test)
        self.assertEqual(train | test, set(range(1611)))
        with self.assertRaises(ProtocolViolation):
            required_authors('validation_subset')


if __name__ == '__main__':
    unittest.main()
