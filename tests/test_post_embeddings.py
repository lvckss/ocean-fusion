"""Row identity, label-blind preparation and crash-safe FP16 resumption."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from bigfive.post_embeddings import EmbeddingStore, PostCorpus, prepare_inputs


class PostEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write_csv(self, path, header, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(header); writer.writerows(rows)

    def test_exact_unicode_multiline_body_order_ids_splits_and_empty_authors(self):
        data = self.root / 'data'
        self.write_csv(data / 'authors_train.csv', ['username', 'unused_label'],
                       [['alice', 'never parsed'], ['empty', 'not numeric']])
        self.write_csv(data / 'authors_test.csv', ['username', 'unused_label'], [['bob', 'ignored']])
        bodies = ['Café, "quoted"\nsecond line!', 'MY type: INFP', '  preserve spaces  ']
        self.write_csv(data / 'processed_v3/posts_clean.csv', ['source_post_id', 'username', 'body'],
                       [[2, 'bob', bodies[0]], [4, 'alice', bodies[1]], [8, 'bob', bodies[2]]])
        (data / 'processed_v3/summary.json').write_text(json.dumps({
            'clean_posts': 3, 'by_split': {'train': {'clean_posts': 1}, 'test': {'clean_posts': 2}}}))
        sources = {p: p.read_bytes() for p in data.rglob('*') if p.is_file()}
        target = self.root / 'output'
        first = prepare_inputs(self.root, target)
        self.assertEqual(prepare_inputs(self.root, target), first)
        corpus = PostCorpus(target / 'inputs'); self.addCleanup(corpus.close)
        self.assertEqual(corpus.texts([0, 1, 2]), bodies)
        np.testing.assert_array_equal(corpus.index['source_post_id'], [2, 4, 8])
        np.testing.assert_array_equal(corpus.index['author_index'], [2, 0, 2])
        np.testing.assert_array_equal(corpus.index['author_post_index'], [0, 0, 1])
        with (target / 'inputs/authors.csv').open() as stream:
            authors = list(csv.DictReader(stream))
        self.assertEqual([a['split'] for a in authors], ['train', 'train', 'test'])
        self.assertEqual([int(a['clean_posts']) for a in authors], [1, 0, 2])
        self.assertEqual({p: p.read_bytes() for p in sources}, sources)

    def test_resume_recomputes_uncommitted_rows_and_preserves_completed_rows(self):
        path = self.root / 'model'
        signature = {'model': {'max_length': 4}, 'revision': 'one'}
        store = EmbeddingStore(path, 3, 2, signature)
        store.commit([2, 0], np.array([[0, 1], [1, 0]]), [3, 7])
        store.report()
        store.embeddings[1] = [np.nan, np.nan]  # crash during data write, before done flag
        store.embeddings.flush(); store.close(); del store
        resumed = EmbeddingStore(path, 3, 2, signature)
        self.addCleanup(resumed.close)
        self.assertEqual(resumed.completed, 2)
        np.testing.assert_array_equal(np.flatnonzero(~resumed.done), [1])
        np.testing.assert_array_equal(resumed.embeddings[[0, 2]], [[1, 0], [0, 1]])
        resumed.commit([1], [[1/np.sqrt(2), 1/np.sqrt(2)]], [8]); resumed.report()
        self.assertTrue(resumed.manifest['complete'])
        self.assertEqual(resumed.manifest['truncated_posts'], 2)
        self.assertEqual(resumed.embeddings.dtype, np.float16)
        with self.assertRaises(ValueError):
            resumed.commit([0], [[1, 0]], [2])
        with self.assertRaises(ValueError):
            EmbeddingStore(path, 3, 2, {'model': {'max_length': 4}, 'revision': 'changed'})

    def test_invalid_vector_never_gets_a_completion_flag(self):
        store = EmbeddingStore(self.root / 'bad', 2, 2, {'model': {'max_length': 4}})
        self.addCleanup(store.close)
        for values in [[[0, 0]], [[np.inf, 0]], [[np.nan, 0]]]:
            with self.assertRaises(ValueError):
                store.commit([0], values, [1])
        self.assertFalse(store.done.any())


if __name__ == '__main__':
    unittest.main()
