import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
from scipy import sparse

from features import tfidf


class TfidfTest(unittest.TestCase):
    def test_words_preserve_single_pronouns_contractions_and_train_only_idf(self):
        train = ["I don't like crowds", 'I like quiet evenings', '']
        v, matrices = tfidf.fit_transform_split(
            train, {'test': ['heldoutonly quiet quiet quiet']}, 'words', min_df=1)
        self.assertIn('i', v.vocabulary_)
        self.assertIn("don't", v.vocabulary_)
        self.assertIn("i don't", v.vocabulary_)
        self.assertNotIn('heldoutonly', v.vocabulary_)
        self.assertAlmostEqual(float(v.idf_[v.vocabulary_['quiet']]), 1 + np.log(4 / 2), places=5)
        self.assertEqual(matrices['train'].getrow(2).nnz, 0)
        self.assertEqual(matrices['test'].shape[0], 1)

    def test_chars_preserve_case_and_punctuation_without_learning_heldout_text(self):
        v, matrices = tfidf.fit_transform_split(
            ['LOL!!!', 'lol...', ''], {'test': ['ΩΩΩΩΩ']}, 'chars', min_df=1)
        terms = set(v.get_feature_names_out())
        self.assertIn('LOL', terms)
        self.assertIn('lol', terms)
        self.assertIn('!!!', terms)
        self.assertFalse(any('Ω' in term for term in terms))
        self.assertEqual(matrices['test'].nnz, 0)
        self.assertEqual(matrices['train'].dtype, np.float32)

    @staticmethod
    def write(path, fields, rows):
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            writer.writerows(rows)

    def fixture(self, root):
        self.write(root / 'train.csv', ['username', *tfidf.TRAITS], [
            ['Alice', 85, '', 90, 0, 32], ['Bob', 40, 50, 60, 70, 80],
            ['Empty', 10, 20, 30, 40, 50], ['Dora', 20, 30, 40, 50, 60]])
        self.write(root / 'test.csv', ['username', *tfidf.TRAITS], [
            ['Test', '', '', '', '', ''], ['EmptyTest', '', '', '', '', '']])
        self.write(root / 'posts.csv', ['source_post_id', 'username', 'body'], [
            [1, 'Alice', 'aliceonlyword quiet'], [2, 'Alice', "I don't shout!!!"],
            [3, 'Bob', 'bobonlyword quiet'], [4, 'Dora', 'doraonlyword quiet'],
            [5, 'Test', 'heldoutonly quiet']])

    def build(self, root, output, fold=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return tfidf.build_features(
                root / 'posts.csv', root / 'train.csv', root / 'test.csv', output,
                max_features=1000, min_df=1, fold=fold, n_splits=2, progress=False)

    def test_saved_artifacts_align_authors_targets_and_empty_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            manifest = self.build(root, root / 'out')
            self.assertEqual(manifest['splits']['train']['authors'], 4)
            self.assertEqual(manifest['splits']['test']['empty_authors'], ['EmptyTest'])
            targets = np.load(root / 'out/targets_train.npy')
            mask = np.load(root / 'out/target_mask_train.npy')
            self.assertTrue(np.isnan(targets[0, 1]))
            self.assertFalse(mask[0, 1])
            self.assertEqual(targets[0, 3], 0)
            self.assertTrue(mask[0, 3])
            with (root / 'out/rows_train.csv').open(newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['username'] for r in rows], ['Alice', 'Bob', 'Empty', 'Dora'])
            self.assertEqual(rows[0]['post_count'], '2')
            for kind in ('words', 'chars'):
                vectorizer = joblib.load(root / f'out/{kind}/vectorizer.joblib')
                matrix = sparse.load_npz(root / f'out/{kind}/X_train.npz')
                self.assertEqual(matrix.shape[0], 4)
                self.assertEqual(matrix.getrow(2).nnz, 0)
                restored = vectorizer.transform(['aliceonlyword quiet\nI don\'t shout!!!'])
                np.testing.assert_allclose(matrix.getrow(0).toarray(), restored.toarray(), atol=1e-7)
            with self.assertRaises(FileExistsError):
                self.build(root, root / 'out')

    def test_fold_mode_excludes_validation_and_test_vocabulary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            manifest = self.build(root, root / 'out', fold=0)
            self.assertEqual(manifest['splits']['train']['authors'], 2)
            self.assertEqual(manifest['splits']['validation']['authors'], 2)
            vectorizer = joblib.load(root / 'out/words/vectorizer.joblib')
            with (root / 'out/rows_validation.csv').open(newline='') as f:
                validation = list(csv.DictReader(f))
            for row in validation:
                if row['username'] != 'Empty':
                    self.assertNotIn(row['username'].lower() + 'onlyword', vectorizer.vocabulary_)
            self.assertNotIn('heldoutonly', vectorizer.vocabulary_)
            self.assertTrue((root / 'out/words/X_validation.npz').exists())
            self.assertTrue((root / 'out/target_mask_validation.npy').exists())
            self.assertEqual(json.loads((root / 'out/manifest.json').read_text())['validation_fold'], 0)


if __name__ == '__main__':
    unittest.main()
