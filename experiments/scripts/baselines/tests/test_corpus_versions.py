import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from baselines.common import RASGOS, load_dataset
from baselines.create_corpus_v2_notebooks import experiment_cells
from baselines.lexical import load_word_counts


class CorpusVersionsTest(unittest.TestCase):
    def test_explicit_corpus_changes_counts_and_coverage_without_changing_labels_or_folds(self):
        def write(path, fields, rows):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(fields)
                writer.writerows(rows)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = [f'author_{i}' for i in range(6)]
            write(root / 'data/authors_train.csv', ['username', *RASGOS],
                  [[name, 0, 20, 40, 60, 80] for name in names])
            write(root / 'data/authors_test.csv', ['username', *RASGOS],
                  [['test_author', '', '', '', '', '']])
            for directory, restored in (('processed', False), ('processed_v2', True)):
                write(root / 'data' / directory / 'authors_summary.csv',
                      ['username', 'clean_posts'],
                      [[name, int(restored and name == names[0])]
                       for name in [*names, 'test_author']])
                write(root / 'data' / directory / 'posts_clean.csv',
                      ['source_post_id', 'username', 'body'],
                      [[1, names[0], 'MBTI personality quiz']] if restored else [])
            old = load_dataset(root)
            current = load_dataset(
                root, posts_path=root / 'data/processed_v2/posts_clean.csv',
                stats_path=root / 'data/processed_v2/authors_summary.csv',
                features_dir=root / 'data/features_v2/tfidf_full')
            np.testing.assert_array_equal(old['y_train'], current['y_train'])
            np.testing.assert_array_equal(old['folds_train'], current['folds_train'])
            self.assertEqual(old['posts_train'].sum(), 0)
            self.assertEqual(current['posts_train'].sum(), 1)
            self.assertNotEqual(old['protocol']['sources'], current['protocol']['sources'])
            cache = root / 'counts_v2'
            with contextlib.redirect_stdout(io.StringIO()):
                counts = load_word_counts(current, cache)
            self.assertGreater(counts[0].sum(), 0)
            self.assertEqual(counts[1:].nnz, 0)
            source = json.loads((cache / 'metadata.json').read_text())['signature']['sources'][0]
            self.assertEqual(source['path'], str(current['posts_path']))
            with self.assertRaisesRegex(ValueError, 'differs from current inputs'):
                load_word_counts(old, cache)

    def test_all_v2_notebooks_route_inputs_outputs_and_comparisons_to_v2(self):
        for number in range(1, 8):
            with self.subTest(number=number):
                cells = experiment_cells(number)
                code = '\n'.join(c.source for c in cells if c.cell_type == 'code')
                self.assertIn('data/processed_v2/posts_clean.csv', code)
                self.assertIn('data/processed_v2/authors_summary.csv', code)
                self.assertIn('data/features_v2/tfidf_full', code)
                self.assertIn('data/baselines_v2', code)
                self.assertNotIn("'data/features/", code)
                self.assertNotIn("'data/features'", code)
                self.assertNotIn("'data/baselines/", code)
                self.assertNotIn("'data/baselines'", code)
                if number >= 5:
                    self.assertIn('blocks_dir=ROOT', code)
                    self.assertIn('output_dir=FEATURES_ROBERTA', code)
                for cell in cells:
                    if cell.cell_type == 'code':
                        compile(cell.source, f'notebook_{number}', 'exec')


if __name__ == '__main__':
    unittest.main()
