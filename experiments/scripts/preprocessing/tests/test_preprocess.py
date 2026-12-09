"""Checks against a small corpus for identity, leakage, sampling and text preservation."""

import contextlib
import csv
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    'preprocess', Path(__file__).resolve().parents[1] / 'preprocess.py')
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class PreprocessingTest(unittest.TestCase):
    def test_normalization_preserves_style_negation_short_text_and_email(self):
        body = "I DON'T like it!!! See https://example.com/a. Ask /u/Alice or @Bob; a@b.com\nNo."
        text, urls, mentions = app.normalize(body)
        self.assertEqual(text, "I DON'T like it!!! See <URL>. Ask <USER> or <USER>; a@b.com\nNo.")
        self.assertEqual((urls, mentions), (1, 2))

    def test_disclosure_rules_and_legitimate_text(self):
        for text in ('My openness is high', 'Big Five scores',
                     'https://openpsychometrics.org/results/example'):
            with self.subTest(text=text):
                self.assertIsNotNone(app.exclusion_reason(text))
        for text in ('No!', '¡No quiero ir!', 'I swim in the ocean.',
                     'My maths test results were good.', "I don't like parties."):
            with self.subTest(text=text):
                self.assertIsNone(app.exclusion_reason(text))

    def test_inventory_and_generic_assessment_mentions_are_allowed(self):
        for text in ('I identify as INTJ in MBTI', 'Myers-Briggs discussion',
                     'My Enneagram type is 5', 'IPIP-NEO-120 results', 'NEO-FFI',
                     'BFI inventory', 'my HEXACO results', 'a personality quiz',
                     'a psychological assessment', 'psychometric tests'):
            with self.subTest(text=text):
                self.assertIsNone(app.exclusion_reason(text))
        # Removing the two rules must not bypass any remaining exclusion.
        self.assertEqual(app.exclusion_reason('MBTI and openness'), 'trait_mention')
        self.assertEqual(app.exclusion_reason('My personality test: Big Five'), 'big_five_mention')
        self.assertEqual(app.exclusion_reason('IPIP https://openpsychometrics.org/results/example'),
                         'assessment_result_url')

    @staticmethod
    def write(path, fields, rows):
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            writer.writerows(rows)

    @staticmethod
    def read(path):
        with path.open(newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))

    def test_corpus_identity_missing_labels_exclusions_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'data'
            data.mkdir()
            self.write(data / 'authors_train.csv', ['username', *app.TRAITS], [
                ['Alice', 85, '', 90, 0, 32], ['Bob', 50, 50, 50, 50, 50],
                ['NoPosts', 0, 0, 0, 0, 0], ['Filtered', 40, 40, 40, 40, 40]])
            self.write(data / 'authors_test.csv', ['username', *app.TRAITS], [
                ['Test', '', '', '', '', '']])
            self.write(data / 'posts_v2.csv', ['username', 'body'], [
                ['Alice', "I DON'T like it!!!"],
                ['Alice', "I DON'T like it!!!"],
                ['Bob', "I DON'T like it!!!"],
                ['Alice', 'My openness score is high'],
                ['Alice', 'Ask /u/Bob: https://example.com.'],
                ['Bob', 'See https://one.example/path'],
                ['Bob', 'See https://two.example/path'],
                ['Test', '¡No!'],
                ['Test', 'I prefer quiet evenings.'],
                ['Bob', '  \n\t'],
                ['Filtered', 'Big Five test'],
                ['Bob', 'IPIP test'],
                ['Test', 'a personality quiz'],
            ])
            sources = list(data.glob('*.csv'))
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
            with contextlib.redirect_stdout(io.StringIO()):
                summary = app.run(data, root / 'out', max_posts=1, progress_every=0)
                app.run(data, root / 'repeat', max_posts=1, progress_every=0)
            self.assertEqual(summary['input_posts'], 13)
            self.assertEqual(summary['clean_posts'], 9)
            self.assertEqual(summary['excluded_posts'], 4)
            clean = self.read(root / 'out' / 'posts_clean.csv')
            self.assertEqual([int(r['source_post_id']) for r in clean], [1, 3, 5, 6, 7, 8, 9, 12, 13])
            self.assertEqual([r['body'] for r in clean[-2:]], ['IPIP test', 'a personality quiz'])
            self.assertEqual(summary['rule_version'], 2)
            self.assertNotIn('inventory_mention', summary['exclusions_by_reason'])
            self.assertNotIn('personality_assessment_mention', summary['exclusions_by_reason'])
            # Shared text across authors survives; distinct URLs are not raw duplicates.
            self.assertEqual(clean[0]['body'], clean[1]['body'])
            self.assertEqual(clean[3]['body'], clean[4]['body'])
            self.assertEqual(clean[5]['body'], '¡No!')
            sample = self.read(root / 'out' / 'posts_sample_1.csv')
            self.assertEqual({r['username'] for r in sample}, {'Alice', 'Bob', 'Test'})
            self.assertEqual(len(sample), 3)
            self.assertTrue(all(row in clean for row in sample))
            self.assertEqual((root / 'out' / 'posts_sample_1.csv').read_bytes(),
                             (root / 'repeat' / 'posts_sample_1.csv').read_bytes())
            stats = {r['username']: r for r in self.read(root / 'out' / 'authors_summary.csv')}
            self.assertEqual(len(stats), 5)
            self.assertEqual(stats['NoPosts']['input_posts'], '0')
            self.assertEqual(stats['Filtered']['clean_posts'], '0')
            self.assertEqual(stats['Alice']['duplicate_posts'], '1')
            self.assertEqual(summary['by_split']['train']['missing_labels']['openness'], 1)
            self.assertEqual(summary['by_split']['train']['authors_newly_without_posts'], ['Filtered'])
            self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
            with self.assertRaises(FileExistsError):
                app.run(data, root / 'out')

    def test_unknown_author_aborts_without_publishing_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fields = ['username', *app.TRAITS]
            self.write(root / 'authors_train.csv', fields, [['Alice', 1, 2, 3, 4, 5]])
            self.write(root / 'authors_test.csv', fields, [])
            self.write(root / 'posts_v2.csv', ['username', 'body'], [['Unknown', 'Hello']])
            with self.assertRaisesRegex(ValueError, 'Unknown author'):
                app.run(root, root / 'out', progress_every=0)
            self.assertFalse((root / 'out').exists())
            self.assertFalse(list(root.glob('.preprocessing-*')))


if __name__ == '__main__':
    unittest.main()
