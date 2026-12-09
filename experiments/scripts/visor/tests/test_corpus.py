"""Integration checks against a tiny CSV corpus, using the actual HTTP handlers without a socket."""
import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from urllib.parse import urlencode

spec = importlib.util.spec_from_file_location('visor_server', Path(__file__).resolve().parents[1] / 'server.py')
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class OfflineHandler(app.Handler):
    def __init__(self, path):
        self.path = path
        self.wfile = io.BytesIO()
        self.headers_sent = {}
        self.status = 0

    def send_response(self, status):
        self.status = status

    def send_header(self, key, value):
        self.headers_sent[key] = value

    def end_headers(self):
        pass


def request(endpoint, **params):
    h = OfflineHandler('/api/' + endpoint + '?' + urlencode(params))
    h.do_GET()
    body = h.wfile.getvalue()
    return h.status, json.loads(body) if h.headers_sent.get('Content-Type','').startswith('application/json') else body


class CorpusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        app.ROOT = Path(cls.tmp.name)
        app.DB = app.ROOT / 'data' / 'corpus.sqlite'
        cls.write('authors_train.csv', ['username'] + app.TRAITS,
                  [['alice', 0, 80, 50, 40, ''], ['bob', 75, '', 60, 20, 10]])
        cls.write('authors_test.csv', ['username'] + app.TRAITS, [['test_user', '', '', '', '', '']])
        cls.posts = [['alice', f'Café language example {i}\nLine two, "quoted" <script>alert(1)</script>'] for i in range(25)]
        cls.posts += [['bob', 'A much longer post with several more words to test sorting and filters correctly.'], ['test_user', 'coffee'], ['unlisted', 'unknown']]
        cls.write('posts_v2.csv', ['username', 'body'], cls.posts)
        cls.write('posts_v2_parte_1.csv', ['username', 'body'], cls.posts)
        app.build()
        assert app.STATUS['ready'], app.STATUS

    @classmethod
    def write(cls, name, header, rows):
        with open(app.ROOT / name, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_complete_file_is_used_without_duplicating_parts(self):
        status, data = request('stats')
        self.assertEqual(status, 200)
        self.assertEqual(data['posts'], 28)
        self.assertEqual(data['authors'], 4)
        self.assertEqual(sum(data['lengths']), 28)

    def test_missing_traits_remain_null_and_zero_is_preserved(self):
        _, alice = request('author', username='alice')
        self.assertIsNone(alice['neuroticism'])
        self.assertEqual(alice['agreeableness'], 0)
        _, stats = request('stats')
        self.assertEqual(stats['traits']['agreeableness']['mean'], 37.5)
        self.assertEqual(stats['traits']['openness']['count'], 1)

    def test_search_combines_words_and_ignores_accents_and_case(self):
        status, data = request('posts', q='CAFE language')
        self.assertEqual(status, 200)
        self.assertEqual(data['total'], 25)
        self.assertEqual(data['items'][0]['body'], self.posts[0][1])
        _, no = request('posts', q='cafe coffee')
        self.assertEqual(no['total'], 0)

    def test_literal_search_cannot_inject_fts_or_sql_operators(self):
        status, data = request('posts', q='" OR 1=1 --')
        self.assertEqual(status, 200)
        self.assertEqual(data['total'], 0)
        status, data = request('posts', author="alice' OR 1=1 --")
        self.assertEqual((status, data['total']), (200, 0))

    def test_combined_filters_exclude_missing_traits(self):
        _, data = request('posts', split='train', trait='agreeableness', trait_min=0, trait_max=0, max_words=100)
        self.assertEqual(data['total'], 25)
        self.assertTrue(all(p['username']=='alice' for p in data['items']))
        _, data = request('posts', split='test', trait='openness', trait_min=0, trait_max=100)
        self.assertEqual(data['total'], 0)

    def test_pagination_sorting_and_exact_author(self):
        _, a = request('posts', author='alice', limit=20)
        _, b = request('posts', author='alice', limit=20, offset=20)
        self.assertEqual(len(a['items']), 20)
        self.assertEqual(len(b['items']), 5)
        self.assertFalse(set(p['id'] for p in a['items']) & set(p['id'] for p in b['items']))
        _, sorted_posts = request('posts', sort='longest')
        self.assertEqual(sorted_posts['items'][0]['username'], 'bob')

    def test_export_contains_every_filtered_post_and_preserves_multiline_text(self):
        status, raw = request('export', author='alice', limit=1, offset=20)
        self.assertEqual(status, 200)
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
        self.assertEqual(len(rows), 25)
        self.assertEqual(rows[0]['body'], self.posts[0][1])
        self.assertEqual(rows[0]['neuroticism'], '')
        self.assertEqual(float(rows[0]['agreeableness']), 0)

    def test_saved_selection_and_unknown_post(self):
        _, data = request('posts', saved=1, ids='1,3,28,bad')
        self.assertEqual([p['id'] for p in data['items']], [1,3,28])
        _, data = request('posts', saved=1, ids='')
        self.assertEqual(data['total'], 0)
        self.assertEqual(request('post', id=9999)[0], 404)

    def test_author_name_search_and_trait_filter(self):
        _, data = request('authors', q='ALI', trait='agreeableness', trait_min=0, trait_max=0)
        self.assertEqual([a['username'] for a in data['items']], ['alice'])

    def test_z_rebuild_after_source_changes_and_parts_fallback(self):
        original_time = app.DB.stat().st_mtime_ns
        app.build()
        self.assertEqual(app.DB.stat().st_mtime_ns, original_time)
        (app.ROOT / 'posts_v2.csv').unlink()
        self.write('posts_v2_parte_2.csv', ['username','body'], [['bob','new post']])
        app.build()
        self.assertEqual(request('posts')[1]['total'], 29)
        self.assertEqual(request('post', id=29)[1]['body'], 'new post')


if __name__ == '__main__':
    unittest.main()
