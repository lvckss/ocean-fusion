import csv
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from preprocessing.bigfive_results import prepare, result_flags
from preprocessing.preprocess import normalize


class BigFiveResultFilterTests(unittest.TestCase):
    def test_explicit_results_include_decimals_and_inventory_links(self):
        for text in ['O: .8 C: .66 E: .09 A: .58 N: .40',
                     'INFJ(?)O: 87.5%C: 54%E: 42%A: 75%N: 31%',
                     'Here are my IPIP NEO results https://example.com/results',
                     'I took the OCEAN test and scored a 100% into neurotic.',
                     "I don't remember my exact results: Extraversion: lowOpenness: medium-highAgreeableness: medium-lowConscientiousness: mediumNeutroticism: medium",
                     'My type is RCOAI on this test']:
            self.assertTrue(result_flags(text), text)

    def test_general_discussion_and_other_tests_are_retained(self):
        for text in ["I'm an INTP and enneagram 5w4", 'My MBTI test result is INFP',
                     'I got 80% N on an MBTI test', 'I discuss SLOAN in personality research',
                     'Matt Sloan voiced a movie character', 'Here are my results from ocean salinity research',
                     "More likely ISTJ. The [RLOEN](http://similarminds.com/global5/rloen.html) profile is an example, but I'm puzzled by the test results.",
                     'I am not RCOAI',
                     'E=16 Gameboy E=3 z80 E=1 8080', 'A: 40 C: 30 E: 20']:
            self.assertFalse(result_flags(text), text)

    def test_common_filter_preserves_surviving_text_ids_order_and_empty_authors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); data = root / 'data'; parent = data / 'processed_v2'; parent.mkdir(parents=True)
            posts = [['a', 'Normal TEXT! https://example.com/?x=1'],
                     ['a', 'O: 90 C: 50 E: 10 A: 70 N: 20'],
                     ['empty', 'I took the OCEAN test and scored a 100% into neurotic.'],
                     ['test', "I'm an INTP"]]
            with (data / 'posts_v2.csv').open('w', newline='') as f:
                w = csv.writer(f); w.writerow(['username','body']); w.writerows(posts)
            with (parent / 'posts_clean.csv').open('w', newline='') as f:
                w = csv.writer(f); w.writerow(['source_post_id','username','body'])
                w.writerows([[i, n, normalize(b)[0]] for i,(n,b) in enumerate(posts,1)])
            fields = ['username','split','input_posts','duplicate_posts','excluded_unique_posts','clean_posts',
                      'clean_words','posts_with_urls','posts_with_mentions','url_replacements','mention_replacements']
            stats = []
            for name, split in [('a','train'),('empty','train'),('test','test')]:
                texts = [b for n,b in posts if n==name]
                urls = sum(normalize(b)[1] for b in texts)
                stats.append(dict(zip(fields,[name,split,len(texts),0,0,len(texts),sum(len(normalize(b)[0].split()) for b in texts),int(urls>0),0,urls,0])))
            pd.DataFrame(stats).to_csv(parent / 'authors_summary.csv',index=False)
            (parent / 'summary.json').write_text(json.dumps({'input_posts':4}))
            for split,names in [('train',['a','empty']),('test',['test'])]:
                pd.DataFrame({'username':names}).to_csv(data / f'authors_{split}.csv',index=False)
            m = prepare(root)
            out = pd.read_csv(data / 'processed_v3/posts_clean.csv')
            self.assertEqual(out.source_post_id.tolist(),[1,4])
            self.assertEqual(out.body.tolist(),[normalize(posts[0][1])[0],posts[3][1]])
            self.assertEqual(m['summary']['new_removed_posts'],2)
            stats = pd.read_csv(data / 'processed_v3/authors_summary.csv').set_index('username')
            self.assertEqual(stats.loc['empty','clean_posts'],0)
            self.assertEqual(stats.loc['test','clean_posts'],1)


if __name__ == '__main__':
    unittest.main()
