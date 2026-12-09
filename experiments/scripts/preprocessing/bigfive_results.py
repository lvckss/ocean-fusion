"""Versioned, label-blind exclusion of explicit Big Five results only.

Apply to raw bodies of posts retained in v2, before URL anonymization. Keep
all unchanged v2 bodies verbatim. MBTI/enneagram self-reports remain allowed.
"""

import csv
import html
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from collections import Counter

import numpy as np
import pandas as pd

from features.tfidf import fingerprint
from preprocessing.preprocess import normalize

ROOT = Path(__file__).resolve().parents[1]
NUMBER = r'(?:100(?:\.0+)?|\d{1,2}(?:\.\d+)?|\.\d+)'
SCORES = re.compile(r'\b([OCEAN])\s*[:=：]\s*' + NUMBER + r'(?![\d.])\s*%?', re.I)
INVENTORY = re.compile(r'\b(?:big[ -]?(?:five|5)|ocean|IPIP(?:[- ]?NEO)?|NEO[- ]?(?:PI|FFI)|BFI(?:[- ]?2)?)\b', re.I)
PERSONAL_RESULTS = re.compile(r"\b(?:my|our)\b.{0,60}\b(?:results?|scores?)\b|\b(?:here|these|this)\b.{0,30}\b(?:my|our)\b.{0,30}\b(?:results?|scores?)\b", re.I | re.S)
NUMERIC_RESULT = re.compile(r'\b(?:scored?|results?|percentile)\b.{0,40}' + NUMBER + r'(?![\d.])\s*(?:%|percentile\b|percent\b|out of 100\b)', re.I)
ADJECTIVE_SCORE = re.compile(
    r'\bscored?\b.{0,20}' + NUMBER + r'\s*(?:%|percentile)?\s*(?:on|in|for|into)\s+(?:being\s+)?(?:neurotic|agreeable|conscientious|extroverted|extraverted)\b', re.I)
SLOAN_CODE = re.compile(r'\b[RS][LC][OU][AE][NI]\b')
SELF_TYPE = re.compile(r"\b(?:i\s+(?:am|got|scored|tested)|i['’]m|my\s+(?:type|result)\s*(?:is|:))\b", re.I)
NAMED_SCORE = re.compile(r'(agreeableness|openness|conscientiousness|extraversion|extroversion|neuroticism|neutroticism)\s*[:=：]\s*(?:very\s+)?(?:low|medium|high|moderate|' + NUMBER + r')', re.I)


def result_flags(body):
    text = html.unescape(body)
    flags = []
    hits = list(SCORES.finditer(text))
    named = {m.group(1).lower().replace('extroversion', 'extraversion').replace('neutroticism', 'neuroticism') for m in NAMED_SCORE.finditer(text)}
    if len(named) == 5 or (len(named) >= 3 and PERSONAL_RESULTS.search(text)):
        flags.append('explicit_named_trait_result_list')
    for i, match in enumerate(hits):
        near = [m for m in hits[i:] if m.end()-match.start() <= 500]
        letters = {m.group(1).upper() for m in near}
        if letters == set('OCEAN'):
            flags.append('complete_ocean_score_list'); break
        if len(letters) >= 3 and INVENTORY.search(text[max(0, match.start()-150):match.start()+650]):
            flags.append('partial_bigfive_score_list_with_context'); break
    inventory = list(INVENTORY.finditer(text))
    for match in inventory:
        local = text[max(0, match.start()-150):match.end()+200]
        if match.group().lower() == 'ocean' and not re.search(r'\b(?:test|personality|traits?)\b', local, re.I):
            continue
        # A discussion about tests/results alone is retained; own result/link or
        # a numeric reported result is required.
        if PERSONAL_RESULTS.search(local):
            flags.append('explicit_own_bigfive_results'); break
        if NUMERIC_RESULT.search(local):
            flags.append('numeric_bigfive_result'); break
    if ADJECTIVE_SCORE.search(text):
        flags.append('explicit_trait_adjective_score')
    codes = [m for m in SLOAN_CODE.finditer(text) if m.group() != 'SLOAN']
    for code in codes:
        before = text[max(0, code.start()-150):code.start()]
        prefix = list(re.finditer(r"\b(?:i\s+(?:am|got|scored|tested)|i['’]m|mine\s+is|my\s+(?:type|result)\s*(?:is|:))", before, re.I))
        own = False
        for match in prefix:
            tail = before[match.end():]
            if not re.search(r'[.!?\n]', tail) and not re.match(r'\s*(?:an?\s+)?not\b', tail, re.I):
                own = True
        standalone_result = code.start() < 12 and re.search(r'\b(?:results?|scored?|tested)\b', text[code.end():code.end()+120], re.I)
        if own or standalone_result:
            flags.append('explicit_bigfive_sloan_type'); break
    return sorted(set(flags))


def prepare(root=ROOT):
    root = Path(root); parent = root / 'data/processed_v2'; output = root / 'data/processed_v3'
    sources = [parent / 'posts_clean.csv', parent / 'authors_summary.csv', root / 'data/posts_v2.csv',
               root / 'data/authors_train.csv', root / 'data/authors_test.csv']
    signature = {'sources': [fingerprint(p) for p in sources], 'detector': fingerprint(Path(__file__)),
                 'scope': 'explicit Big Five results only; retain MBTI/enneagram including self-report', 'version': 3}
    if output.exists():
        manifest = json.loads((output / 'manifest.json').read_text())
        if manifest['signature'] != signature:
            raise ValueError('Existing v3 corpus has different inputs/rules')
        for name, digest in manifest['output_hashes'].items():
            assert fingerprint(output / name)['sha256'] == digest
        return manifest
    csv.field_size_limit(10**8)
    parent_summary = json.loads((parent / 'summary.json').read_text())
    retained = np.zeros(parent_summary['input_posts']+1, dtype=bool)
    with sources[0].open(newline='') as f:
        for row in csv.DictReader(f):
            retained[int(row['source_post_id'])] = True
    dropped, reductions = {}, {}
    with sources[2].open(newline='') as f:
        for post_id, row in enumerate(csv.DictReader(f), 1):
            if not retained[post_id]:
                continue
            flags = result_flags(row['body'])
            if flags:
                clean, urls, mentions = normalize(row['body'])
                dropped[post_id] = {'source_post_id': post_id, 'username': row['username'], 'reason': '|'.join(flags),
                                    'snippet': row['body'][:400]}
                reductions[post_id] = {'clean_words': len(clean.split()), 'posts_with_urls': int(urls > 0),
                                       'posts_with_mentions': int(mentions > 0), 'url_replacements': urls,
                                       'mention_replacements': mentions}
            if post_id % 500_000 == 0:
                print(f'Filtro Big Five v3: {post_id:,} filas revisadas', flush=True)
    work = Path(tempfile.mkdtemp(prefix='.processed-v3-', dir=output.parent))
    try:
        kept, per_author = Counter(), Counter()
        with sources[0].open(newline='') as source, (work / 'posts_clean.csv').open('w', newline='') as target:
            reader = csv.DictReader(source); writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if int(row['source_post_id']) in dropped:
                    per_author[row['username']] += 1
                else:
                    writer.writerow(row); kept[row['username']] += 1
        fields = ['source_post_id', 'username', 'reason', 'snippet']
        with (work / 'excluded_results.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(dropped.values())
        stats = pd.read_csv(sources[1]); stats['v3_removed_result_posts'] = stats.username.map(per_author).fillna(0).astype(int)
        stats['clean_posts'] -= stats.v3_removed_result_posts
        stats['excluded_unique_posts'] += stats.v3_removed_result_posts
        if 'selected_posts' in stats:
            stats = stats.drop(columns='selected_posts')
        by_name = {r.username: i for i, r in stats.iterrows()}
        for post_id, delta in reductions.items():
            i = by_name[dropped[post_id]['username']]
            for column, count in delta.items():
                stats.at[i, column] -= count
        assert (stats.clean_posts >= 0).all()
        assert stats.clean_posts.tolist() == [kept[name] for name in stats.username]
        stats.to_csv(work / 'authors_summary.csv', index=False)
        summary = {'rule_version': 3, 'scope': signature['scope'], 'v2_posts': int(retained.sum()),
                   'clean_posts': int(sum(kept.values())), 'new_removed_posts': len(dropped),
                   'affected_authors': sorted(per_author),
                   'reasons': dict(Counter(reason for r in dropped.values() for reason in r['reason'].split('|'))),
                   'by_split': {split: {'authors': int((stats.split == split).sum()),
                                        'clean_posts': int(stats.loc[stats.split == split, 'clean_posts'].sum()),
                                        'empty_authors': int(((stats.split == split) & (stats.clean_posts == 0)).sum()),
                                        'new_removed_posts': int(stats.loc[stats.split == split, 'v3_removed_result_posts'].sum())}
                                for split in ('train', 'test')},
                   'labels_not_consulted_by_filter': True, 'kept_body_and_order_identical_to_v2': True}
        (work / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        manifest = {'signature': signature, 'summary': summary, 'complete': True,
                    'output_hashes': {p.name: fingerprint(p)['sha256'] for p in work.iterdir()}}
        (work / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        os.rename(work, output)
    finally:
        if work.exists():
            shutil.rmtree(work)
    print(json.dumps(summary, indent=2), flush=True)
    return manifest


if __name__ == '__main__':
    prepare()
