"""Original manual features on the common v3 corpus and controlled fixes.

No columns or dictionaries are expanded. Unaffected authors reuse their exact
v2 original vector; affected authors are recomputed from v3 text. The original
companion source is never edited. Corrections are evaluated independently.
"""

import csv
import json
from pathlib import Path
import re
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict, Counter

import numpy as np
import pandas as pd

from features import estilo
from features.estilo_dataset import COLUMNS, GROUPS, LEXICAL, ORIGINAL_SHA256
from features.tfidf import WORD_PATTERN, fingerprint

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ['original', 'markers', 'regex', 'tokenization', 'combined']
SWear = re.compile(r'\b(?:fuck\w*|shit\w*|damn(?:ed|ing)?|bitch\w*|ass(?:es|hole\w*)?|crap|hell|wtf)\b')
LOVE = re.compile(r'\b(?:love|loved|loving|lovely)\b|(?<!\w)<3(?!\w)')
TOKENS = re.compile(WORD_PATTERN)


def corrected_vectors(doc, original):
    d = doc[:5_000_000]; low = d.lower()
    original = np.asarray(original, dtype=np.float64)
    result = {v: original.copy() for v in VARIANTS}
    if not d:
        return {v: np.zeros(85) for v in VARIANTS}
    n = max(len(d), 1); white = low.split(); old_w = max(len(white), 1)
    tokens = TOKENS.findall(low); word_w = max(len(tokens), 1)
    marker_url, marker_user = d.count('<URL>'), d.count('<USER>')
    upper_words = len(re.findall(r'\b[A-Z]{3,}\b', d))
    for variant in VARIANTS[1:]:
        vector = result[variant]
        regex_fix = variant in ('regex', 'combined')
        token_fix = variant in ('tokenization', 'combined')
        markers_fix = variant in ('markers', 'combined')
        divisor = word_w if token_fix else old_w
        if token_fix:
            for col in LEXICAL:
                # The original has integer event counts / whitespace elements.
                count = int(round(original[COLUMNS.index(col)] * old_w))
                vector[COLUMNS.index(col)] = count / divisor
            vector[COLUMNS.index('wlen')] = sum(map(len, tokens)) / divisor
            vector[COLUMNS.index('ttr')] = len(set(tokens[:20000])) / max(min(len(tokens), 20000), 1)
            vector[COLUMNS.index('lowi')] = len(re.findall(r'\bi\b', d)) / divisor
            vector[COLUMNS.index('emo')] = len(re.findall(r'[:;]-?[)(dp]', low)) / divisor
            vector[COLUMNS.index('allcaps')] = upper_words / divisor
        if regex_fix:
            vector[COLUMNS.index('a_swear')] = len(SWear.findall(low)) / divisor
            vector[COLUMNS.index('b_love')] = len(LOVE.findall(low)) / divisor
        if markers_fix:
            vector[COLUMNS.index('url')] = marker_url / len(d.split(' \n '))
            vector[COLUMNS.index('caps')] = max(original[COLUMNS.index('caps')] - (3*marker_url+4*marker_user)/n, 0)
            vector[COLUMNS.index('allcaps')] = max(upper_words-marker_url-marker_user, 0) / divisor
    assert all(np.isfinite(vector).all() for vector in result.values())
    return result


def extract_author(task):
    index, doc, n_posts, original, recompute = task
    if recompute:
        original = np.array(list(estilo.features(doc, n_posts).values()), dtype=np.float64) if n_posts else np.zeros(85)
    return index, corrected_vectors(doc, original)


def prepare(root=ROOT, workers=4):
    root = Path(root); output = root / 'data/features_v3/estilo'
    parent = root / 'data/features_v2/estilo_original'
    corpus = root / 'data/processed_v3'
    assert fingerprint(root / 'features/estilo.py')['sha256'] == ORIGINAL_SHA256
    signature = {'corpus': fingerprint(corpus / 'manifest.json'), 'original_vectors': fingerprint(parent / 'manifest.json'),
                 'original_extractor_sha256': ORIGINAL_SHA256, 'corrections': fingerprint(Path(__file__)),
                 'n_posts_orig': 'all v3 clean posts before original 5M character cap', 'variants': VARIANTS}
    if output.exists():
        manifest = json.loads((output / 'manifest.json').read_text())
        assert manifest['signature'] == signature
        for name, digest in manifest['output_hashes'].items():
            assert fingerprint(output / name)['sha256'] == digest
        return manifest
    original_manifest = json.loads((parent / 'manifest.json').read_text())
    for name in ('X_train.npy', 'X_test.npy', 'rows_train.csv', 'rows_test.csv'):
        assert fingerprint(parent / name)['sha256'] == original_manifest['output_hashes'][name]
    rows = pd.concat([pd.read_csv(parent / f'rows_{s}.csv') for s in ('train', 'test')], ignore_index=True)
    old = np.concatenate([np.load(parent / f'X_{s}.npy') for s in ('train', 'test')])
    stats = pd.read_csv(corpus / 'authors_summary.csv').set_index('username')
    affected = set(json.loads((corpus / 'summary.json').read_text())['affected_authors'])
    parts, sizes, counts = defaultdict(list), defaultdict(int), Counter()
    csv.field_size_limit(10**8)
    with (corpus / 'posts_clean.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            name, body = row['username'], row['body']; counts[name] += 1
            if sizes[name] < 5_000_000:
                part = (' \n ' if parts[name] else '') + body
                part = part[:5_000_000-sizes[name]]
                parts[name].append(part); sizes[name] += len(part)
    assert [counts[name] for name in rows.username] == stats.loc[rows.username, 'clean_posts'].tolist()
    matrices = {v: np.zeros_like(old) for v in VARIANTS}
    def tasks():
        for i, row in rows.iterrows():
            if row.username not in affected:
                assert row.clean_posts == counts[row.username]
            yield i, ''.join(parts.pop(row.username, [])), counts[row.username], old[i], row.username in affected
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, (i, vectors) in enumerate(pool.map(extract_author, tasks(), chunksize=4), 1):
            for variant, vector in vectors.items():
                matrices[variant][i] = vector
            if done % 200 == 0:
                print(f'Estilo v3 y correcciones: {done}/{len(rows)} autores', flush=True)
    untouched = ~rows.username.isin(affected).to_numpy()
    np.testing.assert_array_equal(matrices['original'][untouched], old[untouched])
    n_train = int((rows.split == 'train').sum())
    output.mkdir(parents=True)
    for variant, matrix in matrices.items():
        for split, part in [('train', slice(0, n_train)), ('test', slice(n_train, None))]:
            np.save(output / f'X_{variant}_{split}.npy', matrix[part])
    for split in ('train', 'test'):
        frame = rows[rows.split == split].copy()
        frame['clean_posts_v2'] = frame.clean_posts
        frame['clean_posts'] = frame.username.map(counts).fillna(0).astype(int)
        frame.to_csv(output / f'rows_{split}.csv', index=False)
    groups = {**GROUPS, 'all76_no_mbti': [c for c in COLUMNS if c != 'a_mbti' and not c.startswith('b_mb_')]}
    (output / 'columns.json').write_text(json.dumps({'columns': COLUMNS, 'groups': groups}, indent=2)+'\n')
    manifest = {'signature': signature, 'complete': True, 'n_train': n_train, 'n_test': len(rows)-n_train,
                'dimension': 85, 'groups': groups, 'variants': VARIANTS, 'original_extractor_unchanged': True,
                'unaffected_original_rows_reused_bitwise': int(untouched.sum()), 'affected_rows_recomputed': len(affected),
                'corrections_do_not_add_features_or_words': True,
                'output_hashes': {p.name: fingerprint(p)['sha256'] for p in output.iterdir()}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Características v3 preparadas:', output, flush=True)
    return manifest


if __name__ == '__main__':
    prepare()
