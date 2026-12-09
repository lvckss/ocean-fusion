"""Audited author matrices around the unchanged companion extractor.

No target is passed to the extractor. The original columns are preserved;
zero-text rows are explicitly zeroed for the project's prior policy.
"""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np
import pandas as pd

from features import estilo
from features.tfidf import fingerprint, read_authors
from preprocessing.preprocess import EXCLUSION_RULES, normalize

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_SHA256 = '35ced6d72ceef4dc8af2b583ce7d9046f0e7e2db34906560d9857cb356d33880'
LEXICAL = [f'a_{k}' for k in estilo.LEX1] + [f'b_{k}' for k in estilo.LEX2]
COLUMNS = list(estilo.features('', 0))
WRITING = [k for k in COLUMNS if k not in LEXICAL]
GROUPS = {'writing19': WRITING, 'lexical66': LEXICAL, 'all85': COLUMNS,
          'volume2': ['loglen', 'logcnt'],
          'writing17': [k for k in WRITING if k not in ('loglen', 'logcnt')],
          'lexical57_no_mbti': [k for k in LEXICAL if k != 'a_mbti' and not k.startswith('b_mb_')]}

LEAK_PATTERNS = {
    'explicit_bigfive_current_rules': re.compile('|'.join(f'(?:{p.pattern})' for _, p in EXCLUSION_RULES), re.I),
    'other_bigfive_inventory': re.compile(r'\b(?:IPIP(?:[- ]?(?:NEO|50|100|120|300))?|NEO[- ]?(?:PI|FFI)|BFI[- ]?2?|HEXACO|SLOAN)\b', re.I),
    'ocean_with_result_context': re.compile(r'\bocean\b.{0,100}\b(?:test|score|result|personality)\b|\b(?:test|score|result|personality)\b.{0,100}\bocean\b', re.I | re.S),
    'multi_letter_numeric_scores': re.compile(r'\b[OCEAN]\s*[:=]\s*(?:100|\d{1,2})(?:\s*%?)', re.I),
    'mbti_self_report': re.compile(r"\b(?:i\s*(?:am|'m|’m)|my\s+(?:type|result)\s*(?:is|:))\s*(?:an?\s+)?[ie][ns][tf][jp]\b", re.I),
    'personality_test_result_discussion': re.compile(r'\b(?:personality|mbti|enneagram)\b.{0,100}\b(?:score[ds]?|results?|test)\b|\b(?:score[ds]?|results?)\b.{0,100}\b(?:personality|mbti|enneagram)\b', re.I | re.S),
}


def risk_flags(body):
    flags = []
    for name, pattern in LEAK_PATTERNS.items():
        hits = list(pattern.finditer(body))
        if hits and (name != 'multi_letter_numeric_scores' or len(hits) >= 3):
            flags.append(name)
    return flags


def contract_audit():
    """Analytic probes expose limitations rather than silently repairing them."""
    a = estilo.features('happy sad', 1)
    b = estilo.features('happy sad happy sad', 2)
    np.testing.assert_allclose([a[k] for k in LEXICAL], [b[k] for k in LEXICAL], atol=0, rtol=0)
    empty = estilo.features('', 0)
    body = 'I LOVE it! https://example.org/123 &gt; quote @alice'
    normalized, _, _ = normalize(body)
    before, after = estilo.features(body, 1), estilo.features(normalized, 1)
    return {'original_sha256': fingerprint(Path(estilo.__file__))['sha256'],
            'dimensions': {'lexical': len(LEXICAL), 'writing': len(WRITING), 'total': len(COLUMNS)},
            'lexical_denominator': 'max(number of whitespace-separated elements in truncated document, 1)',
            'lexical_frequencies_invariant_to_exact_text_repetition': True,
            'overlapping_categories_are_not_probabilities': True,
            'original_empty_nonzero': {k: float(v) for k, v in empty.items() if v != 0},
            'known_matching_examples': {
                'a_swear_on_assessment': float(estilo.features('assessment', 1)['a_swear']),
                'b_love_on_heart': float(estilo.features('<3', 1)['b_love']),
                'a_posemo_on_punctuation_joined_happy_happy': float(estilo.features('happy,happy', 1)['a_posemo'])},
            'preprocessing_probe': {'raw': body, 'normalized': normalized,
                                    'changed_features': {k: [float(before[k]), float(after[k])] for k in COLUMNS if before[k] != after[k]}},
            'limitations': [
                'a_swear matches prefixes such as assessment; the original behavior is retained.',
                'The word-boundary expression around <3 misses a standalone heart.',
                'Punctuation-joined words can yield frequencies above one with the whitespace denominator.',
                'URL and USER placeholders change counts, uppercase ratios and lengths.',
                'quote counts literal &gt; only; it is not a general Markdown quotation count.',
                'Only the first 5,000,000 characters are used; TTR uses the first 20,000 whitespace elements.',
                'The 19 writing statistics include two volume features and an original-count feature may exceed truncated content scope.',
                'MBTI self-report is a correlated questionnaire signal; it is not a direct Big Five target but requires separate interpretation.']}


def prepare(output_dir=None):
    output = Path(output_dir or ROOT / 'data/features_v2/estilo_original')
    assert fingerprint(Path(estilo.__file__))['sha256'] == ORIGINAL_SHA256, 'Original extractor changed'
    paths = [ROOT / 'data/processed_v2/posts_clean.csv', ROOT / 'data/authors_train.csv', ROOT / 'data/authors_test.csv']
    signature = {'sources': [fingerprint(p) for p in paths], 'extractor_sha256': ORIGINAL_SHA256,
                 'adapter_sha256': fingerprint(Path(__file__))['sha256'],
                 'separator': ' \n ', 'n_posts_orig': 'all clean posts before extractor character truncation',
                 'empty_features': 'explicit all-zero vector; predictions use corresponding training target mean', 'version': 1}
    if output.exists():
        old = json.loads((output / 'manifest.json').read_text())
        if old['signature'] != signature:
            raise ValueError('Estilo inputs/adapter changed; use a different output directory')
        for name, digest in old['output_hashes'].items():
            assert fingerprint(output / name)['sha256'] == digest
        return old
    train, test = read_authors(paths[1], 'train'), read_authors(paths[2], 'test')
    authors = train + test
    documents, counts, lengths = defaultdict(list), Counter(), Counter()
    flags, samples, risk_authors = Counter(), [], defaultdict(set)
    marker_counts = Counter(); separator_collisions = Counter()
    csv.field_size_limit(10**8)
    with paths[0].open(newline='') as f:
        for i, row in enumerate(csv.DictReader(f), 1):
            name, body = row['username'], row['body']
            counts[name] += 1
            extra = (3 if documents[name] else 0) + len(body)
            if lengths[name] < 5_000_000:
                documents[name].append(body[:max(5_000_000-lengths[name]-(3 if documents[name] else 0), 0)])
            lengths[name] += extra
            marker_counts['url_markers'] += body.count('<URL>')
            marker_counts['user_markers'] += body.count('<USER>')
            separator_collisions[name] += body.count(' \n ')
            for flag in risk_flags(body):
                flags[flag] += 1; risk_authors[flag].add(name)
                if sum(s['flag'] == flag for s in samples) < 12:
                    pattern = LEAK_PATTERNS[flag]
                    match = pattern.search(body)
                    start = max(match.start()-80, 0)
                    samples.append({'flag': flag, 'source_post_id': int(row['source_post_id']),
                                    'username': name, 'snippet': body[start:start+300]})
            if i % 500_000 == 0:
                print(f'Estilo: {i:,} posts auditados', flush=True)
    X, rows = [], []
    for i, author in enumerate(authors):
        name = author['username']
        doc = ' \n '.join(documents[name])[:5_000_000]
        values = estilo.features(doc, counts[name])
        assert list(values) == COLUMNS and np.isfinite(list(values.values())).all()
        vector = np.array([values[k] for k in COLUMNS], dtype=np.float64)
        if not counts[name]:
            vector[:] = 0
        X.append(vector)
        rows.append({'username': name, 'split': author['source_split'], 'clean_posts': counts[name],
                     'full_clean_characters_with_separators': lengths[name], 'used_characters': len(doc),
                     'truncated': lengths[name] > 5_000_000,
                     'in_post_separator_collisions': separator_collisions[name]})
        if (i+1) % 200 == 0:
            print(f'Estilo: {i+1}/{len(authors)} autores extraídos', flush=True)
    X = np.asarray(X)
    output.mkdir(parents=True)
    for split, part in [('train', slice(0, len(train))), ('test', slice(len(train), None))]:
        np.save(output / f'X_{split}.npy', X[part])
        pd.DataFrame(rows[part]).to_csv(output / f'rows_{split}.csv', index=False)
    (output / 'columns.json').write_text(json.dumps({'columns': COLUMNS, 'groups': GROUPS}, indent=2)+'\n')
    audit = contract_audit()
    audit.update({'risk_candidate_posts': dict(flags),
                  'risk_candidate_authors': {k: len(v) for k, v in risk_authors.items()},
                  'risk_candidates_are_not_confirmed_target_leaks': True,
                  'corpus_was_not_refiltered_from_these_flags': True,
                  'normalization_markers_in_clean_corpus': dict(marker_counts),
                  'truncated_authors': [r['username'] for r in rows if r['truncated']],
                  'authors_with_ambiguous_embedded_separator': sum(r['in_post_separator_collisions'] > 0 for r in rows),
                  'empty_train': int(sum(r['clean_posts'] == 0 for r in rows[:len(train)])),
                  'empty_test': int(sum(r['clean_posts'] == 0 for r in rows[len(train):]))})
    (output / 'audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False)+'\n')
    pd.DataFrame(samples, columns=['flag', 'source_post_id', 'username', 'snippet']).to_csv(output / 'risk_examples.csv', index=False)
    profile = pd.DataFrame({'feature': COLUMNS, 'group': ['lexical' if c in LEXICAL else 'writing' for c in COLUMNS],
                            'train_nonzero': (X[:len(train)] != 0).sum(0), 'train_min': X[:len(train)].min(0),
                            'train_max': X[:len(train)].max(0), 'train_std': X[:len(train)].std(0)})
    profile.to_csv(output / 'feature_profile.csv', index=False)
    manifest = {'signature': signature, 'n_train': len(train), 'n_test': len(test), 'dimensions': 85,
                'groups': GROUPS, 'audit': audit, 'complete': True,
                'output_hashes': {p.name: fingerprint(p)['sha256'] for p in output.iterdir() if p.is_file()}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Estilo guardado:', output, flush=True)
    return manifest


if __name__ == '__main__':
    prepare()
