"""Label masks, author order, fixed folds and label-blind text rules.

Read the versioned processed_v3 corpus for existing experiments. normalize and
result_flags retain their current semantics; these helpers alone do not rebuild
the historical deduplication/review pipeline.
"""

from collections import Counter
import csv
import html
from pathlib import Path
import re

import numpy as np
from sklearn.model_selection import KFold

SEED = 20261125
N_FOLDS = 5

TRAITS = ['agreeableness', 'openness', 'conscientiousness', 'extraversion', 'neuroticism']


def read_authors(path, split):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'username', *TRAITS}.issubset(reader.fieldnames or []):
            raise ValueError(f'Invalid author columns: {path}')
        result = []
        for source_index, row in enumerate(reader):
            labels = [float(row[t]) if row[t] != '' else float('nan') for t in TRAITS]
            if any(not np.isnan(v) and not 0 <= v <= 100 for v in labels):
                raise ValueError(f'Invalid labels for {row["username"]}')
            if split == 'test' and not all(np.isnan(v) for v in labels):
                raise ValueError('Test labels must be absent')
            result.append({'username': row['username'], 'source_split': split,
                           'source_author_row': source_index, 'labels': labels})
    return result


def load_documents(posts_path, authors, progress=False):
    """One document per author, in the supplied author order, including empty ones."""
    usernames = [a['username'] for a in authors]
    if any(not u for u in usernames) or len(set(usernames)) != len(usernames):
        raise ValueError('Author names must be nonempty and unique across train and test')
    buckets = {u: [] for u in usernames}
    counts, words = Counter(), Counter()
    csv.field_size_limit(10**8)
    with Path(posts_path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'username', 'body'}.issubset(reader.fieldnames or []):
            raise ValueError('Post CSV must have username and body columns')
        for i, row in enumerate(reader, 1):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'Malformed post record {i}')
            username, body = row['username'], row['body']
            if username not in buckets:
                raise ValueError(f'Unknown post author: {username!r}')
            if not body.strip():
                raise ValueError('Use the preprocessed corpus: found an empty post')
            buckets[username].append(body)
            counts[username] += 1
            words[username] += len(body.split())
            if progress and i % 500000 == 0:
                print(f'Loaded {i:,} posts', flush=True)
    documents, stats = [], []
    for username in usernames:
        text = '\n'.join(buckets.pop(username))
        documents.append(text)
        stats.append({'post_count': counts[username], 'word_count': words[username],
                      'char_count': len(text)})
    return documents, stats


def assign_folds(n_authors, n_splits=5, seed=20261125):
    assignments = np.empty(n_authors, dtype=np.int32)
    for fold, (_, validation) in enumerate(
            KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n_authors))):
        assignments[validation] = fold
    return assignments

URL_RE = re.compile(
    r'\b(?:https?://|www\.|(?:old\.|new\.)?reddit\.com/)[^\s<>"\']+', re.I)


MENTION_RE = re.compile(
    r'(?<![\w/@])(?:/?u/[A-Za-z0-9_-]+|@[A-Za-z0-9_-]+)(?![\w-])', re.I)


def normalize(text):
    """Preserve all other text, including whitespace, case and punctuation."""
    def replace_url(match):
        value = match.group()
        url = value.rstrip('.,!?;:)]}')
        return '<URL>' + value[len(url):]

    text, urls = URL_RE.subn(replace_url, text)
    text, mentions = MENTION_RE.subn('<USER>', text)
    return text, urls, mentions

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
