#!/usr/bin/env python3
"""Conservative, label-independent preprocessing of the Reddit Big Five corpus."""

import argparse
import csv
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]
TRAITS = (
    'agreeableness', 'openness', 'conscientiousness',
    'extraversion', 'neuroticism',
)
POST_FIELDS = ['source_post_id', 'username', 'body']
EXCLUSION_FIELDS = ['source_post_id', 'username', 'reason', 'duplicate_of']
RULE_VERSION = 2

# These are explicit local rules inspired by the report, not its original detector.
# Filtering a whole post is deliberately conservative, and may remove legitimate text.
EXCLUSION_RULES = (
    ('trait_mention', re.compile(
        r'\b(?:agreeableness|openness|conscientiousness|extraversion|extroversion|'
        r'neuroticism|emotional[\s-]+(?:stability|instability))\b', re.I)),
    ('big_five_mention', re.compile(r'\bbig[\s-]*(?:five|5)\b', re.I)),
    ('assessment_result_url', re.compile(
        r'(?:openpsychometrics\.org/(?:results|tests)|'
        r'personalitytest\.net|understandmyself\.com|16personalities\.com)', re.I)),
)
URL_RE = re.compile(
    r'\b(?:https?://|www\.|(?:old\.|new\.)?reddit\.com/)[^\s<>"\']+', re.I)
MENTION_RE = re.compile(
    r'(?<![\w/@])(?:/?u/[A-Za-z0-9_-]+|@[A-Za-z0-9_-]+)(?![\w-])', re.I)


def exclusion_reason(text):
    for reason, pattern in EXCLUSION_RULES:
        if pattern.search(text):
            return reason
    return None


def normalize(text):
    """Preserve all other text, including whitespace, case and punctuation."""
    def replace_url(match):
        value = match.group()
        url = value.rstrip('.,!?;:)]}')
        return '<URL>' + value[len(url):]

    text, urls = URL_RE.subn(replace_url, text)
    text, mentions = MENTION_RE.subn('<USER>', text)
    return text, urls, mentions


def fingerprint(path):
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    return {'file': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': digest}


def load_authors(data_dir):
    authors = {}
    missing = {}
    for split in ('train', 'test'):
        with (data_dir / f'authors_{split}.csv').open(
                newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            if not {'username', *TRAITS}.issubset(reader.fieldnames or []):
                raise ValueError(f'Invalid columns in authors_{split}.csv')
            missing[split] = Counter({trait: 0 for trait in TRAITS})
            for row in reader:
                username = row['username']
                if not username or username in authors:
                    raise ValueError(f'Empty or duplicated author: {username!r}')
                authors[username] = split
                for trait in TRAITS:
                    missing[split][trait] += row[trait] == ''
    return authors, missing


def sample_priority(seed, username, source_post_id):
    value = json.dumps([seed, username, source_post_id], ensure_ascii=True).encode()
    return int.from_bytes(hashlib.blake2b(value, digest_size=16).digest(), 'big')


def sample_posts(clean_path, output_path, limit, seed):
    """Uniform pseudorandom priorities; keep only IDs in memory, not post bodies."""
    heaps = {}
    with clean_path.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            username = row['username']
            post_id = int(row['source_post_id'])
            candidate = (-sample_priority(seed, username, post_id), -post_id)
            heap = heaps.setdefault(username, [])
            if len(heap) < limit:
                heapq.heappush(heap, candidate)
            elif candidate > heap[0]:
                heapq.heapreplace(heap, candidate)
    selected = {-post_id for heap in heaps.values() for _, post_id in heap}
    counts = Counter()
    with clean_path.open(newline='', encoding='utf-8') as source, output_path.open(
            'w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=POST_FIELDS)
        writer.writeheader()
        for row in csv.DictReader(source):
            if int(row['source_post_id']) in selected:
                writer.writerow(row)
                counts[row['username']] += 1
    return counts


def run(data_dir, output_dir, max_posts=0, seed=20261207, progress_every=250000):
    csv.field_size_limit(10**8)
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    if max_posts < 0:
        raise ValueError('max_posts must be non-negative')
    if output_dir.exists():
        raise FileExistsError(f'Output already exists; choose a new directory: {output_dir}')
    sources = [data_dir / 'posts_v2.csv'] + [
        data_dir / f'authors_{split}.csv' for split in ('train', 'test')]
    source_fingerprints = [fingerprint(p) for p in sources]
    authors, missing = load_authors(data_dir)
    per_author = {name: Counter() for name in authors}
    seen = {name: {} for name in authors}
    totals = Counter()
    reasons = Counter()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.preprocessing-', dir=output_dir.parent))
    started = time.monotonic()
    try:
        clean_path = work / 'posts_clean.csv'
        with sources[0].open(newline='', encoding='utf-8-sig') as source, \
                clean_path.open('w', newline='', encoding='utf-8') as clean, \
                (work / 'excluded_posts.csv').open('w', newline='', encoding='utf-8') as excluded:
            reader = csv.DictReader(source)
            if reader.fieldnames != ['username', 'body']:
                raise ValueError(f'Unexpected post columns: {reader.fieldnames}')
            writer = csv.DictWriter(clean, fieldnames=POST_FIELDS)
            writer.writeheader()
            audit = csv.DictWriter(excluded, fieldnames=EXCLUSION_FIELDS)
            audit.writeheader()
            for post_id, row in enumerate(reader, 1):
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f'Malformed CSV record {post_id}')
                username, body = row['username'], row['body']
                if username not in authors:
                    raise ValueError(f'Unknown author in record {post_id}: {username!r}')
                stats = per_author[username]
                totals['input_posts'] += 1
                stats['input_posts'] += 1
                digest = hashlib.blake2b(body.encode('utf-8'), digest_size=16).digest()
                first = seen[username].get(digest)
                reason = None
                if first is not None:
                    reason = 'duplicate_within_author'
                    stats['duplicate_posts'] += 1
                else:
                    seen[username][digest] = post_id
                    if not body.strip():
                        reason = 'empty_text'
                    else:
                        reason = exclusion_reason(body)
                    if reason:
                        stats['excluded_unique_posts'] += 1
                if reason:
                    reasons[reason] += 1
                    audit.writerow({'source_post_id': post_id, 'username': username,
                                    'reason': reason, 'duplicate_of': first or ''})
                else:
                    normalized, urls, mentions = normalize(body)
                    writer.writerow({'source_post_id': post_id,
                                     'username': username, 'body': normalized})
                    stats['clean_posts'] += 1
                    stats['posts_with_urls'] += bool(urls)
                    stats['posts_with_mentions'] += bool(mentions)
                    stats['url_replacements'] += urls
                    stats['mention_replacements'] += mentions
                    stats['clean_words'] += len(normalized.split())
                    totals['clean_posts'] += 1
                if progress_every and post_id % progress_every == 0:
                    print(f'{post_id:,} read; {totals["clean_posts"]:,} kept', flush=True)
        del seen
        sample_name = None
        selected = Counter()
        if max_posts:
            print(f'Sampling up to {max_posts:,} posts per author...', flush=True)
            sample_name = f'posts_sample_{max_posts}.csv'
            selected = sample_posts(clean_path, work / sample_name, max_posts, seed)
            for username in authors:
                if selected[username] != min(max_posts, per_author[username]['clean_posts']):
                    raise AssertionError(f'Incorrect sample size: {username}')

        fields = ['username', 'split', 'input_posts', 'duplicate_posts',
                  'duplicate_rate', 'excluded_unique_posts', 'clean_posts',
                  'posts_with_urls', 'posts_with_mentions', 'url_replacements',
                  'mention_replacements', 'clean_words']
        if max_posts:
            fields.append('selected_posts')
        with (work / 'authors_summary.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for username, split in authors.items():
                stats = per_author[username]
                row = {field: stats[field] for field in fields}
                row.update(username=username, split=split,
                           duplicate_rate=(stats['duplicate_posts'] / stats['input_posts']
                                           if stats['input_posts'] else 0))
                if max_posts:
                    row['selected_posts'] = selected[username]
                writer.writerow(row)

        by_split = {}
        for split in ('train', 'test'):
            names = [name for name in authors if authors[name] == split]
            by_split[split] = {
                'authors': len(names),
                'input_posts': sum(per_author[n]['input_posts'] for n in names),
                'clean_posts': sum(per_author[n]['clean_posts'] for n in names),
                'authors_without_input_posts': sum(not per_author[n]['input_posts'] for n in names),
                'authors_without_clean_posts': sum(not per_author[n]['clean_posts'] for n in names),
                'authors_newly_without_posts': [n for n in names if
                    per_author[n]['input_posts'] and not per_author[n]['clean_posts']],
                'missing_labels': dict(missing[split]),
            }
            if max_posts:
                by_split[split]['sample_posts'] = sum(selected[n] for n in names)
        if totals['input_posts'] != totals['clean_posts'] + sum(reasons.values()):
            raise AssertionError('Input/output counts do not reconcile')
        if [fingerprint(p) for p in sources] != source_fingerprints:
            raise RuntimeError('Source files changed during preprocessing')
        summary = {
            'rule_version': RULE_VERSION,
            'removed_rules_since_v1': ['inventory_mention', 'personality_assessment_mention'],
            'input_files': source_fingerprints,
            'input_posts': totals['input_posts'],
            'clean_posts': totals['clean_posts'],
            'excluded_posts': sum(reasons.values()),
            'exclusions_by_reason': dict(reasons),
            'normalization': {key: sum(stats[key] for stats in per_author.values()) for key in
                              ('posts_with_urls', 'posts_with_mentions',
                               'url_replacements', 'mention_replacements')},
            'by_split': by_split,
            'rules': [{'reason': reason, 'pattern': pattern.pattern}
                      for reason, pattern in EXCLUSION_RULES],
            'deduplication': 'BLAKE2b-128 of original body, within each author, before filtering',
            'exclusion_order': ['duplicate_within_author', 'empty_text'] +
                              [reason for reason, _ in EXCLUSION_RULES],
            'sample': {'file': sample_name, 'max_posts_per_author': max_posts or None,
                       'seed': seed if max_posts else None,
                       'posts': sum(selected.values()) if max_posts else None,
                       'method': 'Uniform pseudorandom priorities, without replacement; '
                                 'independent of labels and traits' if max_posts else None},
            'source_post_id': '1-based CSV data record number, excluding header; not a timestamp or feature',
            'limitations': [
                'Whole-post exclusion can remove legitimate personality discussions.',
                'Rules do not guarantee detection of every questionnaire disclosure.',
                'No language, minimum-length, semantic-relevance or trait-balancing filter.',
                'URLs and mentions are normalized using heuristics.',
                'Hash collisions in deduplication are theoretically possible.',
            ],
            'elapsed_seconds': round(time.monotonic() - started, 2),
        }
        (work / 'summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.rename(work, output_dir)
        print(json.dumps({key: summary[key] for key in
                          ('input_posts', 'clean_posts', 'excluded_posts', 'exclusions_by_reason',
                           'sample', 'elapsed_seconds')}, ensure_ascii=False, indent=2), flush=True)
        print(f'Output: {output_dir}', flush=True)
        return summary
    finally:
        if work.exists():
            shutil.rmtree(work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data' / f'processed_v{RULE_VERSION}')
    parser.add_argument('--max-posts', type=int, default=0,
                        help='Also create a random sample capped per author; 0 disables it')
    parser.add_argument('--seed', type=int, default=20261207)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.max_posts, args.seed)


if __name__ == '__main__':
    main()
