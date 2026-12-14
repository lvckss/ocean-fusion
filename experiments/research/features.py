"""Deterministic, label-free features and training-only audit batches."""
import ast
import csv
import hashlib
import itertools
from pathlib import Path
import re

import numpy as np

from bigfive.corpus import normalize, result_flags
from experiments.autonomy.run import atomic
from experiments.research.protocol import ProtocolViolation, file_hash

TYPES = tuple(''.join(x) for x in itertools.product('ie', 'ns', 'tf', 'jp'))
TYPE = re.compile(r'\b([ie][ns][tf][jp])s?\b', re.I)
SELF_TYPE = re.compile(r"\b(?:i\s+am|i['’]m|my\s+(?:personality\s+)?type\s+(?:is|:)\s*|as\s+an?)\s+(?:an?\s+)?([ie][ns][tf][jp])\b|\b([ie][ns][tf][jp])\s+here\b", re.I)
SELF_SELECT = re.compile(r"\b(?:i am|i['’]m|im|i feel|i felt|i tend|i usually|i always|i never|my personality|introvert\w*|extrovert\w*|personality|anxiety|i hate|i love|i like|myself)\b", re.I)
THIRD_PARTY = re.compile(r"\b(?:my|his|her|their)\s+(?:friend|partner|wife|husband|boyfriend|girlfriend|mother|father)\b.{0,50}(?:say|said|wrote|quote)", re.I)
INTRO = re.compile(r"\bi(?:['’]m| am)\s+(?:an?\s+)?introvert(?:ed)?\b", re.I)
EXTRO = re.compile(r"\bi(?:['’]m| am)\s+(?:an?\s+)?(?:extrovert|extravert)(?:ed)?\b", re.I)


def mbti_counts(body):
    """Own audited variant: never claim reconstruction of Alejandro's missing module."""
    mentions = np.zeros(16, dtype=np.int64)
    self_counts = np.zeros(16, dtype=np.int64)
    for match in TYPE.finditer(body):
        mentions[TYPES.index(match[1].lower())] += 1
    for match in SELF_TYPE.finditer(body):
        line_start = body.rfind('\n', 0, match.start()) + 1
        prefix = body[line_start:match.start()]
        if prefix.lstrip().startswith('>') or THIRD_PARTY.search(prefix[-100:]):
            continue
        # A quoted first-person declaration is not the author's declaration.
        if prefix.count('"') % 2 or prefix.count('“') > prefix.count('”'):
            continue
        kind = (match[1] or match[2]).lower()
        self_counts[TYPES.index(kind)] += 1
    return {'mentions': mentions, 'self': self_counts,
            'intro_extro': np.asarray([len(INTRO.findall(body)), len(EXTRO.findall(body))])}


def mbti_axes(counts):
    counts = np.asarray(counts)
    if counts.shape[-1] != 16 or np.any(counts < 0):
        raise ProtocolViolation('Expected 16 nonnegative MBTI counts')
    axes, observed, balanced, total = [], [], [], []
    for pos, (positive, negative) in enumerate(('ie', 'ns', 'tf', 'jp')):
        a = counts[..., [i for i, t in enumerate(TYPES) if t[pos] == positive]].sum(-1)
        b = counts[..., [i for i, t in enumerate(TYPES) if t[pos] == negative]].sum(-1)
        axes.append((a-b)/(a+b+1)); observed.append((a+b)>0)
        balanced.append((a == b) & ((a+b)>0)); total.append(a+b)
    return {'axes': np.stack(axes, -1), 'observed': np.stack(observed, -1),
            'balanced': np.stack(balanced, -1), 'evidence_count': np.stack(total, -1)}


def mbti_representations(self_counts, mention_counts, intro_extro):
    S, M = mbti_axes(self_counts), mbti_axes(mention_counts)
    s = np.c_[S['axes'], S['observed'], S['balanced'], np.log1p(S['evidence_count'])]
    m = np.c_[M['axes'], M['observed'], M['balanced'], np.log1p(M['evidence_count'])]
    ie = np.asarray(intro_extro)
    fifth = np.c_[(ie[:, 0]-ie[:, 1])/np.maximum(ie.sum(1), 1), ie.sum(1)>0]
    return {'M1': np.c_[S['observed'], M['observed'], np.log1p(self_counts.sum(1)), np.log1p(mention_counts.sum(1))],
            'M2': s, 'M3': m, 'M4': np.c_[s, m],
            'M5': np.c_[s, m, np.log1p(mention_counts)], 'M6': np.c_[s, m, fifth]}


def safe_pattern_source(source):
    """Read only literal pattern expressions; never import a training script."""
    env = {}
    def literal(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return literal(node.left) + literal(node.right)
        if isinstance(node, ast.Dict):
            return {literal(k): literal(v) for k, v in zip(node.keys, node.values)}
        raise ProtocolViolation('Unsupported expression in external pattern source')
    for node in ast.parse(Path(source).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ('I_AM', 'PATRONES'):
                env[name] = literal(node.value)
    if len(env.get('PATRONES', {})) != 15:
        raise ProtocolViolation('Expected Alejandro 15-family pattern dictionary')
    return env['PATRONES']


def statistical_pooling(means, seconds, counts):
    means, seconds, counts = np.asarray(means), np.asarray(seconds), np.asarray(counts)
    if means.shape != seconds.shape or means.ndim != 2 or counts.shape != (len(means),):
        raise ProtocolViolation('Incompatible author moments/counts')
    if not np.isfinite(means).all() or not np.isfinite(seconds).all() or np.any(counts < 0):
        raise ProtocolViolation('Invalid moments')
    variance = seconds-means**2
    if np.min(variance, initial=0) < -1e-8:
        raise ProtocolViolation('Inconsistent second moments')
    sigma = np.sqrt(np.maximum(variance, 0))
    sigma[counts <= 1] = 0
    mean = means.copy(); mean[counts == 0] = 0
    return {'S0': mean, 'S1': sigma, 'S2': np.c_[mean, sigma],
            'S3': np.c_[mean, sigma, np.log1p(counts), counts>0]}


def author_features(posts_path, usernames, patterns, destination):
    """One streaming pass; no encoders or fitted population transformations."""
    from bigfive.mil import atomic_numpy
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    lookup = {name: i for i, name in enumerate(usernames)}
    if len(lookup) != len(usernames):
        raise ProtocolViolation('Duplicate authors')
    counts = np.zeros(len(usernames), np.int64)
    self_counts = np.zeros((len(usernames),16), np.int64); mention_counts = np.zeros_like(self_counts)
    intro_extro = np.zeros((len(usernames),2), np.int64)
    auto = np.zeros((len(usernames),len(patterns)), np.int64)
    compiled = [re.compile(p, re.I) for p in patterns.values()]
    csv.field_size_limit(10**8)
    with Path(posts_path).open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['username'] not in lookup:
                raise ProtocolViolation('Unknown post author')
            a = lookup[row['username']]; body = row['body']; values = mbti_counts(body)
            counts[a] += 1; self_counts[a] += values['self']; mention_counts[a] += values['mentions']
            intro_extro[a] += values['intro_extro']
            if re.search(r'\b(?:i|my)\b', body, re.I):
                auto[a] += np.asarray([bool(p.search(body)) for p in compiled], dtype=np.int64)
    blocks = mbti_representations(self_counts, mention_counts, intro_extro)
    blocks.update({'autodesc_counts': np.log1p(auto), 'autodesc_presence': (auto>0).astype(float),
                   'autodesc_rates': auto/np.maximum(counts[:,None],1), 'volume': np.c_[np.log1p(counts), counts>0],
                   'self_type_counts': self_counts, 'mention_type_counts': mention_counts,
                   'intro_extro_counts': intro_extro, 'post_counts': counts})
    for name, array in blocks.items():
        atomic_numpy(destination/f'{name}.npy', array)
    atomic(destination/'manifest.json', {'complete': True, 'source': file_hash(posts_path),
           'authors': list(usernames), 'patterns': patterns, 'extractor': 'own-mbti-rules-v1-not-exact-Alejandro',
           'post_encoder_inference': False, 'normalization_fitted': False,
           'files': {name: file_hash(destination/f'{name}.npy') for name in blocks}})
    return blocks


def deterministic_sample(rows, count, namespace):
    return sorted(rows, key=lambda row: hashlib.sha256(f"{namespace}:{row['sample_id']}".encode()).digest())[:count]


def prepare_corpus_review(root, output):
    """Generate blinded TRAIN-only review; never restore text without its quality gate."""
    root, output = Path(root), Path(output); output.mkdir(parents=True, exist_ok=True)
    with (root/'data/authors_train.csv').open() as stream:
        train = {r['username'] for r in csv.DictReader(stream)}
    reasons = {}
    with (root/'data/processed_v2/excluded_posts.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['reason'] in ('trait_mention','big_five_mention','assessment_result_url') and row['username'] in train:
                reasons[int(row['source_post_id'])] = row['reason']
    known = set()
    with (root/'data/processed_v3/excluded_results.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['username'] in train:
                known.add(int(row['source_post_id']))
    groups = {'retained': [], 'broad_exclusion': [], 'mbti_restorable': [], 'suspected_result': []}
    csv.field_size_limit(10**8)
    def sample_row(post_id, body, group):
        return {'sample_id': f'{group}:{post_id}', 'source_post_id': post_id, 'group': group,
                'body': body, 'body_sha256': hashlib.sha256(body.encode()).hexdigest()}
    with (root/'data/posts_v2.csv').open(newline='') as stream:
        for post_id, row in enumerate(csv.DictReader(stream), 1):
            if row['username'] not in train or (post_id not in reasons and post_id not in known):
                continue
            body = row['body']; flags = result_flags(body)
            if post_id in known or flags:
                groups['suspected_result'].append(sample_row(post_id, body, 'suspected_result'))
            elif TYPE.search(body) or '16personalities.com' in body.lower():
                groups['mbti_restorable'].append(sample_row(post_id, body, 'mbti_restorable'))
            else:
                groups['broad_exclusion'].append(sample_row(post_id, body, 'broad_exclusion'))
    # Keep only a deterministic reservoir, without retaining all corpus text in RAM.
    with (root/'data/processed_v3/posts_clean.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['username'] in train:
                groups['retained'].append(sample_row(int(row['source_post_id']),row['body'],'retained'))
                if len(groups['retained']) >= 2000:
                    groups['retained'] = deterministic_sample(groups['retained'], 100, 'P01')
    selected = [r for key, rows in groups.items() for r in deterministic_sample(rows, 100, 'P01')]
    with (output/'samples.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['sample_id','source_post_id','group','body_sha256','body'])
        writer.writeheader(); writer.writerows(selected)
    with (output/'annotations.csv').open('w',newline='') as stream:
        fields = ['reviewer','reviewer_kind','sample_id','body_sha256','supported','explicit_bigfive','notes']
        writer = csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for reviewer in ('reviewer_1','reviewer_2'):
            for row in selected:
                writer.writerow({'reviewer':reviewer,'reviewer_kind':'llm','sample_id':row['sample_id'],
                                 'body_sha256':row['body_sha256']})
    manifest = {'complete': True, 'review_complete': False, 'train_only': True,
                'labels_used': False, 'sample_size': len(selected),
                'groups': {k: min(len(rows),100) for k, rows in groups.items()},
                'confirmed_result_ids': sorted(known), 'sample_sha256': file_hash(output/'samples.csv'),
                'required_llm_reviewers': 2, 'human_review_optional': True, 'minimum_restoration_precision': .95,
                'raw_corpus_sha256': file_hash(root/'data/posts_v2.csv')}
    atomic(output/'manifest.json', manifest)
    return manifest
