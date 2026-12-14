"""Exact stateless acceleration of the registered greedy length control."""
from bisect import bisect_left
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from bigfive.post_embeddings import PostCorpus
from experiments.autonomy.run import atomic
from experiments.research.features import SELF_SELECT
from experiments.research.protocol import ROOT, ProtocolViolation, digest, file_hash


def greedy_controls(texts, post_ids, chosen):
    """Same (absolute length difference, SHA256(post ID)) greedy minimum.

    Nonselected posts are consumed first. Only after they are exhausted does
    the original algorithm fall back to selected posts. Sorted length buckets
    need at most two candidate hashes for each greedy choice, rather than
    hashing every still-available post repeatedly. No population fit or label.
    """
    if len(post_ids) != len(texts) or len(set(map(int, post_ids))) != len(post_ids):
        raise ProtocolViolation('Text control requires unique source post IDs')
    if len(set(chosen)) != len(chosen) or any(i < 0 or i >= len(texts) for i in chosen):
        raise ProtocolViolation('Invalid or duplicate selected text rows')
    lengths = [len(t) for t in texts]
    keys = [hashlib.sha256(str(int(i)).encode()).hexdigest() for i in post_ids]
    chosen_set = set(chosen)

    def buckets(rows):
        values = {}
        for i in rows:
            values.setdefault(lengths[i], []).append((keys[i], i))
        for group in values.values():
            group.sort(reverse=True)
        return sorted(values), values

    outside_lengths, outside = buckets(i for i in range(len(texts)) if i not in chosen_set)
    inside_lengths, inside = buckets(chosen)
    control = []
    for selected in chosen:
        active_lengths, active = ((outside_lengths, outside) if outside_lengths
                                  else (inside_lengths, inside))
        position = bisect_left(active_lengths, lengths[selected])
        neighbors = active_lengths[max(0, position - 1):min(len(active_lengths), position + 1)]
        length = min(neighbors, key=lambda n: (abs(n - lengths[selected]), active[n][-1][0]))
        _, index = active[length].pop()
        control.append(index)
        if not active[length]:
            del active[length]
            active_lengths.pop(bisect_left(active_lengths, length))
    return control


def documents(study):
    """Frozen original selection, exactly equivalent length controls, no encoders."""
    destination = study.study / 'features/autodescription_documents_exact_fast_v5.json'
    bag = study.bag('mpnet')
    if destination.exists():
        value = json.loads(destination.read_text())
        if value['source'] != bag.source:
            raise ProtocolViolation('Text control source cache changed')
        return value['selected'], value['matched']
    corpus = PostCorpus(ROOT / 'data/features_v3/post_embeddings/inputs')
    selected, matched, diagnostics = [], [], []
    started = time.monotonic()
    try:
        for author in range(len(study.names)):
            rows = bag.rows(author); texts = corpus.texts(rows)
            chosen = [i for i, t in enumerate(texts) if SELF_SELECT.search(t)]
            ids = bag.index[rows]['source_post_id']
            controls = greedy_controls(texts, ids, chosen)
            selected.append(' \n '.join(texts[i] for i in chosen))
            matched.append(' \n '.join(texts[i] for i in controls))
            diagnostics.append({'author': author, 'posts': len(texts), 'selected': len(chosen),
                'selected_rows_sha256': digest(rows[chosen].tolist()),
                'control_rows_sha256': digest(rows[controls].tolist()),
                'overlapping_controls': len(set(chosen) & set(controls))})
    finally:
        corpus.close()
    atomic(destination, {'selected': selected, 'matched': matched, 'source': bag.source})
    atomic(study.study / 'features/autodescription_documents_exact_fast_v5_provenance.json', {
        'authors': len(selected), 'selection': 'original SELF_SELECT',
        'control': 'exact original greedy minimum, precomputed hashes and length buckets',
        'document_file_sha256': file_hash(destination), 'source_sha256': file_hash(__file__),
        'selection_uses_target_labels': False, 'post_embeddings_regenerated': False,
        'elapsed_seconds': time.monotonic() - started, 'rows': diagnostics})
    return selected, matched
