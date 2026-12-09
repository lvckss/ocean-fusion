"""Explicit v2 data routes for isolated, late-fusion and matched-text experiments."""

import json
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse

from baselines.common import load_dataset
from baselines.lexical import (load_char_counts, load_word_counts, combine_feature_blocks,
                               fold_tfidf)
from baselines.neural import load_roberta
from features.tfidf import fingerprint


def load_experiment_data(root, matched=False):
    root = Path(root)
    directory = root / 'data/features_v2'
    if matched:
        directory /= 'matched_64x512'
    posts = directory / 'posts_blocks.csv' if matched else root / 'data/processed_v2/posts_clean.csv'
    return load_dataset(root, posts_path=posts,
                        stats_path=root / 'data/processed_v2/authors_summary.csv',
                        features_dir=directory / 'tfidf_full')


def neural_inputs(datos, matched=False):
    directory = datos['root'] / 'data/features_v2'
    if matched:
        directory /= 'matched_64x512'
    encoder = load_roberta(datos, directory / 'roberta_frozen')
    base = {'kind': 'roberta', 'encoder': encoder,
            'cv_cache': directory / 'ridge_cv_predictions'}
    matrices = [sparse.csr_matrix(encoder[split]) for split in ('train', 'test')]
    assets = {'encoder_manifest': encoder['manifest'],
              'view_order': ['roberta'], 'view_weights': {'roberta': 1.0}}
    return base, *matrices, assets


def lexical_inputs(datos):
    directory = datos['features_dir'].parent
    counts, contexts, vectorizers = {}, {}, {}
    matrices = {'train': [], 'test': []}
    manifest = json.loads((datos['features_dir'] / 'manifest.json').read_text())
    for kind, loader, cache_name in (('words', load_word_counts, 'raw_word_counts'),
                                      ('chars', load_char_counts, 'raw_char_counts')):
        cache = directory / cache_name
        counts[kind] = loader(datos, cache)
        contexts[kind] = json.loads((cache / 'metadata.json').read_text())['signature']
        assert contexts[kind]['sources'] == manifest['sources']
        vectorizers[kind] = joblib.load(datos['features_dir'] / kind / 'vectorizer.joblib')
        for split in ('train', 'test'):
            matrices[split].append(sparse.load_npz(datos['features_dir'] / kind / f'X_{split}.npz'))
        check, _, _, _ = fold_tfidf(counts[kind], np.arange(len(datos['train'])), np.array([0]))
        difference = check - matrices['train'][-1]
        assert np.abs(difference.data).max(initial=0) < 1e-6
        del check, difference
    weights = {'words': 0.5, 'chars': 0.5}
    base = {'kind': 'lexical', 'counts': counts, 'contexts': contexts, 'weights': weights,
            'cache_dir': directory / 'tfidf_gram_cache', 'cv_cache': directory / 'ridge_cv_predictions'}
    X_train, X_test = [combine_feature_blocks(matrices[split], [0.5, 0.5]) for split in ('train', 'test')]
    assets = {'vectorizers': vectorizers, 'view_order': ['words', 'chars'], 'view_weights': weights,
              'feature_manifest': fingerprint(datos['features_dir'] / 'manifest.json')}
    return base, X_train, X_test, assets
