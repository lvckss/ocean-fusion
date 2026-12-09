"""Frozen-encoder + lexical Ridge using the same nested author-level protocol."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

from baselines.common import RASGOS, rmse_by_trait
from baselines.lexical import multi_view_grams, final_view_grams
from features.tfidf import fingerprint


def load_roberta(datos, directory):
    directory = Path(directory)
    path = directory / 'manifest.json'
    if not path.exists():
        raise FileNotFoundError('Extract shared embeddings first: uv run python -m features.roberta')
    manifest = json.loads(path.read_text())
    if not manifest.get('complete'):
        raise ValueError('The embedding extraction is incomplete; resume it before evaluating models')
    matrices = {}
    for name in ('train', 'test'):
        matrix = np.load(directory / f'E_{name}.npy')
        with (directory / f'rows_{name}.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        if [r['username'] for r in rows] != [a['username'] for a in datos[name]]:
            raise ValueError('Embedding rows and authors are not aligned')
        if matrix.shape != (len(datos[name]), manifest['hidden_size']) or not np.isfinite(matrix).all():
            raise ValueError('Invalid embedding matrix')
        norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
        if not np.all(np.isclose(norms, 0) | np.isclose(norms, 1, atol=1e-5)):
            raise ValueError('Expected zero or per-author L2-normalized embeddings')
        if np.any(matrix[datos[f'posts_{name}'] == 0]):
            raise ValueError('An author without text must have a zero embedding')
        if fingerprint(directory / f'E_{name}.npy')['sha256'] != manifest['output_hashes'][name]:
            raise ValueError('Embedding file checksum mismatch')
        matrices[name] = matrix
    features_dir = datos.get('features_dir', datos['root'] / 'data/features/tfidf_full')
    full_manifest = json.loads((features_dir / 'manifest.json').read_text())
    if manifest['signature']['data_sources'] != full_manifest['sources']:
        raise ValueError('Neural and lexical features were prepared from different source files')
    train64, test64 = matrices['train'].astype(np.float64), matrices['test'].astype(np.float64)
    return {'train': matrices['train'], 'test': matrices['test'],
            'K_train': train64 @ train64.T, 'K_test': test64 @ train64.T,
            'empty_train': np.count_nonzero(matrices['train'], axis=1) == 0,
            'empty_test': np.count_nonzero(matrices['test'], axis=1) == 0,
            'manifest': manifest, 'manifest_source': fingerprint(path)}


def fusion_grams(encoder, counts_by_view, train_indices, validation_indices,
                  weights, contexts, cache_dir, min_df=3, max_features=200000):
    if set(weights) != {'roberta', *counts_by_view} or set(counts_by_view) != set(contexts):
        raise ValueError('Fusion weights do not match the representations')
    if any(w <= 0 for w in weights.values()) or not np.isclose(sum(weights.values()), 1):
        raise ValueError('Positive representation weights must sum to one')
    train_indices, validation_indices = np.asarray(train_indices), np.asarray(validation_indices)
    K = weights['roberta'] * encoder['K_train'][np.ix_(train_indices, train_indices)]
    V = weights['roberta'] * encoder['K_train'][np.ix_(validation_indices, train_indices)]
    empty = encoder['empty_train'][validation_indices].copy()
    n_features = {'roberta': encoder['train'].shape[1]}
    hits = 0
    for view, counts in counts_by_view.items():
        Kv, Vv, ev, nv, hit = multi_view_grams(
            {view: counts}, train_indices, validation_indices, {view: 1.0},
            {view: contexts[view]}, cache_dir, min_df, max_features)
        K += weights[view] * Kv
        V += weights[view] * Vv
        empty &= ev
        n_features.update(nv)
        hits += hit
    return K, V, empty, n_features, hits


def choose_alphas_fusion(encoder, counts_by_view, y, indices, alphas, weights,
                          contexts, cache_dir, min_df=3, max_features=200000,
                          n_splits=3, seed=20261125, label=''):
    from baselines.lexical import ridge_grid

    indices = np.asarray(indices)
    predictions = np.full((len(indices), len(RASGOS), len(alphas)), np.nan)
    for inner, (fit, validation) in enumerate(
            KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(indices)):
        K, V, empty, features, hits = fusion_grams(
            encoder, counts_by_view, indices[fit], indices[validation],
            weights, contexts, cache_dir, min_df, max_features)
        predictions[validation], _ = ridge_grid(K, V, y[indices[fit]], empty, alphas)
        print(f'{label} interno {inner}: {sum(features.values()):,} características; '
              f'{hits}/{len(counts_by_view)} kernels léxicos reutilizados', flush=True)
    scores = np.stack([rmse_by_trait(y[indices], predictions[:, :, a])
                       for a in range(len(alphas))], axis=1)
    return np.asarray(alphas)[scores.argmin(axis=1)], scores


def final_fusion_grams(encoder, train_blocks, test_blocks, weights, manifest_context, cache_dir):
    K = weights['roberta'] * encoder['K_train'].copy()
    V = weights['roberta'] * encoder['K_test'].copy()
    for view in train_blocks:
        Kv, Vv = final_view_grams({view: train_blocks[view]}, {view: test_blocks[view]},
                                 {view: 1.0}, manifest_context, cache_dir)
        K += weights[view] * Kv
        V += weights[view] * Vv
    return K, V
