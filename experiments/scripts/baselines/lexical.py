"""Fold-specific TF-IDF and exact dual Ridge for the lexical baseline.

Raw counts are cached without frequency filtering. Each fold selects its own
vocabulary and fits its own IDF. This is equivalent to re-tokenizing the fold,
as tested against TfidfVectorizer, without repeating expensive tokenization.
"""

import json
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from scipy import linalg, sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import KFold

from baselines.common import RASGOS, rmse_by_trait, trait_means
from features.tfidf import WORD_PATTERN, fingerprint, load_documents, progress_documents


def raw_count_vectorizer(kind='words'):
    if kind == 'words':
        return CountVectorizer(ngram_range=(1, 2), lowercase=True, token_pattern=WORD_PATTERN,
                               stop_words=None, min_df=1, max_df=1.0, max_features=None,
                               dtype=np.int32)
    if kind == 'chars':
        return CountVectorizer(analyzer='char_wb', ngram_range=(3, 5), lowercase=False,
                               min_df=1, max_df=1.0, max_features=None, dtype=np.int32)
    raise ValueError(f'Unknown representation: {kind}')


def load_word_counts(datos, cache_dir):
    return load_counts(datos, cache_dir, 'words')


def load_char_counts(datos, cache_dir):
    return load_counts(datos, cache_dir, 'chars')


def load_counts(datos, cache_dir, kind):
    root, authors = datos['root'], datos['train'] + datos['test']
    posts_path = datos.get('posts_path', root / 'data/processed/posts_clean.csv')
    sources = [fingerprint(p) for p in (posts_path, root / 'data/authors_train.csv',
                                        root / 'data/authors_test.csv')]
    signature = {'sources': sources, 'token_pattern': WORD_PATTERN,
                 'ngram_range': [1, 2], 'lowercase': True,
                 'min_df': 1, 'max_features': None, 'version': 1}
    if kind == 'chars':
        signature.update(analyzer='char_wb', token_pattern=None,
                         ngram_range=[3, 5], lowercase=False)
    elif kind != 'words':
        raise ValueError(f'Unknown representation: {kind}')
    cache_dir = Path(cache_dir)
    if cache_dir.exists():
        metadata = json.loads((cache_dir / 'metadata.json').read_text())
        if metadata['signature'] != signature:
            raise ValueError('Raw-count cache differs from current inputs; choose a new cache directory')
        matrix = sparse.load_npz(cache_dir / 'counts_train.npz')
        print(f'Conteos reutilizados: {matrix.shape}, {matrix.nnz:,} valores no nulos', flush=True)
        return matrix
    documents, _ = load_documents(posts_path, authors, progress=True)
    print(f'Tokenización única de {kind}, sin filtrar vocabulario...', flush=True)
    vectorizer = raw_count_vectorizer(kind)
    matrix = vectorizer.fit_transform(
        progress_documents(documents[:len(datos['train'])], 'conteos')).tocsr()
    del documents, vectorizer
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.raw-counts-', dir=cache_dir.parent))
    try:
        sparse.save_npz(work / 'counts_train.npz', matrix)
        (work / 'metadata.json').write_text(json.dumps({
            'signature': signature, 'shape': list(matrix.shape), 'nnz': int(matrix.nnz),
            'column_order': 'lexicographic, before any frequency filtering',
            'notes': 'No labels, no IDF, no maximum-feature selection; validation-only '
                     'columns have zero training frequency and are discarded inside each fold.',
        }, ensure_ascii=False, indent=2) + '\n')
        os.rename(work, cache_dir)
    finally:
        if work.exists():
            shutil.rmtree(work)
    print(f'Conteos guardados: {matrix.shape}, {matrix.nnz:,} valores no nulos', flush=True)
    return matrix


def fold_tfidf(counts, train_indices, validation_indices, min_df=3, max_features=200000):
    """Exactly reproduce CountVectorizer's frequency filter and feature limit.

    Counts must have lexicographically ordered columns and one entry per term
    per author (the format produced by CountVectorizer). Validation-only terms
    cannot survive the training-frequency mask.
    """
    train = counts[train_indices]
    document_frequency = np.bincount(train.indices, minlength=counts.shape[1])
    keep = document_frequency >= min_df
    if not keep.any():
        raise ValueError('No training features survive min_df')
    if keep.sum() > max_features:
        frequencies = np.asarray(train.sum(axis=0)).ravel()
        candidates = np.flatnonzero(keep)
        chosen = (-frequencies[keep]).argsort()[:max_features]
        keep[:] = False
        keep[candidates[chosen]] = True
    columns = np.flatnonzero(keep)
    transformer = TfidfTransformer(norm='l2', use_idf=True, smooth_idf=True, sublinear_tf=True)
    X_train = transformer.fit_transform(train[:, columns].astype(np.float32)).tocsr()
    X_validation = transformer.transform(counts[validation_indices][:, columns].astype(np.float32)).tocsr()
    return X_train, X_validation, columns, transformer


def gram_matrices(X_train, X_validation):
    X_train = X_train.astype(np.float64, copy=False)
    X_validation = X_validation.astype(np.float64, copy=False)
    return (X_train @ X_train.T).toarray(), (X_validation @ X_train.T).toarray()


def ridge_grid(K_train, K_validation, y_train, empty_validation, alphas,
               return_solutions=False):
    """Ridge with intercept, independent missing-label masks, and zero-text prior.

    One centered-kernel eigendecomposition per trait solves every alpha.
    Centering is recomputed using only that trait's observed training authors.
    """
    y_train = np.asarray(y_train, dtype=np.float64)
    alphas = np.asarray(alphas, dtype=np.float64)
    if np.any(alphas <= 0):
        raise ValueError('Ridge alphas must be positive')
    predictions = np.empty((len(K_validation), len(RASGOS), len(alphas)))
    solutions = []
    for j in range(len(RASGOS)):
        observed = np.flatnonzero(np.isfinite(y_train[:, j]))
        if not len(observed):
            raise ValueError(f'No training labels for {RASGOS[j]}')
        y = y_train[observed, j]
        prior = float(y.mean())
        K = K_train[np.ix_(observed, observed)]
        column_mean = K.mean(axis=0)
        grand_mean = float(column_mean.mean())
        centered = K - column_mean[None, :] - column_mean[:, None] + grand_mean
        values, vectors = linalg.eigh(centered, check_finite=False)
        values = np.maximum(values, 0)
        dual = vectors @ ((vectors.T @ (y - prior))[:, None] / (values[:, None] + alphas))
        V = K_validation[:, observed]
        V = V - V.mean(axis=1)[:, None] - column_mean[None, :] + grand_mean
        predictions[:, j, :] = V @ dual + prior
        predictions[np.asarray(empty_validation, dtype=bool), j, :] = prior
        if return_solutions:
            solutions.append({'observed': observed, 'prior': prior,
                              'column_mean': column_mean, 'dual': dual})
    return np.clip(predictions, 0, 100), solutions


def choose_alphas(counts, y, indices, alphas, min_df=3, max_features=200000,
                   n_splits=3, seed=20261125, label=''):
    """Inner OOF predictions refit both vocabulary and IDF inside every split."""
    indices = np.asarray(indices)
    predictions = np.full((len(indices), len(RASGOS), len(alphas)), np.nan)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for inner_fold, (fit, validation) in enumerate(splitter.split(indices)):
        X_fit, X_validation, _, _ = fold_tfidf(
            counts, indices[fit], indices[validation], min_df, max_features)
        K_fit, K_validation = gram_matrices(X_fit, X_validation)
        values, _ = ridge_grid(K_fit, K_validation, y[indices[fit]],
                               X_validation.getnnz(axis=1) == 0, alphas)
        predictions[validation] = values
        print(f'{label} interno {inner_fold}: {X_fit.shape[1]:,} características', flush=True)
    scores = np.stack([rmse_by_trait(y[indices], predictions[:, :, a])
                       for a in range(len(alphas))], axis=1)
    best = scores.argmin(axis=1)
    return np.asarray(alphas)[best], scores


def fit_final_ridge(X_train, X_test, y, selected_alphas, gram=None):
    unique_alphas = np.unique(selected_alphas)
    K, V = gram_matrices(X_train, X_test) if gram is None else gram
    predictions, solutions = ridge_grid(K, V, y, X_test.getnnz(axis=1) == 0,
                                         unique_alphas, return_solutions=True)
    coefficients = np.empty((X_train.shape[1], len(RASGOS)), dtype=np.float64)
    intercepts, priors = [], []
    X_train64 = X_train.astype(np.float64, copy=False)
    for j, solution in enumerate(solutions):
        a = int(np.flatnonzero(unique_alphas == selected_alphas[j])[0])
        dual = solution['dual'][:, a]
        coefficients[:, j] = X_train64[solution['observed']].T @ dual
        intercepts.append(solution['prior'] - solution['column_mean'] @ dual)
        priors.append(solution['prior'])
    model = {'coef': coefficients, 'intercept': np.asarray(intercepts),
             'prior': np.asarray(priors), 'alphas': np.asarray(selected_alphas),
             'traits': RASGOS, 'empty_policy': 'training_target_mean'}
    pred_test = predict_ridge(model, X_test)
    reference = np.column_stack([
        predictions[:, j, int(np.flatnonzero(unique_alphas == selected_alphas[j])[0])]
        for j in range(len(RASGOS))])
    np.testing.assert_allclose(pred_test, reference, atol=1e-7)
    return model, pred_test


def predict_ridge(model, X):
    predictions = X.astype(np.float64, copy=False) @ model['coef'] + model['intercept']
    predictions[X.getnnz(axis=1) == 0] = model['prior']
    return np.clip(predictions, 0, 100)


def combine_feature_blocks(matrices, weights):
    """Fixed weighted concatenation; no second normalization after joining."""
    weights = np.asarray(weights, dtype=np.float64)
    if len(matrices) != len(weights) or not len(weights):
        raise ValueError('Each feature block needs a positive weight')
    if np.any(weights <= 0) or not np.isclose(weights.sum(), 1):
        raise ValueError('Positive block weights must sum to one')
    if len({matrix.shape[0] for matrix in matrices}) != 1:
        raise ValueError('Feature blocks must contain the same author rows')
    return sparse.hstack([matrix.astype(np.float64, copy=False) * np.sqrt(weight)
                          for matrix, weight in zip(matrices, weights)], format='csr')


def _cached_gram(cache_dir, configuration, compute):
    configuration = {**configuration, 'version': 1,
                     'versions': {p: version(p) for p in ('numpy', 'scipy', 'scikit-learn')}}
    serialized = json.dumps(configuration, sort_keys=True, separators=(',', ':'))
    key = hashlib.sha256(serialized.encode()).hexdigest()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f'{key}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as record:
            if str(record['configuration'].item()) != serialized:
                raise ValueError('Gram cache configuration mismatch')
            return (record['K_train'], record['K_validation'], record['empty_validation'],
                    int(record['n_features'].item()), True)
    K, V, empty, n_features = compute()
    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix='.npz', delete=False) as f:
        temp = Path(f.name)
    try:
        np.savez_compressed(temp, K_train=K, K_validation=V,
                            empty_validation=np.asarray(empty, dtype=bool),
                            n_features=np.asarray(n_features), configuration=np.asarray(serialized))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return K, V, empty, n_features, False


def multi_view_grams(counts_by_view, train_indices, validation_indices, weights,
                      contexts, cache_dir, min_df=3, max_features=200000):
    """Ridge on weighted concatenation via the identical sum of block kernels.

    Every unweighted block refits vocabulary and IDF using train_indices only.
    Cached kernels are keyed by both index arrays, inputs, parameters and library
    versions. Weights and targets are never learned or stored in these caches.
    """
    if set(counts_by_view) != set(weights) or set(contexts) != set(weights):
        raise ValueError('Counts, contexts and weights must have the same representations')
    if any(w <= 0 for w in weights.values()) or not np.isclose(sum(weights.values()), 1):
        raise ValueError('Positive view weights must sum to one')
    train_indices, validation_indices = np.asarray(train_indices), np.asarray(validation_indices)
    K_total = np.zeros((len(train_indices), len(train_indices)), dtype=np.float64)
    V_total = np.zeros((len(validation_indices), len(train_indices)), dtype=np.float64)
    all_empty = np.ones(len(validation_indices), dtype=bool)
    n_features, hits = {}, 0
    for kind, counts in counts_by_view.items():
        configuration = {
            'phase': 'fold', 'view': kind, 'inputs': contexts[kind],
            'train_indices': train_indices.tolist(),
            'validation_indices': validation_indices.tolist(),
            'min_df': min_df, 'max_features': max_features,
            'tfidf': {'sublinear_tf': True, 'smooth_idf': True, 'norm': 'l2', 'dtype': 'float32'},
        }

        def compute(counts=counts):
            X, V, _, _ = fold_tfidf(counts, train_indices, validation_indices, min_df, max_features)
            K_train, K_validation = gram_matrices(X, V)
            return K_train, K_validation, V.getnnz(axis=1) == 0, X.shape[1]

        K, V, empty, count, hit = _cached_gram(Path(cache_dir) / kind, configuration, compute)
        K_total += weights[kind] * K
        V_total += weights[kind] * V
        all_empty &= empty
        n_features[kind] = count
        hits += hit
    return K_total, V_total, all_empty, n_features, hits


def choose_alphas_views(counts_by_view, y, indices, alphas, weights, contexts, cache_dir,
                         min_df=3, max_features=200000, n_splits=3, seed=20261125, label=''):
    indices = np.asarray(indices)
    predictions = np.full((len(indices), len(RASGOS), len(alphas)), np.nan)
    for inner_fold, (fit, validation) in enumerate(
            KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(indices)):
        K, V, empty, n_features, hits = multi_view_grams(
            counts_by_view, indices[fit], indices[validation], weights,
            contexts, cache_dir, min_df, max_features)
        predictions[validation], _ = ridge_grid(K, V, y[indices[fit]], empty, alphas)
        print(f'{label} interno {inner_fold}: {sum(n_features.values()):,} características; '
              f'{hits}/{len(weights)} kernels reutilizados', flush=True)
    scores = np.stack([rmse_by_trait(y[indices], predictions[:, :, a])
                       for a in range(len(alphas))], axis=1)
    return np.asarray(alphas)[scores.argmin(axis=1)], scores


def final_view_grams(train_blocks, test_blocks, weights, manifest_context, cache_dir):
    if set(train_blocks) != set(test_blocks) or set(train_blocks) != set(weights):
        raise ValueError('Final feature blocks do not match view weights')
    if any(w <= 0 for w in weights.values()) or not np.isclose(sum(weights.values()), 1):
        raise ValueError('Positive view weights must sum to one')
    n_train = next(iter(train_blocks.values())).shape[0]
    n_test = next(iter(test_blocks.values())).shape[0]
    K_total = np.zeros((n_train, n_train))
    V_total = np.zeros((n_test, n_train))
    for kind, X in train_blocks.items():
        T = test_blocks[kind]
        if X.shape[0] != n_train or T.shape[0] != n_test or X.shape[1] != T.shape[1]:
            raise ValueError('Final train/test feature blocks are not aligned')
        configuration = {'phase': 'final', 'view': kind, 'inputs': manifest_context,
                         'train_shape': list(X.shape), 'test_shape': list(T.shape)}

        def compute(X=X, T=T):
            K, V = gram_matrices(X, T)
            return K, V, T.getnnz(axis=1) == 0, X.shape[1]

        K, V, _, _, hit = _cached_gram(Path(cache_dir) / kind, configuration, compute)
        K_total += weights[kind] * K
        V_total += weights[kind] * V
        print(f'Gram final {kind}: {"reutilizado" if hit else "calculado"}', flush=True)
    return K_total, V_total
