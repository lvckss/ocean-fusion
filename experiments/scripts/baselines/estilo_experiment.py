"""Nested author-level ablations of the unchanged 66+19 companion features."""

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from scipy import linalg, sparse
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from baselines.common import RASGOS, SEMILLA, result_tables, rmse_by_trait, save_results
from baselines.experiment_inputs import load_experiment_data
from baselines.late_fusion import ALPHAS, base_grams, base_predict, convex_weights, fuse_predictions, inner_grid
from baselines.lexical import multi_view_grams, ridge_grid
from features.estilo_dataset import COLUMNS, GROUPS, prepare
from features.tfidf import fingerprint

STYLE_WEIGHTS = [0.0, 0.01, 0.1, 0.5, 0.9]
SPECS = {
    'estilo_writing19_ridge': {'group': 'writing19', 'algorithm': 'ridge'},
    'estilo_lexical66_ridge': {'group': 'lexical66', 'algorithm': 'ridge'},
    'estilo_all85_ridge': {'group': 'all85', 'algorithm': 'ridge'},
    'estilo_all85_catboost': {'group': 'all85', 'algorithm': 'catboost'},
    'estilo_all85_svr_rbf': {'group': 'all85', 'algorithm': 'svr'},
    'tfidf_estilo_writing19_ridge': {'group': 'writing19', 'algorithm': 'hybrid'},
    'tfidf_estilo_lexical66_ridge': {'group': 'lexical66', 'algorithm': 'hybrid'},
    'tfidf_estilo_all85_ridge': {'group': 'all85', 'algorithm': 'hybrid'},
    'estilo_volume2_ridge': {'group': 'volume2', 'algorithm': 'ridge'},
    'estilo_writing17_ridge': {'group': 'writing17', 'algorithm': 'ridge'},
    'estilo_lexical57_no_mbti_ridge': {'group': 'lexical57_no_mbti', 'algorithm': 'ridge'},
}
FAMILIES = list(SPECS)[:5]
SELECTION = 'estilo_selected_nested'
FUSION = 'late_fusion_tfidf_estilo'
ALL_MODELS = list(SPECS) + [SELECTION, FUSION]


def configurations(spec):
    if spec['algorithm'] == 'ridge':
        return [{'alpha': float(a)} for a in ALPHAS]
    if spec['algorithm'] == 'hybrid':
        return [{'style_weight': w, 'alpha': float(a)} for w in STYLE_WEIGHTS for a in ALPHAS]
    if spec['algorithm'] == 'svr':
        return [{'C': c, 'gamma_multiplier': g, 'epsilon': 1.0} for c in (1., 10., 100., 1000.) for g in (0.1, 1., 10.)]
    if spec['algorithm'] == 'catboost':
        return [{'depth': d, 'l2_leaf_reg': l2, 'iterations': 300, 'learning_rate': 0.05}
                for d in (2, 4) for l2 in (3., 30.)]
    raise ValueError(spec)


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def context(root):
    root = Path(root)
    manifest = prepare()
    directory = root / 'data/features_v2/estilo_original'
    datos = load_experiment_data(root)
    X = np.concatenate([np.load(directory / f'X_{s}.npy') for s in ('train', 'test')])
    empty = np.r_[datos['posts_train'], datos['posts_test']] == 0
    assert X.shape == (len(empty), 85) and np.isfinite(X).all() and not X[empty].any()
    for split in ('train', 'test'):
        frame = pd.read_csv(directory / f'rows_{split}.csv')
        assert frame.username.tolist() == [a['username'] for a in datos[split]]
        np.testing.assert_array_equal(frame.clean_posts, datos[f'posts_{split}'])
    return {'root': root, 'data': datos, 'X': X, 'empty': empty,
            'feature_source': fingerprint(directory / 'manifest.json'),
            'cache': root / 'data/features_v2/estilo_cv_cache', 'lexical': None,
            'signature': {'engine_sha256': fingerprint(Path(__file__))['sha256'],
                          'feature_source': fingerprint(directory / 'manifest.json'),
                          'versions': {p: version(p) for p in ('numpy', 'scipy', 'scikit-learn', 'catboost')}}}


def lexical_base(ctx):
    if ctx['lexical'] is None:
        directory = ctx['root'] / 'data/features_v2'
        counts, contexts = {}, {}
        for kind, name in [('words', 'raw_word_counts'), ('chars', 'raw_char_counts')]:
            counts[kind] = sparse.load_npz(directory / name / 'counts_train.npz')
            contexts[kind] = json.loads((directory / name / 'metadata.json').read_text())['signature']
        ctx['lexical'] = {'kind': 'lexical', 'counts': counts, 'contexts': contexts,
                          'weights': {'words': .5, 'chars': .5},
                          'cache_dir': directory / 'tfidf_gram_cache',
                          'cv_cache': directory / 'ridge_cv_predictions'}
    return ctx['lexical']


def lexical_grams(ctx, fit, valid):
    """Use fold-refitted vocabularies; test matrices only for the all-train refit."""
    n = len(ctx['data']['train'])
    if np.max(valid, initial=-1) < n:
        K, V, _ = base_grams(lexical_base(ctx), fit, valid)
        return K, V
    assert np.array_equal(fit, np.arange(n)) and np.all(valid >= n)
    cache = ctx['cache'] / f'final_lexical_grams_{stable_hash(valid.tolist())}.npz'
    if cache.exists():
        with np.load(cache) as z:
            assert z['source'].item() == stable_hash(ctx['feature_source'])
            return z['K'], z['V']
    K, V = np.zeros((n, n)), np.zeros((len(valid), n))
    directory = ctx['data']['features_dir']
    for kind in ('words', 'chars'):
        X = sparse.load_npz(directory / kind / 'X_train.npz').astype(np.float64)
        T = sparse.load_npz(directory / kind / 'X_test.npz').astype(np.float64)[valid-n]
        K += .5 * (X @ X.T).toarray(); V += .5 * (T @ X.T).toarray()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, source=stable_hash(ctx['feature_source']), K=K, V=V)
    return K, V


def scaled_group(ctx, spec, fit, valid):
    indices = [COLUMNS.index(c) for c in GROUPS[spec['group']]]
    X = ctx['X'][:, indices]
    scaler = StandardScaler().fit(X[fit])
    A, B = scaler.transform(X[fit]), scaler.transform(X[valid])
    dimension = int(np.count_nonzero(scaler.var_ > 0))
    return A, B, scaler, max(dimension, 1)


def fit_predict(ctx, name, y, fit, valid, selected=None, return_model=False):
    """All learned preprocessing sees fit authors only; labels use trait masks."""
    spec, fit, valid = SPECS[name], np.asarray(fit), np.asarray(valid)
    configs = configurations(spec)
    choices = [list(range(len(configs))) for _ in RASGOS] if selected is None else [[int(s)] for s in selected]
    output = np.full((len(valid), 5, len(configs) if selected is None else 1), np.nan)
    A, B, scaler, dimension = scaled_group(ctx, spec, fit, valid)
    prior = np.nanmean(y[fit], axis=0)
    models = []
    if spec['algorithm'] == 'hybrid':
        Klex, Vlex = lexical_grams(ctx, fit, valid)
        Ad, Bd = A / np.sqrt(dimension), B / np.sqrt(dimension)
        Kstyle, Vstyle = Ad @ Ad.T, Bd @ Ad.T
        for weight in STYLE_WEIGHTS:
            used = sorted({i for c in choices for i in c if configs[i]['style_weight'] == weight})
            if not used:
                continue
            alphas = sorted({configs[i]['alpha'] for i in used})
            values, solutions = ridge_grid((1-weight)*Klex+weight*Kstyle,
                                           (1-weight)*Vlex+weight*Vstyle,
                                           y[fit], ctx['empty'][valid], alphas, return_solutions=return_model)
            for j in range(5):
                for i in choices[j]:
                    config = configs[i]
                    if config['style_weight'] == weight:
                        a = alphas.index(config['alpha'])
                        output[:, j, i if selected is None else 0] = values[:, j, a]
                        if return_model:
                            solution = solutions[j]
                            models.append((j, {'config': config, 'observed_global': fit[solution['observed']],
                                               'dual': solution['dual'][:, a], 'prior': solution['prior'],
                                               'column_mean': solution['column_mean']}))
    else:
        for j in range(5):
            observed = np.isfinite(y[fit, j])
            target = y[fit[observed], j]
            if spec['algorithm'] == 'ridge':
                mean = A[observed].mean(0)
                centered = A[observed] - mean
                eigenvalues, vectors = linalg.eigh(centered.T @ centered, check_finite=False)
                projected = vectors.T @ centered.T @ (target-target.mean())
                for i in choices[j]:
                    coef = vectors @ (projected / (np.maximum(eigenvalues, 0)+configs[i]['alpha']))
                    output[:, j, i if selected is None else 0] = (B-mean) @ coef + target.mean()
                    if return_model:
                        models.append((j, {'coef': coef, 'intercept': float(target.mean()-mean @ coef), 'config': configs[i]}))
            else:
                if spec['algorithm'] == 'catboost':
                    from catboost import CatBoostRegressor
                    indices = [COLUMNS.index(c) for c in GROUPS[spec['group']]]
                    train_X, valid_X = ctx['X'][fit][:, indices], ctx['X'][valid][:, indices]
                else:
                    train_X, valid_X = A, B
                for i in choices[j]:
                    config = configs[i]
                    if spec['algorithm'] == 'catboost':
                        model = CatBoostRegressor(**config, loss_function='RMSE', random_seed=SEMILLA+j,
                                                  task_type='CPU', thread_count=2, verbose=False,
                                                  allow_writing_files=False, bootstrap_type='No')
                    else:
                        model = SVR(C=config['C'], epsilon=config['epsilon'], kernel='rbf',
                                    gamma=config['gamma_multiplier']/dimension, cache_size=256)
                    model.fit(train_X[observed], target)
                    output[:, j, i if selected is None else 0] = model.predict(valid_X)
                    if return_model:
                        models.append((j, {'estimator': model, 'config': config}))
    assert np.isfinite(output).all()
    output[ctx['empty'][valid]] = prior[:, None]
    output = np.clip(output, 0, 100)
    record = {'name': name, 'spec': spec, 'scaler': scaler, 'dimension': dimension,
              'heads': dict(models), 'prior': prior, 'fit_indices': fit,
              'feature_source': ctx['feature_source']}
    return (output if selected is None else output[:, :, 0]), record


def cached_grid(ctx, name, y, fit, valid):
    signature = {**ctx['signature'], 'name': name, 'grid': configurations(SPECS[name]),
                 'fit': np.asarray(fit).tolist(), 'valid': np.asarray(valid).tolist(),
                 'labels_fit': hashlib.sha256(np.asarray(y[fit], dtype=np.float64).tobytes()).hexdigest()}
    key = stable_hash(signature)
    path = ctx['cache'] / 'fits' / f'{key}.npy'
    if path.exists():
        return np.load(path)
    predictions, _ = fit_predict(ctx, name, y, fit, valid)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npy', delete=False) as f:
        temporary = Path(f.name)
    try:
        np.save(temporary, predictions); os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return predictions


def tune(ctx, name, y, indices, seed):
    indices = np.asarray(indices)
    configs = configurations(SPECS[name])
    oof = np.full((len(indices), 5, len(configs)), np.nan)
    for fit, valid in KFold(3, shuffle=True, random_state=seed).split(indices):
        oof[valid] = cached_grid(ctx, name, y, indices[fit], indices[valid])
    scores = np.stack([rmse_by_trait(y[indices], oof[:, :, i]) for i in range(len(configs))], axis=1)
    selected = scores.argmin(1)
    rows = [{'rasgo': trait, 'config_index': i, **config, 'RMSE_interno': float(scores[j, i])}
            for j, trait in enumerate(RASGOS) for i, config in enumerate(configs)]
    return selected, scores, rows


def select_family(ctx, y, indices, seed):
    searches, selections, values = [], {}, []
    for name in FAMILIES:
        selected, scores, rows = tune(ctx, name, y, indices, seed)
        searches.extend({'family': name, **r} for r in rows)
        selections[name] = selected
        values.append(float(scores[np.arange(5), selected].mean()))
    best = int(np.argmin(values))
    return FAMILIES[best], selections[FAMILIES[best]], searches, dict(zip(FAMILIES, values))


def save(ctx, name, predictions, test, model, config, extras, started):
    tables = result_tables(name, ctx['data'], predictions, time.perf_counter()-started)
    config = {**config, 'feature_source': ctx['feature_source'], 'engine_signature': ctx['signature'],
              'empty_policy': 'all clean-empty authors receive each training-set observed target mean',
              'scaling': 'training-only StandardScaler; CatBoost uses raw features; hybrid dense block / sqrt(nonconstant dimensions)',
              'inner_folds': 3, 'alpha_grid': ALPHAS.tolist()}
    directory = ctx['root'] / 'data/baselines_v2' / name
    save_results(directory, name, ctx['data'], predictions, test, tables, config, model, extras)
    return {'tables': tables, 'pred_oof': predictions, 'pred_test': test}


def saved(ctx, name):
    directory = ctx['root'] / 'data/baselines_v2' / name
    if not (directory / 'metadata.json').exists():
        return None
    record = json.loads((directory / 'metadata.json').read_text())
    assert record['protocol'] == ctx['data']['protocol']
    assert record['config']['engine_signature'] == ctx['signature'], 'Engine or sources changed'
    return {'tables': {k: pd.read_csv(directory / f'{k}.csv') for k in ('resumen', 'por_rasgo', 'por_fold', 'por_cobertura')},
            'pred_oof': np.load(directory / 'pred_oof.npy'), 'pred_test': np.load(directory / 'pred_test.npy')}


def run_single(ctx, name):
    existing = saved(ctx, name)
    if existing is not None:
        return existing
    started = time.perf_counter()
    data = ctx['data']; y, folds = data['y_train'], data['folds_train']
    predictions = np.full_like(y, np.nan)
    searches, choices = [], []
    with threadpool_limits(limits=2):
        for fold in range(5):
            fit, valid = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            selected, _, rows = tune(ctx, name, y, fit, SEMILLA+fold+1)
            predictions[valid], _ = fit_predict(ctx, name, y, fit, valid, selected)
            searches.extend({'fold': fold, **r} for r in rows)
            choices.extend({'fold': fold, 'rasgo': trait, **configurations(SPECS[name])[selected[j]]}
                           for j, trait in enumerate(RASGOS))
            print(f'{name} externo {fold}: {rmse_by_trait(y[valid], predictions[valid]).mean():.3f}', flush=True)
        selected, _, rows = tune(ctx, name, y, np.arange(len(y)), SEMILLA+10000)
        test, model = fit_predict(ctx, name, y, np.arange(len(y)), np.arange(len(y), len(ctx['X'])), selected, True)
    if SPECS[name]['algorithm'] == 'hybrid':
        # A compact final predictor can reuse the saved TF-IDF vectorizers and
        # calculate cross-kernels against observed training authors.
        model['style_train'] = ctx['X'][:len(y), [COLUMNS.index(c) for c in GROUPS[SPECS[name]['group']]]]
    return save(ctx, name, predictions, test, model,
                {'spec': SPECS[name], 'grid': configurations(SPECS[name]), 'selection': 'per-trait concatenated inner OOF RMSE'},
                {'busqueda_interna': pd.DataFrame(searches), 'seleccion_por_fold': pd.DataFrame(choices),
                 'busqueda_final': pd.DataFrame(rows), 'seleccion_final': pd.DataFrame([
                     {'rasgo': trait, **configurations(SPECS[name])[selected[j]]} for j, trait in enumerate(RASGOS)])}, started)


def run_selector(ctx):
    old = saved(ctx, SELECTION)
    if old is not None:
        return old
    started = time.perf_counter(); data = ctx['data']; y, folds = data['y_train'], data['folds_train']
    predictions = np.full_like(y, np.nan); search, selection = [], []
    with threadpool_limits(limits=2):
        for fold in range(5):
            fit, valid = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            name, selected, rows, family_scores = select_family(ctx, y, fit, SEMILLA+fold+1)
            predictions[valid], _ = fit_predict(ctx, name, y, fit, valid, selected)
            np.testing.assert_allclose(predictions[valid], np.load(ctx['root'] / 'data/baselines_v2' / name / 'pred_oof.npy')[valid], atol=1e-8)
            search.extend({'fold': fold, **r} for r in rows)
            selection.extend({'fold': fold, 'family': family, 'RMSE_interno_medio': score, 'selected': family == name}
                             for family, score in family_scores.items())
            print(f'Selección interna externo {fold}: {name}', flush=True)
        name, selected, rows, family_scores = select_family(ctx, y, np.arange(len(y)), SEMILLA+10000)
        test, model = fit_predict(ctx, name, y, np.arange(len(y)), np.arange(len(y), len(ctx['X'])), selected, True)
    return save(ctx, SELECTION, predictions, test, model,
                {'families': FAMILIES, 'family_selection': 'one family per fit by mean of five best inner trait RMSEs', 'final_family': name},
                {'busqueda_interna': pd.DataFrame(search), 'seleccion_familia_por_fold': pd.DataFrame(selection),
                 'busqueda_final': pd.DataFrame(rows), 'seleccion_familia_final': pd.DataFrame([
                     {'family': family, 'RMSE_interno_medio': score, 'selected': family == name} for family, score in family_scores.items()])}, started)


def calibration(ctx, y, indices, seed):
    """Each meta-held-out author is excluded from scaling, tuning AND family selection."""
    indices = np.asarray(indices)
    predictions = np.full((len(indices), 2, 5), np.nan)
    assignments = np.full(len(indices), -1)
    rows = []
    base = lexical_base(ctx)
    for meta, (fit, valid) in enumerate(KFold(3, shuffle=True, random_state=seed).split(indices)):
        inner_seed = seed+1000+meta+1
        selected_tf, _ = inner_grid(base, y, indices[fit], inner_seed)
        predictions[valid, 0] = base_predict(base, y, indices[fit], indices[valid], selected_tf)
        name, selected, _, scores = select_family(ctx, y, indices[fit], inner_seed)
        predictions[valid, 1], _ = fit_predict(ctx, name, y, indices[fit], indices[valid], selected)
        assignments[valid] = meta
        rows.extend({'meta_fold': meta, 'family': family, 'RMSE_interno_medio': score, 'selected': family == name,
                     'inner_seed': inner_seed, 'training_indices_sha256': hashlib.sha256(indices[fit].tobytes()).hexdigest()}
                    for family, score in scores.items())
        print(f'Calibración semilla {seed} meta {meta}: {name}', flush=True)
    return predictions, assignments, rows


def run_fusion(ctx):
    old = saved(ctx, FUSION)
    if old is not None:
        return old
    started = time.perf_counter(); data = ctx['data']; y, folds = data['y_train'], data['folds_train']
    results = ctx['root'] / 'data/baselines_v2'
    bases_oof = [np.load(results / model / 'pred_oof.npy') for model in ('tfidf_words_chars_ridge', SELECTION)]
    predictions = np.full_like(y, np.nan); weights_rows, calibration_rows, family_rows = [], [], []
    with threadpool_limits(limits=2):
        for fold in [0, 1, 2, 3, 4, 'final']:
            fit = np.arange(len(y)) if fold == 'final' else np.flatnonzero(folds != fold)
            seed = SEMILLA+10000 if fold == 'final' else SEMILLA+fold+1
            calibration_predictions, meta_folds, families = calibration(ctx, y, fit, seed)
            weights = convex_weights(y[fit], calibration_predictions[:, 0], calibration_predictions[:, 1])
            weights_rows.extend({'fold': fold, 'rasgo': trait, 'peso_estilo': float(weights[j]), 'peso_tfidf': float(1-weights[j])}
                                for j, trait in enumerate(RASGOS))
            family_rows.extend({'outer_fold': fold, **r} for r in families)
            for local, author in enumerate(fit):
                calibration_rows.append({'outer_fold': fold, 'author_row': int(author), 'meta_fold': int(meta_folds[local]),
                                         **{f'{kind}_{trait}': calibration_predictions[local, b, j]
                                            for b, kind in enumerate(('tfidf', 'estilo')) for j, trait in enumerate(RASGOS)}})
            if fold != 'final':
                valid = np.flatnonzero(folds == fold)
                predictions[valid] = fuse_predictions(bases_oof[0][valid], bases_oof[1][valid], weights)
                print(f'Fusión externo {fold}: pesos estilo {np.round(weights, 3)}', flush=True)
    test = fuse_predictions(*[np.load(results / model / 'pred_test.npy') for model in ('tfidf_words_chars_ridge', SELECTION)], weights)
    model = {'kind': FUSION, 'weights_estilo': weights,
             'tfidf_model': joblib.load(results / 'tfidf_words_chars_ridge/modelo.joblib'),
             'estilo_model': joblib.load(results / SELECTION / 'modelo.joblib')}
    frame = pd.DataFrame(weights_rows)
    return save(ctx, FUSION, predictions, test, model,
                {'family_selection_is_inside_each_meta_training': True, 'meta_folds': 3, 'base_tuning_folds': 3,
                 'weight_fit': 'traitwise convex least squares on strictly nested base OOF; no intercept',
                 'base_results': [fingerprint(results / model / 'metadata.json') for model in ('tfidf_words_chars_ridge', SELECTION)]},
                {'pesos_por_fold': frame[frame.fold != 'final'], 'pesos_finales': frame[frame.fold == 'final'].drop(columns='fold'),
                 'calibracion_oof': pd.DataFrame(calibration_rows), 'familias_meta_entrenamiento': pd.DataFrame(family_rows)}, started)


def predict_saved(ctx, record, valid):
    """Independent final-model inference for serialization verification."""
    if record.get('kind') == FUSION:
        from baselines.lexical import predict_ridge, combine_feature_blocks
        directory = ctx['data']['features_dir']
        T = combine_feature_blocks([sparse.load_npz(directory / k / 'X_test.npz') for k in ('words', 'chars')], [.5, .5])
        tfidf = predict_ridge(record['tfidf_model'], T)
        return fuse_predictions(tfidf, predict_saved(ctx, record['estilo_model'], valid), record['weights_estilo'])
    spec = record['spec']; ids = [COLUMNS.index(c) for c in GROUPS[spec['group']]]
    raw = ctx['X'][valid][:, ids]; B = record['scaler'].transform(raw)
    predictions = np.empty((len(valid), 5))
    if spec['algorithm'] == 'hybrid':
        fit = record['fit_indices']; Klex, Vlex = lexical_grams(ctx, fit, valid)
        A = record['scaler'].transform(record['style_train']) / np.sqrt(record['dimension'])
        Bd = B / np.sqrt(record['dimension'])
        for j, head in record['heads'].items():
            weight = head['config']['style_weight']; local = np.searchsorted(fit, head['observed_global'])
            V = (1-weight)*Vlex[:, local]+weight*(Bd @ A[local].T)
            V = V - V.mean(1)[:, None] - head['column_mean'][None, :] + head['column_mean'].mean()
            predictions[:, j] = V @ head['dual'] + head['prior']
    else:
        for j, head in record['heads'].items():
            if spec['algorithm'] == 'ridge':
                predictions[:, j] = B @ head['coef'] + head['intercept']
            else:
                predictions[:, j] = head['estimator'].predict(raw if spec['algorithm'] == 'catboost' else B)
    predictions[ctx['empty'][valid]] = record['prior']
    return np.clip(predictions, 0, 100)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='*', default=list(SPECS))
    args = parser.parse_args()
    ctx = context(Path(__file__).resolve().parents[1])
    for name in args.models:
        if name == SELECTION:
            run_selector(ctx)
        elif name == FUSION:
            run_fusion(ctx)
        else:
            run_single(ctx, name)
