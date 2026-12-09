"""Ridge and strictly nested, trait-specific convex prediction fusion."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from baselines.common import N_FOLDS, RASGOS, SEMILLA, result_tables, rmse_by_trait
from baselines.lexical import multi_view_grams, ridge_grid, fit_final_ridge
from features.tfidf import fingerprint


ALPHAS = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
INNER_FOLDS = 3


def representation_signature(base):
    if base['kind'] == 'roberta':
        return {'kind': 'roberta', 'source': base['encoder']['manifest_source']}
    return {'kind': 'lexical', 'contexts': base['contexts'], 'weights': base['weights'],
            'min_df': base.get('min_df', 3), 'max_features': base.get('max_features', 200000)}


def base_grams(base, fit, validation):
    fit, validation = np.asarray(fit), np.asarray(validation)
    if base['kind'] == 'roberta':
        encoder = base['encoder']
        return (encoder['K_train'][np.ix_(fit, fit)],
                encoder['K_train'][np.ix_(validation, fit)],
                encoder['empty_train'][validation])
    K, V, empty, _, _ = multi_view_grams(
        base['counts'], fit, validation, base['weights'], base['contexts'],
        base['cache_dir'], base.get('min_df', 3), base.get('max_features', 200000))
    return K, V, empty


def inner_grid(base, y, indices, seed, alphas=ALPHAS, n_splits=INNER_FOLDS):
    """OOF predictions for each fixed alpha; cache keys include only fit labels."""
    indices = np.asarray(indices)
    signature = {'representation': representation_signature(base), 'indices': indices.tolist(),
                 'labels_sha256': hashlib.sha256(np.asarray(y[indices], dtype=np.float64).tobytes()).hexdigest(),
                 'seed': int(seed), 'folds': n_splits, 'alphas': np.asarray(alphas).tolist(), 'version': 1}
    serialized = json.dumps(signature, sort_keys=True)
    cache_dir = Path(base['cv_cache'])
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (hashlib.sha256(serialized.encode()).hexdigest() + '.npz')
    if path.exists():
        with np.load(path, allow_pickle=False) as record:
            assert record['signature'].item() == serialized
            predictions = record['predictions']
    else:
        predictions = np.full((len(indices), len(RASGOS), len(alphas)), np.nan)
        assignments = np.zeros(len(indices), dtype=int)
        for fit, valid in KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(indices):
            K, V, empty = base_grams(base, indices[fit], indices[valid])
            predictions[valid], _ = ridge_grid(K, V, y[indices[fit]], empty, alphas)
            assignments[valid] += 1
        assert np.all(assignments == 1) and np.isfinite(predictions).all()
        with tempfile.NamedTemporaryFile(dir=cache_dir, suffix='.npz', delete=False) as f:
            temporary = Path(f.name)
        try:
            np.savez_compressed(temporary, signature=np.asarray(serialized), predictions=predictions)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    scores = np.stack([rmse_by_trait(y[indices], predictions[:, :, a])
                       for a in range(len(alphas))], axis=1)
    return np.asarray(alphas)[scores.argmin(axis=1)], scores


def base_predict(base, y, fit, validation, selected):
    alphas = np.unique(selected)
    K, V, empty = base_grams(base, fit, validation)
    grid, _ = ridge_grid(K, V, y[fit], empty, alphas)
    return np.column_stack([grid[:, j, np.flatnonzero(alphas == selected[j])[0]]
                            for j in range(len(RASGOS))])


def convex_weights(y, lexical, neural):
    """One constrained least-squares coefficient per trait; ignore missing labels."""
    y, lexical, neural = map(np.asarray, (y, lexical, neural))
    if y.shape != lexical.shape or y.shape != neural.shape or y.shape[1] != len(RASGOS):
        raise ValueError('Expected aligned author-by-five arrays')
    if not np.isfinite(lexical).all() or not np.isfinite(neural).all():
        raise ValueError('Fusion needs finite base predictions for every author')
    weights = []
    for j in range(len(RASGOS)):
        mask = np.isfinite(y[:, j])
        if not mask.any():
            raise ValueError('Each trait needs an observed calibration label')
        difference = neural[mask, j] - lexical[mask, j]
        denominator = difference @ difference
        weight = (difference @ (y[mask, j] - lexical[mask, j])) / denominator if denominator > 0 else 0.0
        weights.append(np.clip(weight, 0, 1))
    return np.asarray(weights)


def fuse_predictions(lexical, neural, weights):
    weights = np.asarray(weights)
    if weights.shape != (len(RASGOS),) or np.any((weights < 0) | (weights > 1)):
        raise ValueError('Expected five weights in [0, 1]')
    return np.clip((1 - weights) * lexical + weights * neural, 0, 100)


def calibration_oof(bases, y, indices, seed, alphas=ALPHAS):
    """Meta OOF whose base alpha is tuned strictly inside each meta training set."""
    indices = np.asarray(indices)
    predictions = np.full((len(indices), 2, len(RASGOS)), np.nan)
    meta_folds = np.full(len(indices), -1)
    tuning = []
    for inner, (fit, valid) in enumerate(KFold(n_splits=INNER_FOLDS, shuffle=True,
                                              random_state=seed).split(indices)):
        for number, base in enumerate(bases):
            selected, _ = inner_grid(base, y, indices[fit], seed + 1000 + inner + 1, alphas)
            predictions[valid, number] = base_predict(base, y, indices[fit], indices[valid], selected)
            tuning.append({'meta_fold': inner, 'base': base['kind'],
                           'alpha_seed': seed + 1000 + inner + 1,
                           **dict(zip(RASGOS, selected))})
        meta_folds[valid] = inner
    assert np.isfinite(predictions).all() and (meta_folds >= 0).all()
    return predictions, meta_folds, tuning


def outer_fusion(bases, y, fit, valid, fold, alphas=ALPHAS):
    """Outer labels are never read when selecting alphas or fusion weights."""
    with threadpool_limits(limits=4):
        seed = SEMILLA + fold + 1
        calibration, meta_folds, tuning = calibration_oof(bases, y, fit, seed, alphas)
        weights = convex_weights(y[fit], calibration[:, 0], calibration[:, 1])
        base_predictions, selected_rows = [], []
        for base in bases:
            selected, _ = inner_grid(base, y, fit, seed, alphas)
            selected_rows.append({'fold': fold, 'base': base['kind'], **dict(zip(RASGOS, selected))})
            base_predictions.append(base_predict(base, y, fit, valid, selected))
        predictions = fuse_predictions(*base_predictions, weights)
    print(f'Externo {fold}: pesos RoBERTa {np.round(weights, 3)}', flush=True)
    return {'fold': fold, 'valid': valid, 'predictions': predictions,
            'base_predictions': base_predictions, 'weights': weights,
            'fit': fit, 'calibration': calibration, 'meta_folds': meta_folds,
            'tuning': tuning, 'selected': selected_rows}


def run_single(model_name, datos, base, X_train, X_test, assets=None):
    started = time.perf_counter()
    y, folds = datos['y_train'], datos['folds_train']
    predictions = np.full_like(y, np.nan)
    selected_rows, search_rows = [], []
    with threadpool_limits(limits=4):
        for fold in range(N_FOLDS):
            fit, valid = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            selected, scores = inner_grid(base, y, fit, SEMILLA + fold + 1)
            predictions[valid] = base_predict(base, y, fit, valid, selected)
            selected_rows.append({'fold': fold, **dict(zip(RASGOS, selected))})
            search_rows.extend({'fold': fold, 'rasgo': trait, 'alpha': float(alpha),
                                'RMSE_interno': float(scores[j, a])}
                               for j, trait in enumerate(RASGOS) for a, alpha in enumerate(ALPHAS))
            print(f'Externo {fold}: RMSE medio {rmse_by_trait(y[valid], predictions[valid]).mean():.3f}', flush=True)
        selected, scores = inner_grid(base, y, np.arange(len(y)), SEMILLA + 10000)
        model, test = fit_final_ridge(X_train, X_test, y, selected)
    model.update(kind=model_name, **(assets or {}))
    tables = result_tables(model_name, datos, predictions, time.perf_counter() - started)
    extras = {'alphas_por_fold': pd.DataFrame(selected_rows), 'busqueda_interna': pd.DataFrame(search_rows),
              'alphas_finales': pd.DataFrame({'rasgo': RASGOS, 'alpha': selected}),
              'busqueda_final': pd.DataFrame([
                  {'rasgo': trait, 'alpha': float(alpha), 'RMSE_interno': float(scores[j, a])}
                  for j, trait in enumerate(RASGOS) for a, alpha in enumerate(ALPHAS)])}
    config = {'representation': representation_signature(base), 'alpha_grid': ALPHAS.tolist(),
              'inner_folds': INNER_FOLDS, 'final_alphas': selected.tolist(),
              'solver': 'exact centered dual Ridge', 'threads': 4}
    return {'pred_oof': predictions, 'pred_test': test, 'model': model, 'tables': tables,
            'extra_tables': extras, 'config': config}


def run_late_fusion(model_name, datos, bases, base_result_dirs, n_jobs=3):
    """Three layers: outer evaluation, meta OOF, and base-alpha CV inside meta fit."""
    started = time.perf_counter()
    y, folds = datos['y_train'], datos['folds_train']
    # Thread counts are set inside every worker, including BLAS eigensolvers.
    temp = datos['root'] / '.joblib'
    temp.mkdir(exist_ok=True)
    tasks = [(np.flatnonzero(folds != fold), np.flatnonzero(folds == fold), fold)
             for fold in range(N_FOLDS)]
    results = joblib.Parallel(n_jobs=n_jobs, backend='loky', temp_folder=str(temp))(
        joblib.delayed(outer_fusion)(bases, y, fit, valid, fold) for fit, valid, fold in tasks)
    predictions = np.full_like(y, np.nan)
    base_oof = [np.full_like(y, np.nan), np.full_like(y, np.nan)]
    weight_rows, selected_rows, calibration_rows, tuning_rows = [], [], [], []
    for result in results:
        fold, valid = result['fold'], result['valid']
        predictions[valid] = result['predictions']
        for number in range(2):
            base_oof[number][valid] = result['base_predictions'][number]
        for j, trait in enumerate(RASGOS):
            weight_rows.append({'fold': fold, 'rasgo': trait, 'peso_roberta': result['weights'][j],
                                'peso_tfidf': 1 - result['weights'][j],
                                'n_observados_calibracion': int(np.isfinite(y[result['fit'], j]).sum())})
        selected_rows.extend(result['selected'])
        tuning_rows.extend({'outer_fold': fold, **row} for row in result['tuning'])
        for local, author in enumerate(result['fit']):
            calibration_rows.append({'outer_fold': fold, 'author_row': int(author),
                                     'meta_fold': int(result['meta_folds'][local]),
                                     **{f'{kind}_{trait}': result['calibration'][local, number, j]
                                        for number, kind in enumerate(('tfidf', 'roberta'))
                                        for j, trait in enumerate(RASGOS)}})
    base_records, models, test_predictions = [], [], []
    for number, directory in enumerate(map(Path, base_result_dirs)):
        record = json.loads((directory / 'metadata.json').read_text())
        assert record['protocol'] == datos['protocol']
        np.testing.assert_allclose(base_oof[number], np.load(directory / 'pred_oof.npy'), atol=1e-8, rtol=0)
        base_records.append(fingerprint(directory / 'metadata.json'))
        models.append(joblib.load(directory / 'modelo.joblib'))
        test_predictions.append(np.load(directory / 'pred_test.npy'))
    with threadpool_limits(limits=4):
        calibration, meta_folds, final_tuning = calibration_oof(
            bases, y, np.arange(len(y)), SEMILLA + 10000)
    weights = convex_weights(y, calibration[:, 0], calibration[:, 1])
    for local in range(len(y)):
        calibration_rows.append({'outer_fold': 'final', 'author_row': local,
                                 'meta_fold': int(meta_folds[local]),
                                 **{f'{kind}_{trait}': calibration[local, number, j]
                                    for number, kind in enumerate(('tfidf', 'roberta'))
                                    for j, trait in enumerate(RASGOS)}})
    tuning_rows.extend({'outer_fold': 'final', **row} for row in final_tuning)
    test = fuse_predictions(*test_predictions, weights)
    config = {'base_results': base_records, 'representations': [representation_signature(b) for b in bases],
              'alpha_grid': ALPHAS.tolist(), 'meta_folds': INNER_FOLDS,
              'base_alpha_folds_inside_each_meta_training': INNER_FOLDS,
              'meta_seed': 'SEMILLA + outer_fold + 1; final SEMILLA + 10000',
              'base_tuning_seed': 'meta_seed + 1000 + meta_fold + 1',
              'weight_fit': 'closed-form convex least squares per observed trait on strictly nested base OOF',
              'final_weights_roberta': weights.tolist(), 'outer_base_predictions_identical_to_standalone': True}
    model = {'kind': 'late_fusion', 'lexical_model': models[0], 'roberta_model': models[1],
             'weights_roberta': weights, 'traits': RASGOS}
    extras = {'pesos_por_fold': pd.DataFrame(weight_rows),
              'pesos_finales': pd.DataFrame({'rasgo': RASGOS, 'peso_roberta': weights, 'peso_tfidf': 1 - weights}),
              'alphas_base_por_fold': pd.DataFrame(selected_rows),
              'alphas_meta_entrenamiento': pd.DataFrame(tuning_rows),
              'calibracion_oof': pd.DataFrame(calibration_rows)}
    tables = result_tables(model_name, datos, predictions, time.perf_counter() - started)
    return {'pred_oof': predictions, 'pred_test': test, 'model': model, 'tables': tables,
            'extra_tables': extras, 'config': config}
