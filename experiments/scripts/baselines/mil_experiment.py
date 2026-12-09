"""Nested author-level evaluation of a mean control and linear-attention MIL."""

import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from baselines.common import N_FOLDS, RASGOS, SEMILLA, result_tables, rmse_by_trait, save_results
from baselines.late_fusion import ALPHAS
from baselines.mil import (QUERY_L2, TRAINING, candidates_for, fit_grid, predict_mil,
                           refit_fixed_epochs)
from features.roberta import atomic_json
from features.tfidf import fingerprint


def select_configuration(data, y, indices, attention, seed, settings=None, alphas=ALPHAS, query_l2=QUERY_L2):
    indices = np.asarray(indices)
    settings = dict(TRAINING if settings is None else settings)
    candidates = candidates_for(attention, alphas, query_l2)
    oof = np.full((len(candidates), len(indices), len(RASGOS)), np.nan)
    fits, partitions = [], []
    for inner, (fit, valid) in enumerate(KFold(3, shuffle=True, random_state=seed).split(indices)):
        fitted = fit_grid(data, y, indices[fit], indices[valid], attention, candidates,
                          settings, seed + inner + 1, alphas)
        oof[:, valid] = fitted['predictions']
        fits.append(fitted)
        partitions.append({'meta_fold': inner, 'seed': seed + inner + 1,
                           'train_author_rows': indices[fit].tolist(),
                           'validation_author_rows': indices[valid].tolist()})
        print(f'Interno {inner}: {len(candidates)} configuraciones; '
              f'{len(fitted["val_history"])-1} épocas máximas', flush=True)
    scores = np.stack([rmse_by_trait(y[indices], values) for values in oof])
    selected = scores.argmin(axis=0)
    alpha = np.asarray([candidates[c][0] for c in selected])
    qreg = np.asarray([candidates[c][1] for c in selected])
    # Each trait refits for a prespecified median of its three inner best epochs.
    epochs = np.asarray([int(np.median([f['best_epochs'][c, r] for f in fits]))
                         for r, c in enumerate(selected)])
    search, histories, chosen = [], [], []
    for r, trait in enumerate(RASGOS):
        c = selected[r]
        chosen.append({'rasgo': trait, 'alpha': alpha[r], 'query_l2': qreg[r],
                       'epocas_refit': int(epochs[r]), 'RMSE_interno': float(scores[c, r]),
                       'epocas_internas': json.dumps([int(f['best_epochs'][c, r]) for f in fits])})
        for candidate, (a, q) in enumerate(candidates):
            search.append({'rasgo': trait, 'alpha': a, 'query_l2': q,
                           'RMSE_interno': float(scores[candidate, r]), 'seleccionada': candidate == c})
        for inner, fitted in enumerate(fits):
            for epoch in range(int(fitted['stop_epochs'][c, r]) + 1):
                histories.append({'inner_fold': inner, 'rasgo': trait, 'epoch': epoch,
                                  'MSE_train_normalizado': float(fitted['train_history'][epoch, c, r]),
                                  'RMSE_validacion': float(fitted['val_history'][epoch, c, r]),
                                  'mejor_epoch': int(fitted['best_epochs'][c, r]),
                                  'alpha': alpha[r], 'query_l2': qreg[r]})
    return {'alpha': alpha, 'query_l2': qreg, 'epochs': epochs, 'search': search,
            'history': histories, 'chosen': chosen, 'partitions': partitions}


def outer_fit(data, y, fit, valid, attention, fold, settings=None, alphas=ALPHAS, query_l2=QUERY_L2):
    """The external labels are never read by selection, stopping, or refit."""
    selection = select_configuration(data, y, fit, attention, SEMILLA + fold + 1,
                                     settings, alphas, query_l2)
    model, training = refit_fixed_epochs(data, y, fit, attention, selection['alpha'],
                                        selection['query_l2'], selection['epochs'], settings, alphas)
    predictions, weights = predict_mil(model, data, valid)
    return {'model': model, 'predictions': predictions, 'weights': weights,
            'selection': selection, 'training': training}


def attention_diagnostics(weights, counts, split):
    rows = []
    nonempty = counts > 0
    for r, trait in enumerate(RASGOS):
        values = weights[nonempty, :, r]
        entropy = -(values * np.log(np.maximum(values, 1e-30))).sum(axis=1)
        rows.append({'conjunto': split, 'rasgo': trait, 'n_autores_con_bloques': int(nonempty.sum()),
                     'media_bloques_disponibles': float(counts[nonempty].mean()),
                     'entropia_media': float(entropy.mean()),
                     'bloques_efectivos_medios': float(np.exp(entropy).mean()),
                     'peso_maximo_medio': float(values.max(axis=1).mean())})
    return rows


def run_mil_experiment(root, datos, bags, attention):
    started = time.perf_counter()
    model_name = 'mil_trait_attention_linear' if attention else 'mil_mean_linear'
    directory = Path(root) / 'data/baselines_v2' / model_name
    signature = {'data': bags['signature'], 'attention': attention, 'settings': TRAINING,
                 'alpha_grid': ALPHAS.tolist(), 'query_l2_grid': list(QUERY_L2) if attention else [0.0],
                 'engine': fingerprint(Path(__file__).with_name('mil.py')),
                 'evaluation': fingerprint(Path(__file__)), 'version': 1}
    if (directory / 'metadata.json').exists():
        saved = json.loads((directory / 'metadata.json').read_text())
        if saved['protocol'] != datos['protocol'] or saved['config']['experiment_signature'] != signature:
            raise ValueError('Existing MIL results differ from current experiment; choose a fresh output directory')
        return {'model_name': model_name, 'output_dir': directory,
                'tables': {name: pd.read_csv(directory / f'{name}.csv')
                           for name in ('resumen', 'por_rasgo', 'por_fold', 'por_cobertura')},
                'selection': pd.read_csv(directory / 'seleccion_por_fold.csv'), 'reused': True}
    directory.mkdir(parents=True, exist_ok=True)
    fold_models = directory / 'fold_models'
    fold_models.mkdir(exist_ok=True)
    y, folds = datos['y_train'], datos['folds_train']
    n_train = len(y)
    predictions = np.full_like(y, np.nan)
    attention_oof = np.zeros((n_train, bags['bags'].shape[1], len(RASGOS)), dtype=np.float32)
    selected_rows, search_rows, history_rows, refit_rows, fit_rows, partitions = [], [], [], [], [], []

    def record_selection(selection, fold):
        selected_rows.extend({'outer_fold': fold, **row} for row in selection['chosen'])
        search_rows.extend({'outer_fold': fold, **row} for row in selection['search'])
        history_rows.extend({'outer_fold': fold, **row} for row in selection['history'])
        partitions.append({'outer_fold': fold, 'inner_partitions': selection['partitions']})

    def record_refit(model, history, fold):
        for r, trait in enumerate(RASGOS):
            for epoch in range(int(model['epochs'][r]) + 1):
                refit_rows.append({'outer_fold': fold, 'rasgo': trait, 'epoch': epoch,
                                   'MSE_train_normalizado': float(history[epoch, r])})

    for fold in range(N_FOLDS):
        fit, valid = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        print(f'\n{model_name}: externo {fold}', flush=True)
        result = outer_fit(bags, y, fit, valid, attention, fold)
        predictions[valid] = result['predictions']
        attention_oof[valid] = result['weights']
        record_selection(result['selection'], fold)
        record_refit(result['model'], result['training'], fold)
        joblib.dump(result['model'], fold_models / f'fold_{fold}.joblib', compress=3)
        train_predictions, _ = predict_mil(result['model'], bags, fit)
        train_scores, valid_scores = rmse_by_trait(y[fit], train_predictions), rmse_by_trait(y[valid], predictions[valid])
        for r, trait in enumerate(RASGOS):
            fit_rows.append({'outer_fold': fold, 'rasgo': trait, 'RMSE_train': train_scores[r],
                             'RMSE_validacion_externa': valid_scores[r],
                             'norma_query': float(np.linalg.norm(result['model']['state']['queries'][r])),
                             'norma_cabeza': float(np.linalg.norm(result['model']['state']['head'][r]))})
        print(f'Externo {fold}: RMSE medio {valid_scores.mean():.3f}; '
              f'épocas refit {result["model"]["epochs"]}', flush=True)
    print(f'\n{model_name}: selección y ajuste final', flush=True)
    indices = np.arange(n_train)
    selection = select_configuration(bags, y, indices, attention, SEMILLA + 10000)
    model, training = refit_fixed_epochs(bags, y, indices, attention, selection['alpha'],
                                        selection['query_l2'], selection['epochs'])
    record_selection(selection, 'final')
    record_refit(model, training, 'final')
    test, attention_test = predict_mil(model, bags, np.arange(n_train, len(bags['counts'])))
    np.save(directory / 'attention_oof.npy', attention_oof)
    np.save(directory / 'attention_test.npy', attention_test)
    atomic_json(directory / 'particiones_internas.json', partitions)
    diagnostics = attention_diagnostics(attention_oof, bags['counts'][:n_train], 'OOF')
    diagnostics += attention_diagnostics(attention_test, bags['counts'][n_train:], 'test')
    extras = {'seleccion_por_fold': pd.DataFrame(selected_rows), 'busqueda_interna': pd.DataFrame(search_rows),
              'historial_validacion_interna': pd.DataFrame(history_rows),
              'historial_refit': pd.DataFrame(refit_rows), 'ajuste_por_fold': pd.DataFrame(fit_rows),
              'diagnostico_atencion': pd.DataFrame(diagnostics)}
    parameter_count = len(RASGOS) * (bags['features'].shape[1] + 1)
    if attention:
        parameter_count += len(RASGOS) * bags['features'].shape[1]
    config = {'experiment_signature': signature, 'max_blocks': 64, 'encoder_frozen': True,
              'encoder_trainable_parameters': 0, 'trainable_parameters': parameter_count,
              'head': 'independent affine head per trait after author L2',
              'attention': 'independent linear query per trait' if attention else 'fixed zero queries; uniform weights',
              'warm_start': 'exact Ridge on training-only uniform features for each candidate alpha',
              'objective': 'sum_r[MSE_r/100^2 + alpha_r/n_r*||head_r||^2 + query_l2_r*||q_r||^2]',
              'target_scale': 100, 'optimizer': 'full-batch Adam; same learning rate and epsilon',
              'inner_folds': 3, 'inner_seeds': 'SEMILLA + outer_fold + 1; final SEMILLA + 10000',
              'epoch_selection': 'per-trait inner early stopping; median inner best epochs for fixed refit',
              'external_validation_used_for_stopping': False,
              'epochs_final': model['epochs'].tolist(), 'alpha_final': model['alpha'].tolist(),
              'query_l2_final': model['query_l2'].tolist()}
    model['data_signature'] = bags['signature']
    tables = result_tables(model_name, datos, predictions, time.perf_counter() - started)
    save_results(directory, model_name, datos, predictions, test, tables, config, model, extras)
    return {'model_name': model_name, 'output_dir': directory, 'tables': tables,
            'selection': extras['seleccion_por_fold'], 'reused': False}
