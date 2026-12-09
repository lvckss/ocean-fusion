"""OOF residual correlations and fixed-cohort representation diagnostics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from baselines.common import RASGOS, rmse_by_trait
from baselines.experiment_inputs import load_experiment_data
from features.tfidf import fingerprint


def correlation(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def residual_table(y, neural, lexical, rows=None):
    y, neural, lexical = map(np.asarray, (y, neural, lexical))
    if y.shape != neural.shape or y.shape != lexical.shape or y.shape[1] != len(RASGOS):
        raise ValueError('Expected aligned author-by-five arrays')
    if not np.isfinite(neural).all() or not np.isfinite(lexical).all():
        raise ValueError('OOF predictions must be finite')
    rows = np.ones(len(y), bool) if rows is None else np.asarray(rows, dtype=bool)
    records = []
    for r, trait in enumerate(RASGOS):
        mask = rows & np.isfinite(y[:, r])
        e_r = y[mask, r] - neural[mask, r]
        e_t = y[mask, r] - lexical[mask, r]
        pearson = correlation(e_r, e_t)
        rho = float(spearmanr(e_r, e_t).statistic) if np.isfinite(pearson) else float('nan')
        total_variation = float(np.sum((y[mask, r] - y[mask, r].mean())**2)) if mask.any() else 0.0
        records.append({'rasgo': trait, 'n_observados': int(mask.sum()),
                        'RMSE_roberta': float(np.sqrt(np.mean(e_r**2))) if len(e_r) else np.nan,
                        'RMSE_tfidf': float(np.sqrt(np.mean(e_t**2))) if len(e_t) else np.nan,
                        'pearson_residuos': pearson, 'spearman_residuos': rho,
                        'correlacion_predicciones': correlation(neural[mask, r], lexical[mask, r]),
                        'R2_roberta': 1-float(e_r @ e_r)/total_variation if total_variation else np.nan,
                        'R2_tfidf': 1-float(e_t @ e_t)/total_variation if total_variation else np.nan,
                        'sesgo_roberta': float(e_r.mean()) if len(e_r) else np.nan,
                        'sesgo_tfidf': float(e_t.mean()) if len(e_t) else np.nan})
    return pd.DataFrame(records)


def export_diagnostics(root):
    root = Path(root)
    data = load_experiment_data(root)
    results = root / 'data/baselines_v2'
    output = results / 'representation_diagnostics'
    output.mkdir(exist_ok=True)
    authors = pd.read_csv(root / 'data/features_v2/roberta_blocks_64x512/authors.csv').iloc[:len(data['train'])]
    assert authors['username'].tolist() == [a['username'] for a in data['train']]
    available = authors['candidate_blocks'].to_numpy()
    models, records = {}, {}
    for directory in sorted(results.iterdir()):
        if not (directory / 'metadata.json').exists():
            continue
        record = json.loads((directory / 'metadata.json').read_text())
        if record['protocol'] != data['protocol']:
            raise ValueError(f'Protocol mismatch: {directory.name}')
        models[directory.name] = np.load(directory / 'pred_oof.npy')
        records[directory.name] = fingerprint(directory / 'metadata.json')
    pairs = [('tfidf_historial_completo', 'roberta_ridge', 'tfidf_words_chars_ridge'),
             ('mismos_bloques', 'roberta_matched_ridge', 'tfidf_words_chars_matched_ridge')]
    if 'roberta_mean_std_ridge' in models:
        pairs.append(('media_std_tfidf_completo', 'roberta_mean_std_ridge', 'tfidf_words_chars_ridge'))
    correlations, by_fold = [], []
    for label, neural, lexical in pairs:
        for group, mask in (('todos', np.ones(len(available), bool)), ('con_texto', available > 0),
                             ('al_menos_64_disponibles', available >= 64)):
            frame = residual_table(data['y_train'], models[neural], models[lexical], mask)
            frame.insert(0, 'grupo', group); frame.insert(0, 'comparacion', label)
            correlations.append(frame)
        for fold in range(5):
            frame = residual_table(data['y_train'], models[neural], models[lexical], data['folds_train'] == fold)
            frame.insert(0, 'fold', fold); frame.insert(0, 'comparacion', label)
            by_fold.append(frame)
    correlation_frame = pd.concat(correlations, ignore_index=True)
    correlation_frame.to_csv(output / 'correlaciones_residuos.csv', index=False)
    pd.concat(by_fold, ignore_index=True).to_csv(output / 'correlaciones_por_fold.csv', index=False)
    groups = [('0', available == 0), ('1-7', (available >= 1) & (available < 8)),
              ('8-15', (available >= 8) & (available < 16)), ('16-31', (available >= 16) & (available < 32)),
              ('32-63', (available >= 32) & (available < 64)), ('64-127', (available >= 64) & (available < 128)),
              ('128-511', (available >= 128) & (available < 512)), ('512+', available >= 512)]
    rows = []
    for name, predictions in models.items():
        for label, mask in groups:
            if not mask.any():
                continue
            scores = rmse_by_trait(data['y_train'][mask], predictions[mask])
            rows.append({'modelo': name, 'bloques_disponibles': label, 'n_autores': int(mask.sum()),
                         **dict(zip(RASGOS, scores)), 'RMSE_medio': float(np.nanmean(scores))})
    pd.DataFrame(rows).to_csv(output / 'rendimiento_por_bloques_disponibles.csv', index=False)
    roberta_traits = pd.read_csv(results / 'roberta_ridge/por_rasgo.csv')
    roberta_traits.to_csv(output / 'roberta_por_rasgo.csv', index=False)
    manifest = {'models': records, 'protocol': data['protocol'],
                'residual_definition': 'observed y minus external OOF prediction, per trait',
                'no_fusion_weights_fitted_from_these_correlations': True,
                'availability_source': fingerprint(root / 'data/features_v2/roberta_blocks_64x512/authors.csv'),
                'availability': 'candidate blocks before the 64-block sample',
                'caution': 'Natural availability cohorts differ in authors and target distributions; descriptive, not causal.'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return {'output_dir': output, 'correlations': correlation_frame, 'traits': roberta_traits,
            'availability': pd.DataFrame(rows)}


if __name__ == '__main__':
    export_diagnostics(Path(__file__).resolve().parents[1])
