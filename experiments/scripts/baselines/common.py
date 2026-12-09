"""Author-level splits, masked metrics and the common notebook result format."""

import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features.tfidf import TRAITS, assign_folds, fingerprint, read_authors


RASGOS = TRAITS
SEMILLA = 20261125
N_FOLDS = 5


def load_dataset(root, *, posts_path=None, stats_path=None, features_dir=None):
    root = Path(root)
    posts_path = Path(posts_path) if posts_path is not None else root / 'data/processed/posts_clean.csv'
    stats_path = Path(stats_path) if stats_path is not None else root / 'data/processed/authors_summary.csv'
    features_dir = Path(features_dir) if features_dir is not None else root / 'data/features/tfidf_full'
    train_path, test_path = root / 'data/authors_train.csv', root / 'data/authors_test.csv'
    train, test = read_authors(train_path, 'train'), read_authors(test_path, 'test')
    names = [a['username'] for a in train + test]
    if len(set(names)) != len(names):
        raise ValueError('Authors must be unique across train and test')
    y = np.asarray([a['labels'] for a in train], dtype=np.float64)
    folds = assign_folds(len(train), N_FOLDS, SEMILLA)
    folds_path = features_dir / 'folds.csv'
    if folds_path.exists():
        with folds_path.open(newline='') as f:
            rows = list(csv.DictReader(f))
        if [r['username'] for r in rows] != [a['username'] for a in train]:
            raise ValueError('Existing folds and training authors are not aligned')
        np.testing.assert_array_equal(folds, [int(r['fold']) for r in rows])
    with stats_path.open(newline='') as f:
        stats = {r['username']: r for r in csv.DictReader(f)}
    if set(stats) != set(names):
        raise ValueError('Preprocessing statistics and authors are not aligned')
    sources = [fingerprint(p) for p in (train_path, test_path, stats_path)]
    protocol = {
        'seed': SEMILLA, 'outer_folds': N_FOLDS, 'traits': RASGOS,
        'metric': 'mean of five trait RMSEs computed on concatenated OOF predictions',
        'missing_labels': 'ignored per trait', 'prediction_range': [0, 100],
        'empty_author_policy': 'mean of observed training labels for each trait',
        'sources': sources,
        'fold_hash': hashlib.sha256(folds.tobytes()).hexdigest(),
    }
    return {
        'root': root, 'train': train, 'test': test, 'y_train': y,
        'posts_path': posts_path, 'features_dir': features_dir,
        'mask_train': np.isfinite(y), 'folds_train': folds, 'protocol': protocol,
        'posts_train': np.asarray([int(stats[a['username']]['clean_posts']) for a in train]),
        'posts_test': np.asarray([int(stats[a['username']]['clean_posts']) for a in test]),
    }


def trait_means(y):
    y = np.asarray(y, dtype=np.float64)
    if not np.isfinite(y).any(axis=0).all():
        raise ValueError('Each trait needs an observed training label')
    return np.nanmean(y, axis=0)


def rmse_by_trait(y, predictions):
    y, predictions = np.asarray(y), np.asarray(predictions)
    if y.shape != predictions.shape or y.ndim != 2 or y.shape[1] != len(RASGOS):
        raise ValueError('Expected aligned author-by-five arrays')
    if not np.isfinite(predictions).all():
        raise ValueError('All authors need five finite predictions')
    scores = []
    for j in range(len(RASGOS)):
        observed = np.isfinite(y[:, j])
        scores.append(float(np.sqrt(np.mean((y[observed, j] - predictions[observed, j]) ** 2)))
                      if observed.any() else float('nan'))
    return np.asarray(scores)


def result_tables(modelo, datos, pred_oof, seconds):
    y, folds = datos['y_train'], datos['folds_train']
    pred_oof = np.asarray(pred_oof, dtype=np.float64)
    scores = rmse_by_trait(y, pred_oof)
    if not np.isfinite(scores).all() or np.any((pred_oof < 0) | (pred_oof > 100)):
        raise ValueError('Invalid OOF predictions')
    mask = np.isfinite(y)
    by_trait = pd.DataFrame({
        'rasgo': RASGOS + ['MEDIA'],
        'n_observados': pd.array(mask.sum(axis=0).tolist() + [None], dtype='Int64'),
        'RMSE_OOF': scores.tolist() + [float(scores.mean())],
    })
    by_fold = []
    for fold in sorted(set(folds)):
        validation = folds == fold
        values = rmse_by_trait(y[validation], pred_oof[validation])
        by_fold.append({'fold': int(fold), 'n_autores': int(validation.sum()),
                        **dict(zip(RASGOS, values)), 'RMSE_medio': float(values.mean())})
    coverage = []
    for label, rows in (('todos', np.ones(len(y), dtype=bool)),
                        ('con_texto', datos['posts_train'] > 0),
                        ('sin_texto', datos['posts_train'] == 0)):
        values = rmse_by_trait(y[rows], pred_oof[rows])
        coverage.append({'grupo': label, 'n_autores': int(rows.sum()),
                         **dict(zip(RASGOS, values)),
                         'RMSE_medio': float(np.nanmean(values)) if np.isfinite(values).any() else np.nan})
    summary = pd.DataFrame([{
        'modelo': modelo, 'RMSE_OOF_medio': float(scores.mean()),
        'RMSE_OOF_global': float(np.sqrt(np.mean((y[mask] - pred_oof[mask]) ** 2))),
        'n_autores': len(y), 'etiquetas_observadas': int(mask.sum()),
        'autores_sin_texto': int((datos['posts_train'] == 0).sum()),
        'tiempo_s': float(seconds),
    }])
    return {'resumen': summary, 'por_rasgo': by_trait,
            'por_fold': pd.DataFrame(by_fold), 'por_cobertura': pd.DataFrame(coverage)}


def show_results(tables):
    from IPython.display import display
    labels = {'resumen': 'Resumen', 'por_rasgo': 'RMSE por rasgo',
              'por_fold': 'RMSE por fold', 'por_cobertura': 'RMSE según disponibilidad de texto'}
    for key, label in labels.items():
        print(label)
        table = tables[key]
        formats = {column: '{:.3f}' for column in table if
                   column.startswith('RMSE') or column in RASGOS or column == 'tiempo_s'}
        display(table.style.format(formats, na_rep='—').hide(axis='index'))


def save_results(output_dir, modelo, datos, pred_oof, pred_test, tables,
                 config, model, extra_tables=None):
    """Update only named, generated outputs; never touch source data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_oof, pred_test = np.asarray(pred_oof), np.asarray(pred_test)
    if pred_test.shape != (len(datos['test']), len(RASGOS)) or not np.isfinite(pred_test).all():
        raise ValueError('Every test author needs five finite predictions')
    if np.any((pred_test < 0) | (pred_test > 100)):
        raise ValueError('Test predictions must lie in [0, 100]')
    np.save(output_dir / 'pred_oof.npy', pred_oof)
    np.save(output_dir / 'pred_test.npy', pred_test)
    for name, predictions, authors in (('oof', pred_oof, datos['train']),
                                        ('test', pred_test, datos['test'])):
        frame = pd.DataFrame(predictions, columns=RASGOS)
        frame.insert(0, 'username', [a['username'] for a in authors])
        if name == 'oof':
            frame.insert(1, 'fold', datos['folds_train'])
        frame.to_csv(output_dir / f'pred_{name}.csv', index=False, float_format='%.10f')
    for name, table in tables.items():
        table.to_csv(output_dir / f'{name}.csv', index=False)
    for name, table in (extra_tables or {}).items():
        table.to_csv(output_dir / f'{name}.csv', index=False)
    joblib.dump(model, output_dir / 'modelo.joblib', compress=3)
    metadata = {
        'modelo': modelo, 'protocol': datos['protocol'], 'config': config,
        'summary': tables['resumen'].iloc[0].to_dict(),
        'versions': {p: version(p) for p in ('numpy', 'scipy', 'scikit-learn', 'pandas', 'joblib')},
        'files': sorted({p.name for p in output_dir.iterdir() if p.is_file()} | {'metadata.json'}),
    }
    (output_dir / 'metadata.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(f'Resultados guardados: {output_dir}')


def compare_results(root, *, results_dir=None):
    results_dir = Path(results_dir) if results_dir is not None else Path(root) / 'data/baselines'
    directories = [results_dir / name for name in ('media', 'tfidf_words_ridge')]
    metadata = [json.loads((p / 'metadata.json').read_text()) for p in directories]
    if metadata[0]['protocol'] != metadata[1]['protocol']:
        raise ValueError('Cannot compare results from different protocols')
    tables = [pd.read_csv(p / 'por_rasgo.csv').set_index('rasgo') for p in directories]
    comparison = pd.DataFrame({m['modelo']: t['RMSE_OOF'] for m, t in zip(metadata, tables)})
    comparison['delta_RMSE_ridge_menos_media'] = comparison['tfidf_words_ridge'] - comparison['media']
    return comparison.reset_index()


def compare_models(root, names, *, results_dir=None):
    """Compare explicitly named baselines only when their author protocols match."""
    if not names or len(set(names)) != len(names):
        raise ValueError('Choose distinct baseline names')
    results_dir = Path(results_dir) if results_dir is not None else Path(root) / 'data/baselines'
    directories = [results_dir / name for name in names]
    metadata = [json.loads((p / 'metadata.json').read_text()) for p in directories]
    if any(m['protocol'] != metadata[0]['protocol'] for m in metadata[1:]):
        raise ValueError('Cannot compare results from different protocols')
    tables = [pd.read_csv(p / 'por_rasgo.csv').set_index('rasgo') for p in directories]
    if any(t.index.tolist() != tables[0].index.tolist() for t in tables[1:]):
        raise ValueError('Trait rows do not match across baselines')
    return pd.DataFrame({name: table['RMSE_OOF'] for name, table in zip(names, tables)}).reset_index()
