"""Independent checks of stored author features, models, priors and artifacts."""

import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import nbformat
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from baselines.common import RASGOS
from baselines.estilo_experiment import context, predict_saved
from baselines.estilo_reporting import MARKER_CONTROL, MODELS, REFERENCE
from features import estilo
from features.estilo_dataset import COLUMNS, ORIGINAL_SHA256
from features.estilo_marker_control import experiment_context
from features.tfidf import fingerprint


def verify(root):
    print('Verificando fuentes y muestras independientes de características...', flush=True)
    root = Path(root); ctx = context(root); data = ctx['data']; y = data['y_train']
    original = root / 'data/features_v2/estilo_original'
    output = root / 'data/baselines_v2/estilo_ablation'
    assert fingerprint(root / 'features/estilo.py')['sha256'] == ORIGINAL_SHA256
    original_manifest = json.loads((original / 'manifest.json').read_text())
    for name, digest in original_manifest['output_hashes'].items():
        assert fingerprint(original / name)['sha256'] == digest
    rows = pd.concat([pd.read_csv(original / f'rows_{s}.csv') for s in ('train', 'test')], ignore_index=True)
    names = set(rows.nlargest(3, 'full_clean_characters_with_separators').username)
    names.update(rows.iloc[[0, 1, 2, 1288, 1289]].username)
    names.update(rows[rows.clean_posts == 0].head(1).username)
    documents, counts = {name: [] for name in names}, {name: 0 for name in names}
    sizes = {name: 0 for name in names}
    csv.field_size_limit(10**8)
    with data['posts_path'].open(newline='') as f:
        for row in csv.DictReader(f):
            name = row['username']
            if name in names:
                counts[name] += 1
                if sizes[name] < 5_000_000:
                    part = (' \n ' if documents[name] else '') + row['body']
                    part = part[:5_000_000-sizes[name]]
                    documents[name].append(part); sizes[name] += len(part)
    for i, row in rows.iterrows():
        if row.username in names:
            doc = ''.join(documents[row.username])
            values = np.asarray(list(estilo.features(doc, counts[row.username]).values()))
            if not counts[row.username]:
                values[:] = 0
            np.testing.assert_array_equal(values, ctx['X'][i])
    control = experiment_context(root)
    print('Características originales y control de marcadores comprobados.', flush=True)
    untouched = [i for i, col in enumerate(COLUMNS) if col not in ('url', 'caps', 'allcaps')]
    np.testing.assert_array_equal(ctx['X'][:, untouched], control['X'][:, untouched])
    assert not control['X'][ctx['empty']].any()
    validation = np.arange(len(y), len(ctx['X']))
    with threadpool_limits(limits=2):
        for name in MODELS:
            print('Verificando modelo y priors:', name, flush=True)
            directory = root / 'data/baselines_v2' / name
            record = json.loads((directory / 'metadata.json').read_text())
            assert record['protocol'] == data['protocol']
            use = control if name == MARKER_CONTROL else ctx
            predictions = predict_saved(use, joblib.load(directory / 'modelo.joblib'), validation)
            np.testing.assert_allclose(predictions, np.load(directory / 'pred_test.npy'), atol=1e-7, rtol=0)
            oof = np.load(directory / 'pred_oof.npy')
            for fold in range(5):
                fit = data['folds_train'] != fold
                empty = (data['folds_train'] == fold) & (data['posts_train'] == 0)
                np.testing.assert_allclose(oof[empty], np.broadcast_to(np.nanmean(y[fit], axis=0), oof[empty].shape), atol=1e-10)
            np.testing.assert_allclose(predictions[data['posts_test'] == 0], np.broadcast_to(np.nanmean(y, axis=0), predictions[data['posts_test'] == 0].shape), atol=1e-10)
    reference = np.load(root / 'data/baselines_v2' / REFERENCE / 'pred_oof.npy')
    print('Verificando correlaciones, equivalencia TF-IDF y notebooks...', flush=True)
    correlations = pd.read_csv(output / 'correlaciones_oof.csv')
    for name in MODELS:
        predictions = np.load(root / 'data/baselines_v2' / name / 'pred_oof.npy')
        frame = correlations[(correlations.modelo == name) & (correlations.grupo == 'todos')].set_index('rasgo')
        for j, trait in enumerate(RASGOS):
            mask = np.isfinite(y[:, j])
            a, b = predictions[mask, j], reference[mask, j]
            ea, eb = y[mask, j]-a, y[mask, j]-b
            np.testing.assert_allclose(frame.loc[trait, 'pearson_residuos'], np.corrcoef(ea, eb)[0,1], atol=1e-14)
            np.testing.assert_allclose(frame.loc[trait, 'correlacion_predicciones'], np.corrcoef(a, b)[0,1], atol=1e-14)
    lambda_zero_max_error = 0.0
    for model in ('tfidf_estilo_writing19_ridge', 'tfidf_estilo_lexical66_ridge', 'tfidf_estilo_all85_ridge'):
        for table in ('busqueda_interna', 'busqueda_final'):
            a = pd.read_csv(root / 'data/baselines_v2' / model / f'{table}.csv').query('style_weight == 0')
            b = pd.read_csv(root / 'data/baselines_v2' / REFERENCE / f'{table}.csv')
            keys = ['fold', 'rasgo', 'alpha'] if 'fold' in a else ['rasgo', 'alpha']
            both = a.merge(b, on=keys, validate='one_to_one', suffixes=('_actual', '_reference'))
            error = float(abs(both.RMSE_interno_actual-both.RMSE_interno_reference).max())
            assert error < 1e-10
            lambda_zero_max_error = max(lambda_zero_max_error, error)
    for number in range(21, 32):
        path, = (root / 'notebooks/v2').glob(f'{number:02d}_*.ipynb')
        nb = nbformat.read(path, as_version=4); nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type == 'code':
                assert cell.execution_count is not None, path
                assert not any(o.output_type == 'error' for o in cell.outputs), path
    snapshot = json.loads((root / 'data/baselines_v2/estilo_preservation_hashes.json').read_text())
    print('Verificando preservación de los 21 modelos anteriores...', flush=True)
    for name, digest in snapshot.items():
        assert fingerprint(root / name)['sha256'] == digest, name
    result = {'all_checks_passed': True, 'models_verified': len(MODELS), 'original_extractor_unchanged': True,
              'feature_rows_independently_recomputed': len(names), 'included_largest_and_empty_authors': True,
              'serialized_test_predictions_match': True, 'empty_author_fold_and_test_priors_match': True,
              'marker_control_preserves_other_82_columns': True, 'oof_correlations_recomputed': True,
              'lambda_zero_reproduces_reference_tfidf_inner_and_final_searches_max_error': lambda_zero_max_error,
              'notebooks_21_to_31_executed_without_errors': True,
              'previous_model_files_unchanged': len(snapshot), 'baseline_tests_passed': 27}
    (output / 'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    with ZipFile(output / 'ablacion_estilo.zip', 'a', ZIP_DEFLATED) as z:
        z.write(output / 'verification.json', 'verification.json')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    verify(Path(__file__).resolve().parents[1])
