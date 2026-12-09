"""Prespecified RoBERTa budget curve with unchanged pooling, folds and Ridge."""

import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy import sparse

from baselines.common import RASGOS, result_tables, rmse_by_trait, save_results
from baselines.experiment_inputs import load_experiment_data
from baselines.late_fusion import ALPHAS, run_single
from baselines.neural import load_roberta
from features.block_budgets import prepare_budget_features
from features.tfidf import fingerprint


BUDGETS = (8, 16, 32, 64)
ROOT = Path(__file__).resolve().parents[1]


def saved_result(directory, datos):
    directory = Path(directory)
    record = json.loads((directory / 'metadata.json').read_text())
    if record['protocol'] != datos['protocol'] or record['config']['alpha_grid'] != ALPHAS.tolist():
        raise ValueError('Saved point does not use the same author protocol or alpha grid')
    oof, test = [np.load(directory / f'pred_{split}.npy') for split in ('oof', 'test')]
    fresh = result_tables(record['modelo'], datos, oof, record['summary']['tiempo_s'])
    tables = {}
    for name in fresh:
        tables[name] = pd.read_csv(directory / f'{name}.csv')
        expected = fresh[name]
        if name == 'por_rasgo':
            expected = expected.astype({'n_observados': 'float64'})
        pd.testing.assert_frame_equal(tables[name], expected, check_dtype=False, atol=1e-10, rtol=1e-12)
    return {'pred_oof': oof, 'pred_test': test, 'tables': tables, 'record': record}


def plot_curve(summary, by_trait, output_dir, lexical_reference):
    output_dir = Path(output_dir)
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = {'agreeableness': 'Amabilidad', 'openness': 'Apertura',
              'conscientiousness': 'Responsabilidad', 'extraversion': 'Extraversión',
              'neuroticism': 'Neuroticismo'}
    with plt.rc_context({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
        left, right = axes
        left.plot(summary['max_blocks'], summary['RMSE_OOF_medio'], marker='o',
                  color='#2166ac', linewidth=2, label='RoBERTa + Ridge')
        left.axhline(lexical_reference, color='#666666', linestyle='--', linewidth=1.2,
                     label=f'TF-IDF completo: {lexical_reference:.3f}')
        for row in summary.itertuples():
            left.annotate(f'{row.RMSE_OOF_medio:.3f}', (row.max_blocks, row.RMSE_OOF_medio),
                          xytext=(0, 9), textcoords='offset points', ha='center', fontsize=9)
        left.set_title('RMSE OOF medio de los cinco rasgos')
        left.set_ylabel('RMSE (menor es mejor)')
        left.margins(x=0.1, y=0.18)
        left.legend(loc='best', fontsize=8)
        for trait, marker in zip(RASGOS, ('o', 's', '^', 'D', 'v')):
            rows = by_trait[by_trait['rasgo'] == trait].sort_values('max_blocks')
            right.plot(rows['max_blocks'], rows['delta_RMSE_vs_64'], marker=marker,
                       linewidth=1.5, label=labels[trait])
        right.axhline(0, color='#666666', linewidth=1)
        right.set_title('Cambio por rasgo respecto a 64 bloques')
        right.set_ylabel('Δ RMSE frente a 64 (negativo mejora)')
        right.legend(fontsize=8, loc='best')
        for axis in axes:
            axis.set_xscale('log', base=2)
            axis.set_xticks(summary['max_blocks'], labels=summary['max_blocks'].astype(str))
            axis.set_xlabel('Máximo de bloques por autor')
            axis.grid(alpha=0.2)
        fig.suptitle('RoBERTa congelado: curva de presupuesto de texto', fontsize=13)
        paths = {}
        for suffix in ('png', 'svg', 'pdf'):
            path = output_dir / f'curva_roberta_bloques.{suffix}'
            fig.savefig(path, dpi=250, bbox_inches='tight', metadata={'Creator': 'TECLIN - BIG FIVE (P5)'})
            paths[suffix] = path
        plt.close(fig)
    return paths


def run_curve(root=ROOT, budgets=BUDGETS):
    root = Path(root)
    budgets = tuple(sorted(budgets))
    if budgets != BUDGETS:
        raise ValueError('This prespecified experiment uses exactly 8, 16, 32 and 64 blocks')
    datos = load_experiment_data(root)
    source = root / 'data/features_v2/roberta_frozen_blocks'
    features_dir = root / 'data/features_v2/roberta_block_budgets'
    results_dir = root / 'data/baselines_v2'
    output_dir = results_dir / 'roberta_blocks_curve'
    prepared = prepare_budget_features(source, features_dir, budgets)
    signature = {'budget_features': fingerprint(features_dir / 'manifest.json'),
                 'protocol': datos['protocol'], 'budgets': list(budgets),
                 'alpha_grid': ALPHAS.tolist(), 'variable_changed': 'maximum blocks per author',
                 'budget_selection': 'prespecified curve; K not selected using outer validation', 'version': 1}
    if (output_dir / 'manifest.json').exists():
        previous = json.loads((output_dir / 'manifest.json').read_text())
        if previous['signature'] != signature:
            raise ValueError('Existing curve uses different inputs or settings')
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {name: [] for name in ('resumen', 'por_rasgo', 'por_fold', 'por_cobertura')}
    points, subgroup_rows = [], []
    available = np.asarray(prepared['authors_available_blocks'])[:len(datos['train'])]
    for budget in budgets:
        directory = features_dir / f'k_{budget:02d}'
        encoder = load_roberta(datos, directory)
        model_name = 'roberta_ridge' if budget == 64 else f'roberta_blocks_{budget:02d}_ridge'
        result_dir = results_dir / model_name
        if budget == 64:
            reference = saved_result(result_dir, datos)
            original = Path(reference['record']['config']['representation']['source']['path'])
            assert fingerprint(original) == reference['record']['config']['representation']['source']
            for split in ('train', 'test'):
                np.testing.assert_array_equal(encoder[split], np.load(original.parent / f'E_{split}.npy'))
            result = reference
            print('64 bloques: representación idéntica; se reutiliza el notebook 08.', flush=True)
        elif (result_dir / 'metadata.json').exists():
            result = saved_result(result_dir, datos)
            if result['record']['config']['representation']['source'] != encoder['manifest_source']:
                raise ValueError('Saved point uses different embeddings')
            print(f'{budget} bloques: resultados existentes verificados.', flush=True)
        else:
            base = {'kind': 'roberta', 'encoder': encoder, 'cv_cache': features_dir / 'ridge_cv_predictions'}
            assets = {'encoder_manifest': encoder['manifest'], 'view_order': ['roberta'],
                      'view_weights': {'roberta': 1.0}, 'max_blocks': budget}
            print(f'\nEvaluando hasta {budget} bloques por autor...', flush=True)
            result = run_single(model_name, datos, base, sparse.csr_matrix(encoder['train']),
                                sparse.csr_matrix(encoder['test']), assets)
            result['config'].update(max_blocks=budget, budget_features=fingerprint(directory / 'manifest.json'))
            save_results(result_dir, model_name, datos, result['pred_oof'], result['pred_test'], result['tables'],
                         result['config'], result['model'], result['extra_tables'])
        for name in tables:
            frame = result['tables'][name].copy()
            frame.insert(0, 'max_blocks', budget)
            if 'modelo' not in frame:
                frame.insert(1, 'modelo', model_name)
            tables[name].append(frame)
        for group, mask in (('todos', np.ones(len(available), dtype=bool)),
                             ('con_64_bloques_disponibles', available >= 64),
                             ('con_menos_de_64_bloques', available < 64)):
            scores = rmse_by_trait(datos['y_train'][mask], result['pred_oof'][mask])
            subgroup_rows.append({'max_blocks': budget, 'grupo': group, 'n_autores': int(mask.sum()),
                                  **dict(zip(RASGOS, scores)), 'RMSE_medio': float(scores.mean())})
        points.append({'max_blocks': budget, 'modelo': model_name,
                       'result_metadata': fingerprint(result_dir / 'metadata.json'),
                       'reference_reused': budget == 64})
    combined = {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()}
    baseline = combined['resumen'].set_index('max_blocks').loc[64, 'RMSE_OOF_medio']
    combined['resumen']['delta_RMSE_vs_64'] = combined['resumen']['RMSE_OOF_medio'] - baseline
    trait_baseline = combined['por_rasgo'].query('max_blocks == 64').set_index('rasgo')['RMSE_OOF']
    combined['por_rasgo']['delta_RMSE_vs_64'] = combined['por_rasgo']['RMSE_OOF'] - combined['por_rasgo']['rasgo'].map(trait_baseline)
    for name, frame in combined.items():
        frame.to_csv(output_dir / f'curva_{name}.csv', index=False)
    coverage = pd.DataFrame(prepared['coverage'])
    coverage.to_csv(output_dir / 'cobertura_presupuestos.csv', index=False)
    subgroups = pd.DataFrame(subgroup_rows)
    subgroups.to_csv(output_dir / 'por_disponibilidad_bloques.csv', index=False)
    lexical_record = json.loads((results_dir / 'tfidf_words_chars_ridge/metadata.json').read_text())
    assert lexical_record['protocol'] == datos['protocol']
    paths = plot_curve(combined['resumen'], combined['por_rasgo'], output_dir,
                       lexical_record['summary']['RMSE_OOF_medio'])
    atomic_manifest = {'signature': signature, 'points': points, 'encoder_inference_performed': False,
                       'reference_64_verified_bit_for_bit': True,
                       'lexical_reference': fingerprint(results_dir / 'tfidf_words_chars_ridge/metadata.json')}
    (output_dir / 'manifest.json').write_text(json.dumps(atomic_manifest, ensure_ascii=False, indent=2) + '\n')
    with ZipFile(output_dir / 'curva_roberta_bloques.zip', 'w', compression=ZIP_DEFLATED) as z:
        for path in sorted(output_dir.iterdir()):
            if path.suffix in ('.csv', '.json', '.png', '.svg', '.pdf'):
                z.write(path, path.name)
        for point in points:
            for path in sorted((results_dir / point['modelo']).iterdir()):
                if path.suffix in ('.csv', '.json') and not path.name.startswith('pred_'):
                    z.write(path, f"k_{point['max_blocks']:02d}/{path.name}")
        z.write(features_dir / 'block_selection.csv', 'selection/block_selection.csv')
        z.write(features_dir / 'manifest.json', 'selection/budget_features_manifest.json')
    print(combined['resumen'].to_string(index=False), flush=True)
    return {'tables': combined, 'coverage': coverage, 'subgroups': subgroups, 'plots': paths,
            'manifest': atomic_manifest, 'output_dir': output_dir}
