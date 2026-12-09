#!/usr/bin/env python3
"""Validate and export model metrics, optionally including follow-ups and a prior run."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from baselines.common import RASGOS, load_dataset, result_tables


ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    'media', 'tfidf_words_ridge', 'tfidf_chars_ridge', 'tfidf_words_chars_ridge',
    'roberta_words_ridge', 'roberta_chars_ridge', 'roberta_words_chars_ridge',
]
FOLLOWUP_MODELS = ['roberta_ridge', 'late_fusion_tfidf_roberta',
                   'tfidf_words_chars_matched_ridge', 'roberta_matched_ridge', 'late_fusion_matched']
CURVE_MODELS = ['roberta_blocks_08_ridge', 'roberta_blocks_16_ridge', 'roberta_blocks_32_ridge']
MIL_MODELS = ['mil_mean_linear', 'mil_trait_attention_linear']
REPRESENTATION_MODELS = ['roberta_mean_std_ridge', 'roberta_individual_posts_ridge',
                          'roberta_packed_posts_ridge', 'roberta_packed_blocks_ridge']
ESTILO_MODELS = ['estilo_writing19_ridge', 'estilo_lexical66_ridge', 'estilo_all85_ridge',
                 'estilo_all85_catboost', 'estilo_all85_svr_rbf', 'tfidf_estilo_writing19_ridge',
                 'tfidf_estilo_lexical66_ridge', 'tfidf_estilo_all85_ridge', 'estilo_volume2_ridge',
                 'estilo_writing17_ridge', 'estilo_lexical57_no_mbti_ridge', 'estilo_selected_nested',
                 'late_fusion_tfidf_estilo', 'estilo_all85_markers_control_ridge']


def export_metrics(results_dir, datos, previous_dir=None, models=None):
    results_dir = Path(results_dir)
    models = list(MODELS if models is None else models)
    if not models or len(set(models)) != len(models):
        raise ValueError('Choose distinct model names')
    tables = {name: [] for name in ('resumen', 'por_rasgo', 'por_fold', 'por_cobertura')}
    metadata, changes, trait_changes = {}, [], []
    for model in models:
        directory = results_dir / model
        record = json.loads((directory / 'metadata.json').read_text())
        if record['modelo'] != model or record['protocol'] != datos['protocol']:
            raise ValueError(f'Protocol mismatch: {model}')
        metadata[model] = record
        oof, test = [np.load(directory / f'pred_{split}.npy') for split in ('oof', 'test')]
        assert test.shape == (len(datos['test']), len(RASGOS))
        assert np.isfinite(test).all() and ((0 <= test) & (test <= 100)).all()
        for split, expected, authors in (('oof', oof, datos['train']), ('test', test, datos['test'])):
            frame = pd.read_csv(directory / f'pred_{split}.csv')
            assert frame['username'].tolist() == [a['username'] for a in authors]
            np.testing.assert_allclose(frame[RASGOS], expected, atol=1e-9, rtol=0)
            if split == 'oof':
                np.testing.assert_array_equal(frame['fold'], datos['folds_train'])
        fresh = result_tables(model, datos, oof, record['summary']['tiempo_s'])
        for name in tables:
            saved = pd.read_csv(directory / f'{name}.csv')
            expected = fresh[name]
            if name == 'por_rasgo':
                # CSV represents the empty MEDIA count as NaN rather than
                # pandas' nullable integer NA. Compare the same representation.
                expected = expected.astype({'n_observados': 'float64'})
            pd.testing.assert_frame_equal(saved, expected, check_dtype=False, atol=1e-10, rtol=1e-12)
            if name != 'resumen':
                saved.insert(0, 'modelo', model)
            tables[name].append(saved)
        if previous_dir is not None and (Path(previous_dir) / model / 'metadata.json').exists():
            previous = Path(previous_dir) / model
            old_record = json.loads((previous / 'metadata.json').read_text())
            old_protocol, new_protocol = old_record['protocol'], record['protocol']
            # Only corpus statistics may differ; labels, author order, folds,
            # missing-value handling and metric definition must match.
            assert {k: v for k, v in old_protocol.items() if k != 'sources'} == {
                k: v for k, v in new_protocol.items() if k != 'sources'}
            assert old_protocol['sources'][:2] == new_protocol['sources'][:2]
            old_summary = pd.read_csv(previous / 'resumen.csv').iloc[0]
            new_summary = fresh['resumen'].iloc[0]
            changes.append({
                'modelo': model,
                'RMSE_medio_v1': old_summary['RMSE_OOF_medio'],
                'RMSE_medio_v2': new_summary['RMSE_OOF_medio'],
                'delta_RMSE_medio_v2_menos_v1': new_summary['RMSE_OOF_medio'] - old_summary['RMSE_OOF_medio'],
                'RMSE_global_v1': old_summary['RMSE_OOF_global'],
                'RMSE_global_v2': new_summary['RMSE_OOF_global'],
                'delta_RMSE_global_v2_menos_v1': new_summary['RMSE_OOF_global'] - old_summary['RMSE_OOF_global'],
            })
            old_traits = pd.read_csv(previous / 'por_rasgo.csv').set_index('rasgo')
            for row in fresh['por_rasgo'].to_dict('records'):
                old_score = float(old_traits.loc[row['rasgo'], 'RMSE_OOF'])
                trait_changes.append({'modelo': model, 'rasgo': row['rasgo'],
                                      'RMSE_v1': old_score, 'RMSE_v2': row['RMSE_OOF'],
                                      'delta_v2_menos_v1': row['RMSE_OOF'] - old_score})
    outputs = []
    for name, frames in tables.items():
        path = results_dir / f'metricas_{name}_todos.csv'
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        outputs.append(path)
    wide = pd.concat(tables['resumen'], ignore_index=True)
    trait_scores = pd.concat(tables['por_rasgo'], ignore_index=True)
    trait_scores = trait_scores[trait_scores['rasgo'].isin(RASGOS)].pivot(
        index='modelo', columns='rasgo', values='RMSE_OOF')[RASGOS]
    wide = wide.merge(trait_scores, on='modelo', validate='one_to_one')
    if changes:
        wide = wide.merge(pd.DataFrame(changes)[
            ['modelo', 'RMSE_medio_v1', 'delta_RMSE_medio_v2_menos_v1']],
            on='modelo', how='left', validate='one_to_one')
        for name, records in (('comparacion_v1_v2.csv', changes),
                              ('comparacion_v1_v2_por_rasgo.csv', trait_changes)):
            path = results_dir / name
            pd.DataFrame(records).to_csv(path, index=False)
            outputs.append(path)
    wide_path = results_dir / 'metricas_tabla_completa.csv'
    wide.to_csv(wide_path, index=False)
    outputs.append(wide_path)
    metadata_path = results_dir / 'metricas_metadatos.json'
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    outputs.append(metadata_path)
    features_dir = datos['features_dir']
    stats_dir = Path(datos['protocol']['sources'][2]['path']).parent
    source_manifests = {}
    for label, path in (
            ('preprocessing', stats_dir / 'summary.json'),
            ('tfidf', features_dir / 'manifest.json'),
            ('roberta', features_dir.parent / 'roberta_frozen/manifest.json')):
        if path.exists():
            source_manifests[label] = json.loads(path.read_text())
    for label, relative in (
            ('individual_block_embeddings', 'roberta_frozen_blocks/manifest.json'),
            ('shared_blocks', 'matched_64x512/manifest.json'),
            ('matched_tfidf', 'matched_64x512/tfidf_full/manifest.json'),
            ('matched_roberta', 'matched_64x512/roberta_frozen/manifest.json'),
            ('block_budget_features', 'roberta_block_budgets/manifest.json'),
            ('mil_bag_features', 'mil_64/manifest.json'),
            ('mean_std_features', 'roberta_mean_std/manifest.json'),
            ('post_context_selection', 'post_context_control/selection/manifest.json'),
            ('individual_post_features', 'post_context_control/individual_posts/manifest.json'),
            ('packed_post_features', 'post_context_control/packed_posts/manifest.json'),
            ('packed_block_features', 'post_context_control/packed_blocks/manifest.json'),
            ('estilo_original_features', 'estilo_original/manifest.json'),
            ('estilo_marker_control', 'estilo_marker_control/manifest.json'),
            ('estilo_v3_features', 'estilo/manifest.json')):
        path = features_dir.parent / relative
        if path.exists():
            source_manifests[label] = json.loads(path.read_text())
    source_manifests['timing_scope'] = (
        'Notebook wall time depends on cache reuse. Precomputed feature extraction '
        'is recorded separately in the manifests; this is not a controlled runtime comparison.')
    sources_path = results_dir / 'metricas_fuentes.json'
    sources_path.write_text(json.dumps(source_manifests, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    outputs.append(sources_path)
    for name in ('comparacion_variables.csv', 'followup_data_verification.json',
                 'followup_model_verification.json', 'verification.json'):
        path = results_dir / name
        if path.exists():
            outputs.append(path)
    archive = results_dir / 'metricas_todos_modelos.zip'
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
        for path in outputs:
            z.write(path, path.name)
        for model in models:
            directory = results_dir / model
            for path in sorted(directory.glob('*.csv')):
                if not path.name.startswith('pred_'):
                    z.write(path, f'{model}/{path.name}')
            z.write(directory / 'metadata.json', f'{model}/metadata.json')
        if any(model in CURVE_MODELS for model in models):
            curve_dir = results_dir / 'roberta_blocks_curve'
            for path in sorted(curve_dir.iterdir()):
                if path.suffix in ('.csv', '.json', '.png', '.svg', '.pdf'):
                    z.write(path, f'roberta_blocks_curve/{path.name}')
        if any(model in MIL_MODELS for model in models):
            comparison_dir = results_dir / 'mil_comparison'
            for path in sorted(comparison_dir.iterdir()):
                if path.suffix in ('.csv', '.json', '.png', '.svg', '.pdf'):
                    z.write(path, f'mil_comparison/{path.name}')
        if any(model in REPRESENTATION_MODELS for model in models):
            diagnostic_dir = results_dir / 'representation_diagnostics'
            for path in sorted(diagnostic_dir.iterdir()):
                if path.suffix in ('.csv', '.json', '.png', '.svg', '.pdf'):
                    z.write(path, f'representation_diagnostics/{path.name}')
        if any(model in ESTILO_MODELS for model in models):
            diagnostic_dir = results_dir / 'estilo_ablation'
            for path in sorted(diagnostic_dir.rglob('*')):
                if path.is_file() and path.suffix in ('.csv', '.json', '.png', '.svg', '.pdf'):
                    z.write(path, f'estilo_ablation/{path.relative_to(diagnostic_dir)}')
    print(pd.concat(tables['resumen']).to_string(index=False), flush=True)
    if changes:
        print(pd.DataFrame(changes).to_string(index=False), flush=True)
    print(f'Métricas verificadas y exportadas: {archive}', flush=True)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'data/baselines_v2')
    parser.add_argument('--previous-dir', type=Path, default=ROOT / 'data/baselines')
    parser.add_argument('--posts', type=Path, default=ROOT / 'data/processed_v2/posts_clean.csv')
    parser.add_argument('--stats', type=Path, default=ROOT / 'data/processed_v2/authors_summary.csv')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'data/features_v2/tfidf_full')
    parser.add_argument('--include-followup', action='store_true', help='Include isolated RoBERTa, late fusion and matched-text controls')
    parser.add_argument('--include-curve', action='store_true', help='Include 8/16/32 blocks and the existing 64-block reference')
    parser.add_argument('--include-mil', action='store_true', help='Include the matched mean and linear-attention MIL experiments')
    parser.add_argument('--include-representations', action='store_true', help='Include mean/std and controlled post-context ablations')
    parser.add_argument('--include-estilo', action='store_true', help='Include original lexical/writing ablations, scale controls and nested fusion')
    args = parser.parse_args()
    data = load_dataset(ROOT, posts_path=args.posts, stats_path=args.stats, features_dir=args.features_dir)
    models = MODELS + FOLLOWUP_MODELS if args.include_followup else list(MODELS)
    if args.include_curve:
        models += CURVE_MODELS
        if 'roberta_ridge' not in models:
            models.append('roberta_ridge')
    if args.include_mil:
        models += MIL_MODELS
    if args.include_representations:
        models += REPRESENTATION_MODELS
    if args.include_estilo:
        models += ESTILO_MODELS
    export_metrics(args.results_dir, data, args.previous_dir, models)


if __name__ == '__main__':
    main()
