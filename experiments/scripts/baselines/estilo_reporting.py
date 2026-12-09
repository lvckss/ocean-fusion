"""Group contribution, OOF correlations, internal scales and fusion weights."""

import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from baselines.common import RASGOS
from baselines.estilo_experiment import ALL_MODELS, FAMILIES, FUSION, SELECTION
from baselines.experiment_inputs import load_experiment_data
from baselines.representation_diagnostics import residual_table
from features.tfidf import fingerprint

MARKER_CONTROL = 'estilo_all85_markers_control_ridge'
MODELS = ALL_MODELS + [MARKER_CONTROL]
REFERENCE = 'tfidf_words_chars_ridge'


def export(root):
    root = Path(root); data = load_experiment_data(root)
    results = root / 'data/baselines_v2'; output = results / 'estilo_ablation'
    output.mkdir(exist_ok=True)
    from features.estilo_leak_audit import audit as audit_direct_results
    leakage_path = output / 'leakage_review.json'
    if not leakage_path.exists():
        audit_direct_results(root)
    leakage = json.loads(leakage_path.read_text())
    assert leakage['source'] == fingerprint(data['posts_path'])
    y = data['y_train']; reference = np.load(results / REFERENCE / 'pred_oof.npy')
    summaries, traits, correlations, source = [], [], [], {}
    for name in [REFERENCE] + MODELS:
        directory = results / name
        record = json.loads((directory / 'metadata.json').read_text())
        assert record['protocol'] == data['protocol']
        summaries.append(pd.read_csv(directory / 'resumen.csv'))
        frame = pd.read_csv(directory / 'por_rasgo.csv'); frame.insert(0, 'modelo', name); traits.append(frame)
        predictions = np.load(directory / 'pred_oof.npy')
        for label, rows in [('todos', np.ones(len(y), bool)), ('con_texto', data['posts_train'] > 0)]:
            frame = residual_table(y, predictions, reference, rows).rename(columns={
                'RMSE_roberta': 'RMSE_modelo', 'R2_roberta': 'R2_modelo', 'sesgo_roberta': 'sesgo_modelo'})
            frame.insert(0, 'grupo', label); frame.insert(0, 'modelo', name); correlations.append(frame)
        source[name] = {'metadata': fingerprint(directory / 'metadata.json'),
                        'pred_oof': fingerprint(directory / 'pred_oof.npy')}
    summary = pd.concat(summaries, ignore_index=True)
    summary['delta_RMSE_medio_vs_tfidf'] = summary.RMSE_OOF_medio - float(summary.loc[summary.modelo == REFERENCE, 'RMSE_OOF_medio'].iloc[0])
    summary.to_csv(output / 'resumen.csv', index=False)
    trait_frame = pd.concat(traits, ignore_index=True)
    trait_frame.to_csv(output / 'por_rasgo.csv', index=False)
    pd.concat(correlations, ignore_index=True).to_csv(output / 'correlaciones_oof.csv', index=False)
    paired = [
        ('lexico_adicional_a_estilo', 'estilo_writing19_ridge', 'estilo_all85_ridge'),
        ('estilo_adicional_a_lexico', 'estilo_lexical66_ridge', 'estilo_all85_ridge'),
        ('catboost_vs_ridge_85', 'estilo_all85_ridge', 'estilo_all85_catboost'),
        ('svr_vs_ridge_85', 'estilo_all85_ridge', 'estilo_all85_svr_rbf'),
        ('estilo_condicional_tfidf', REFERENCE, 'tfidf_estilo_writing19_ridge'),
        ('lexico_condicional_tfidf', REFERENCE, 'tfidf_estilo_lexical66_ridge'),
        ('completo_condicional_tfidf', REFERENCE, 'tfidf_estilo_all85_ridge'),
        ('volumen_dentro_de_19', 'estilo_writing17_ridge', 'estilo_writing19_ridge'),
        ('mbti_dentro_de_66', 'estilo_lexical57_no_mbti_ridge', 'estilo_lexical66_ridge'),
        ('compatibilidad_preprocesado', 'estilo_all85_ridge', MARKER_CONTROL),
        ('fusion_tardia', REFERENCE, FUSION)]
    scores = trait_frame.pivot(index='modelo', columns='rasgo', values='RMSE_OOF')
    changes = []
    for variable, a, b in paired:
        for trait in RASGOS + ['MEDIA']:
            changes.append({'contraste': variable, 'referencia': a, 'experimento': b, 'rasgo': trait,
                            'RMSE_referencia': scores.loc[a, trait], 'RMSE_experimento': scores.loc[b, trait],
                            'delta_experimento_menos_referencia': scores.loc[b, trait]-scores.loc[a, trait]})
    pd.DataFrame(changes).to_csv(output / 'aportacion_por_grupo.csv', index=False)
    scales = []
    for name in ('tfidf_estilo_writing19_ridge', 'tfidf_estilo_lexical66_ridge', 'tfidf_estilo_all85_ridge'):
        for suffix, fold in [('seleccion_por_fold', None), ('seleccion_final', 'final')]:
            frame = pd.read_csv(results / name / f'{suffix}.csv')
            frame.insert(0, 'modelo', name)
            if fold is not None:
                frame.insert(1, 'fold', fold)
            scales.append(frame)
    pd.concat(scales, ignore_index=True).to_csv(output / 'escalas_y_alphas.csv', index=False)
    for name in ('pesos_por_fold', 'pesos_finales', 'seleccion_familia_por_fold', 'seleccion_familia_final'):
        directory = results / (FUSION if name.startswith('pesos') else SELECTION)
        pd.read_csv(directory / f'{name}.csv').to_csv(output / f'{name}.csv', index=False)
    original = root / 'data/features_v2/estilo_original'
    audit = json.loads((original / 'audit.json').read_text())
    (output / 'auditoria_extractor.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False)+'\n')
    pd.read_csv(original / 'feature_profile.csv').to_csv(output / 'perfil_caracteristicas.csv', index=False)
    # Descriptive redundancy: use train inputs only, without selecting columns.
    columns = json.loads((original / 'columns.json').read_text())['columns']
    X = pd.DataFrame(np.load(original / 'X_train.npy'), columns=columns)
    correlation = X.corr()
    redundant = []
    for i, a in enumerate(columns):
        for j in range(i):
            b = columns[j]; value = correlation.loc[a, b]
            if np.isfinite(value) and abs(value) >= .95:
                redundant.append({'feature_a': a, 'feature_b': b, 'pearson_train': value})
    pd.DataFrame(redundant, columns=['feature_a', 'feature_b', 'pearson_train']).to_csv(output / 'redundancia_descriptiva.csv', index=False)
    os.environ.setdefault('MPLCONFIGDIR', str(root / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [REFERENCE, *FAMILIES, 'tfidf_estilo_writing19_ridge', 'tfidf_estilo_lexical66_ridge', 'tfidf_estilo_all85_ridge', FUSION]
    labels = ['TF-IDF', '19 escritura + Ridge', '66 léxicas + Ridge', '85 + Ridge', '85 + CatBoost', '85 + SVR-RBF',
              'TF-IDF + 19', 'TF-IDF + 66', 'TF-IDF + 85', 'Late fusion anidada']
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), layout='constrained')
        values = summary.set_index('modelo').loc[names, 'RMSE_OOF_medio'].to_numpy()
        axes[0].plot(values, np.arange(len(names)), 'o', color='#2166ac')
        axes[0].set_yticks(range(len(names)), labels=labels); axes[0].invert_yaxis()
        axes[0].axvline(values[0], color='#666666', linestyle='--', linewidth=1)
        for i, value in enumerate(values):
            axes[0].annotate(f'{value:.3f}', (value, i), xytext=(5, 0), textcoords='offset points', va='center')
        axes[0].set_xlabel('RMSE OOF medio ↓'); axes[0].margins(x=.18); axes[0].grid(axis='x', alpha=.2)
        delta = scores.loc[names, RASGOS].to_numpy() - scores.loc[REFERENCE, RASGOS].to_numpy()
        limit = max(abs(delta).max(), .01)
        image = axes[1].imshow(delta, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
        axes[1].set_yticks(range(len(names)), labels=labels); axes[1].set_xticks(range(5), labels=['A', 'O', 'C', 'E', 'N'])
        for i in range(len(names)):
            for j in range(5):
                axes[1].text(j, i, f'{delta[i,j]:+.2f}', ha='center', va='center', color='white' if abs(delta[i,j]) > .6*limit else 'black', fontsize=8)
        axes[1].set_title('Δ RMSE frente a TF-IDF; negativo mejora')
        fig.colorbar(image, ax=axes[1], shrink=.7)
        fig.suptitle('Ablación del extractor original: grupos, concatenación y fusión', fontsize=13)
        for suffix in ('png', 'svg', 'pdf'):
            fig.savefig(output / f'ablacion_estilo.{suffix}', dpi=220, bbox_inches='tight', metadata={'Creator': 'TECLIN - BIG FIVE (P5)'})
        plt.close(fig)
    manifest = {'sources': source, 'protocol': data['protocol'], 'reference': REFERENCE,
                'direct_result_audit': fingerprint(leakage_path),
                'leakage_status': 'v2 contains direct questionnaire-result candidates; gains are not certified leakage-robust',
                'original_extractor': fingerprint(root / 'features/estilo.py'),
                'audit': fingerprint(original / 'audit.json'),
                'selected_model_for_fusion': 'family selected inside each outer and meta training; not the external ranking',
                'correlations': 'Pearson and Spearman of signed external residuals; Pearson of predictions; observed labels only',
                'interpretation': [
                    '66 lexical columns describe overlapping hand-written themes and psychological self-report, not isolated pure writing style.',
                    '19 writing columns include two text-volume features; the 17/2 controls separate their contribution.',
                    '57 lexical control removes the nine explicit MBTI columns; MBTI references can still influence other columns.',
                    'Marker control changes only URL, caps and allcaps outside the original module.',
                    'OOF differences and fold diagnostics are descriptive; no significance claim or post-hoc retuning.',
                    'Residual correlations can be high because both predictors leave much target variation unexplained.',
                    'Risk detectors cannot certify absence of all questionnaire disclosures; candidates are not confirmed leaks.']}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    with ZipFile(output / 'ablacion_estilo.zip', 'w', ZIP_DEFLATED) as z:
        for path in output.iterdir():
            if path.suffix in ('.csv', '.json', '.png', '.svg', '.pdf'):
                z.write(path, path.name)
        for name in MODELS:
            for path in (results / name).iterdir():
                if path.suffix in ('.csv', '.json') and not path.name.startswith('pred_'):
                    z.write(path, f'{name}/{path.name}')
        for filename in ('manifest.json', 'columns.json'):
            z.write(original / filename, f'features/{filename}')
        z.write(root / 'features/estilo.py', 'features/estilo_original.py')
    return {'output_dir': output, 'summary': summary, 'traits': trait_frame,
            'correlations': pd.concat(correlations, ignore_index=True),
            'contributions': pd.DataFrame(changes), 'plot': output / 'ablacion_estilo.png'}


if __name__ == '__main__':
    export(Path(__file__).resolve().parents[1])
