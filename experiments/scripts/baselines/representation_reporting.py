"""Consolidate information-budget and representation ablations without retraining."""

import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from baselines.common import RASGOS
from baselines.representation_diagnostics import export_diagnostics
from features.tfidf import fingerprint


def export_representation_report(root):
    root = Path(root)
    result_dir = root / 'data/baselines_v2'
    output = result_dir / 'representation_diagnostics'
    diagnostics = export_diagnostics(root)
    names = ['media', 'tfidf_words_chars_ridge', 'tfidf_words_chars_matched_ridge',
             'roberta_ridge', 'roberta_matched_ridge', 'late_fusion_tfidf_roberta', 'late_fusion_matched',
             'roberta_mean_std_ridge', 'roberta_individual_posts_ridge', 'roberta_packed_posts_ridge',
             'roberta_packed_blocks_ridge', 'roberta_blocks_08_ridge', 'roberta_blocks_16_ridge', 'roberta_blocks_32_ridge']
    summary = pd.concat([pd.read_csv(result_dir / name / 'resumen.csv') for name in names], ignore_index=True)
    reference = summary.set_index('modelo')['RMSE_OOF_medio']
    pairs = [
        ('presupuesto_tfidf', 'tfidf_words_chars_ridge', 'tfidf_words_chars_matched_ridge', 'mismo método, cambia el texto disponible'),
        ('late_fusion_completo', 'tfidf_words_chars_ridge', 'late_fusion_tfidf_roberta', 'añadir predicciones RoBERTa con pesos internos por rasgo'),
        ('late_fusion_compartido', 'tfidf_words_chars_matched_ridge', 'late_fusion_matched', 'fusión con ambas vistas sobre los mismos bloques'),
        ('media_desviacion', 'roberta_ridge', 'roberta_mean_std_ridge', 'mismos bloques, añadir dispersión poblacional'),
        ('contexto_mismos_posts', 'roberta_individual_posts_ridge', 'roberta_packed_posts_ridge', 'mismos tokens y pesos por post; cambia solo el contexto'),
        ('agregacion_mismo_contexto', 'roberta_packed_posts_ridge', 'roberta_packed_blocks_ridge', 'misma inferencia empaquetada; cambia solo ponderación de instancias')]
    comparisons = pd.DataFrame([{'variable': variable, 'referencia': a, 'experimento': b,
                                 'RMSE_referencia': reference[a], 'RMSE_experimento': reference[b],
                                 'delta_experimento_menos_referencia': reference[b]-reference[a],
                                 'interpretacion_control': text} for variable, a, b, text in pairs])
    summary.to_csv(output / 'resumen_experimentos.csv', index=False)
    comparisons.to_csv(output / 'comparacion_variables.csv', index=False)
    os.environ.setdefault('MPLCONFIGDIR', str(root / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), layout='constrained')
        panels = [(axes[0, 0], ['roberta_ridge', 'roberta_mean_std_ridge'], ['Media', 'Media + desv. típica'],
                   'Mismos 64 bloques: información de dispersión'),
                  (axes[0, 1], ['roberta_individual_posts_ridge', 'roberta_packed_posts_ridge', 'roberta_packed_blocks_ridge'],
                   ['Separados\nmedia por post', 'Empaquetados\nmedia por post', 'Empaquetados\nmedia por bloque'],
                   'Mismos posts completos: contexto y agregación')]
        for axis, keys, labels, title in panels:
            values = [reference[key] for key in keys]
            axis.plot(labels, values, 'o', color='#2166ac', markersize=6)
            for label, value in zip(labels, values):
                axis.annotate(f'{value:.3f}', (label, value), xytext=(0, 8), textcoords='offset points', ha='center')
            axis.margins(x=0.2, y=0.4); axis.set_title(title); axis.set_ylabel('RMSE OOF medio ↓')
        corr = diagnostics['correlations'].query("grupo == 'todos'")
        rows = ['tfidf_historial_completo', 'mismos_bloques']
        values = np.asarray([corr[corr['comparacion'] == label].set_index('rasgo').loc[RASGOS, 'pearson_residuos'] for label in rows])
        im = axes[1, 0].imshow(values, vmin=0, vmax=1, cmap='Blues', aspect='auto')
        axes[1, 0].set_yticks([0, 1], labels=['TF-IDF completo', 'Texto compartido'])
        axes[1, 0].set_xticks(range(5), labels=['A', 'O', 'C', 'E', 'N'])
        for i in range(2):
            for j in range(5):
                axes[1, 0].text(j, i, f'{values[i, j]:.3f}', ha='center', va='center', color='white')
        axes[1, 0].set_title('Pearson de residuos OOF: y − predicción')
        fig.colorbar(im, ax=axes[1, 0], shrink=0.75)
        curve = pd.read_csv(result_dir / 'roberta_blocks_curve/curva_resumen.csv')
        axis = axes[1, 1]
        axis.plot(curve['max_blocks'], curve['RMSE_OOF_medio'], 'o-', color='#2166ac')
        axis.set_xscale('log', base=2); axis.set_xticks(curve['max_blocks'], labels=curve['max_blocks'].astype(str))
        for row in curve.itertuples():
            axis.annotate(f'{row.RMSE_OOF_medio:.3f}', (row.max_blocks, row.RMSE_OOF_medio),
                          xytext=(0, 8), textcoords='offset points', ha='center')
        axis.margins(y=0.3); axis.set_xlabel('Máximo de bloques por autor'); axis.set_ylabel('RMSE OOF medio ↓')
        axis.set_title('Curva existente: misma población y pooling')
        for axis in (axes[0, 0], axes[0, 1], axes[1, 1]):
            axis.grid(alpha=0.2)
        fig.suptitle('Diagnóstico de información y representación: RoBERTa congelado', fontsize=13)
        for suffix in ('png', 'svg', 'pdf'):
            fig.savefig(output / f'diagnostico_representaciones.{suffix}', dpi=240, bbox_inches='tight',
                         metadata={'Creator': 'TECLIN - BIG FIVE (P5)'})
        plt.close(fig)
    post_root = root / 'data/features_v2/post_context_control'
    contextual = {mode: json.loads((post_root / f'{mode}_units/manifest.json').read_text()) for mode in ('independent', 'packed')}
    assert contextual['independent']['content_identity_sha256'] == contextual['packed']['content_identity_sha256']
    selection = json.loads((post_root / 'selection/manifest.json').read_text())
    manifest = json.loads((output / 'manifest.json').read_text())
    manifest['post_control'] = {'selection': fingerprint(post_root / 'selection/manifest.json'),
                                'posts': selection['selected_posts'], 'content_tokens': selection['content_tokens'],
                                'independent_units': contextual['independent']['units'], 'packed_units': contextual['packed']['units'],
                                'identical_content_tokens_verified': True,
                                'budget_differs_from_original_64_blocks': True}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    with ZipFile(output / 'diagnostico_representaciones.zip', 'w', compression=ZIP_DEFLATED) as z:
        for path in sorted(output.iterdir()):
            if path.suffix in ('.csv', '.json', '.png', '.svg', '.pdf'):
                z.write(path, path.name)
        for name in names:
            for path in sorted((result_dir / name).glob('*.csv')):
                if not path.name.startswith('pred_'):
                    z.write(path, f'{name}/{path.name}')
            z.write(result_dir / name / 'metadata.json', f'{name}/metadata.json')
        for path in (post_root / 'selection/manifest.json', post_root / 'independent_units/manifest.json',
                     post_root / 'packed_units/manifest.json'):
            z.write(path, f'context_control/{path.parent.name}_manifest.json')
    return {'output_dir': output, 'summary': summary, 'comparisons': comparisons,
            'plot': output / 'diagnostico_representaciones.png'}
