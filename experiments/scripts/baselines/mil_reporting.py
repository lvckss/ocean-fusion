"""Common tables and standalone comparison figure for the controlled MIL pair."""

import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from baselines.common import RASGOS, compare_models
from features.tfidf import fingerprint


def export_mil_comparison(root):
    root = Path(root)
    results = root / 'data/baselines_v2'
    output = results / 'mil_comparison'
    output.mkdir(exist_ok=True)
    names = ['tfidf_words_chars_ridge', 'roberta_ridge', 'mil_mean_linear', 'mil_trait_attention_linear']
    traits = compare_models(root, names, results_dir=results)
    traits['delta_atencion_menos_media'] = traits['mil_trait_attention_linear'] - traits['mil_mean_linear']
    summaries = pd.concat([pd.read_csv(results / name / 'resumen.csv') for name in names], ignore_index=True)
    control = float(summaries.loc[summaries['modelo'] == 'mil_mean_linear', 'RMSE_OOF_medio'].iloc[0])
    summaries['delta_RMSE_vs_media'] = summaries['RMSE_OOF_medio'] - control
    summaries.to_csv(output / 'resumen.csv', index=False)
    traits.to_csv(output / 'por_rasgo.csv', index=False)
    sources = {name: fingerprint(results / name / 'metadata.json') for name in names}
    (output / 'manifest.json').write_text(json.dumps({
        'sources': sources, 'variable_changed_in_controlled_pair': 'trainable versus fixed-zero linear queries',
        'reference_tfidf_uses_full_history': True, 'max_blocks_neural_models': 64,
        'metric': 'mean of five RMSEs on concatenated external OOF predictions'}, indent=2) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', str(root / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with plt.rc_context({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
        neural = summaries[summaries['modelo'] != 'tfidf_words_chars_ridge']
        labels = ['Ridge previo', 'Media + cabeza', 'Atención + cabeza']
        axes[0].plot(labels, neural['RMSE_OOF_medio'], 'o', color='#2166ac', markersize=7)
        for label, score in zip(labels, neural['RMSE_OOF_medio']):
            axes[0].annotate(f'{score:.3f}', (label, score), xytext=(0, 9),
                             textcoords='offset points', ha='center')
        axes[0].set_ylabel('RMSE OOF medio (menor es mejor)')
        axes[0].set_title('RoBERTa congelado: mismos 64 bloques')
        axes[0].margins(x=0.15, y=0.4)
        delta = traits.set_index('rasgo').loc[RASGOS, 'delta_atencion_menos_media']
        labels = ['Amabilidad', 'Apertura', 'Responsabilidad', 'Extraversión', 'Neuroticismo']
        axes[1].barh(labels, delta, color=['#2166ac' if value <= 0 else '#d95f02' for value in delta])
        axes[1].axvline(0, color='#666666', linewidth=1)
        axes[1].set_xlabel('Δ RMSE atención − media (negativo mejora)')
        axes[1].set_title('Efecto observado de aprender la atención')
        for axis in axes:
            axis.grid(alpha=0.2)
        for suffix in ('png', 'svg', 'pdf'):
            fig.savefig(output / f'comparacion_mil.{suffix}', dpi=250, bbox_inches='tight',
                         metadata={'Creator': 'TECLIN - BIG FIVE (P5)'})
        plt.close(fig)
    with ZipFile(output / 'comparacion_mil.zip', 'w', compression=ZIP_DEFLATED) as z:
        for path in sorted(output.iterdir()):
            if path.suffix in ('.csv', '.json', '.png', '.svg', '.pdf'):
                z.write(path, path.name)
        for name in ('mil_mean_linear', 'mil_trait_attention_linear'):
            for path in sorted((results / name).iterdir()):
                if path.suffix in ('.csv', '.json', '.npy', '.joblib'):
                    z.write(path, f'{name}/{path.name}')
        feature_dir = root / 'data/features_v2/mil_64'
        for filename in ('manifest.json', 'bag_block_indices.npy', 'mask.npy'):
            z.write(feature_dir / filename, f'block_mapping/{filename}')
    return {'summary': summaries, 'traits': traits, 'plot': output / 'comparacion_mil.png'}
