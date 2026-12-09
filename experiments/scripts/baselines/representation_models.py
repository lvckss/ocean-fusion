"""Frozen representation ablations with the unchanged nested Ridge protocol."""

import json
from pathlib import Path

from scipy import sparse

from baselines.common import save_results
from baselines.late_fusion import run_single
from baselines.neural import load_roberta
from features.representation_stats import prepare_mean_std


REPRESENTATION_MODELS = {
    'roberta_mean_std_ridge': 'roberta_mean_std',
    'roberta_individual_posts_ridge': 'post_context_control/individual_posts',
    'roberta_packed_posts_ridge': 'post_context_control/packed_posts',
    'roberta_packed_blocks_ridge': 'post_context_control/packed_blocks',
}


def run_representation(root, datos, model_name):
    root = Path(root)
    feature_dir = root / 'data/features_v2' / REPRESENTATION_MODELS[model_name]
    if model_name == 'roberta_mean_std_ridge':
        prepare_mean_std(root / 'data/features_v2/roberta_frozen_blocks', feature_dir)
    encoder = load_roberta(datos, feature_dir)
    output = root / 'data/baselines_v2' / model_name
    if (output / 'metadata.json').exists():
        from baselines.block_curve import saved_result
        result = saved_result(output, datos)
        if result['record']['config']['representation']['source'] != encoder['manifest_source']:
            raise ValueError('Existing representation model uses different features')
        return result
    base = {'kind': 'roberta', 'encoder': encoder,
            'cv_cache': root / 'data/features_v2/representation_ridge_cv'}
    assets = {'encoder_manifest': encoder['manifest'], 'view_order': ['roberta'], 'view_weights': {'roberta': 1.0}}
    result = run_single(model_name, datos, base, sparse.csr_matrix(encoder['train']),
                        sparse.csr_matrix(encoder['test']), assets)
    result['config']['representation_ablation'] = model_name
    save_results(output, model_name, datos, result['pred_oof'], result['pred_test'], result['tables'],
                 result['config'], result['model'], result['extra_tables'])
    return result
