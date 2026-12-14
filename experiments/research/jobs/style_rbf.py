"""Run the already preregistered P04 style-RBF contrast independently on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.jobs.retrieval import seed_primitive_cache
from experiments.research.jobs.verify_fusion import NoNewFits, verify_fixed_fusions
from experiments.research.methods import tabular
from experiments.research.native import OriginalEnsemble
from experiments.research.pipeline import Study, report_experiment
from experiments.research.protocol import ROOT, ProtocolViolation, file_hash
from experiments.research.tabular import Candidate, nested_outer
from experiments.research.verify import remaining, validate_dataset, verify_predictions


def components(study, private, raw, budget):
    grid = study.spec['grids']
    choices = [Candidate('style-rbf-' + str(alpha) + '-' + str(gamma), ('style',),
                        algorithm='kernel', alpha=alpha, style_rbf_gamma=gamma)
               for alpha in grid['ridge_alphas'] for gamma in grid['kernel_rbf_gamma']]
    if len(choices) != 14:
        raise ProtocolViolation('Original seven-alpha/two-gamma style grid changed')
    procedure = tabular({'style': raw['style']}, choices, private / 'component',
                        raw['post_counts'] == 0, budget)
    procedure.numeric_cache = private / 'kernels'
    return {'style-rbf': procedure}


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text())); remaining(output.parent)
    atomic(output / 'usage_before_style.json', json.loads((output.parent / 'usage.json').read_text()))
    study = Study(output); study.current = 'P04'; private = study.study / 'numerical_style_rbf_v6'
    source = study.cache / 'historical_base'; target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    seed_primitive_cache(study.study / 'kernel_cache_v4', private / 'kernels')
    raw = study.corpus_blocks('C0'); extra = components(study, private, raw, study.budget)
    base = OriginalEnsemble(target, study.budget); suite = {'base': base, **extra}
    for name, component in extra.items():
        for mode in ('global', 'trait'):
            suite['base+' + name + '-' + mode] = FixedFusion(base, component, private / 'fusions' / name, mode)
    proof = {'complete': False, 'scope': 'original_P04_style_RBF_independent_not_full_P04',
        'outer_folds': 5, 'inner_folds': 3, 'configurations': 14,
        'used_features': ['original_C0_style'], 'MBTI_or_LLM_features_used': False,
        'test_labels_used': False, 'external_scores_used_for_selection': False,
        'individual_and_complementarity_complete': False, 'negative_results_retained': True,
        'style_manifest_sha256': file_hash(ROOT / 'data/features_v3/estilo/manifest.json'),
        'source_sha256': file_hash(__file__), 'experiments': {}}
    for name, procedure in suite.items():
        directory = output / 'experiments' / name
        if not (directory / 'fit_receipts.json').exists():
            nested_outer(procedure, study.data['y'], study.data['folds'], directory)
        report = report_experiment(study, 'independent-style-rbf', name, directory)
        proof['experiments'][name] = {'directory': str(directory.relative_to(output)),
            'metrics': report['metrics'], 'predictions_sha256': report['predictions_sha256'],
            'fit_receipts_sha256': report['fit_receipts_sha256']}
        atomic(output / 'partial.json', proof)
    proof.update(complete=True, individual_and_complementarity_complete=True)
    atomic(output / 'style_rbf.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'style_rbf.json').read_text()); data = validate_dataset()
    if proof['source_sha256'] != file_hash(__file__) or proof['style_manifest_sha256'] != file_hash(ROOT / 'data/features_v3/estilo/manifest.json'):
        raise ProtocolViolation('Original style experiment source changed')
    expected = {'base', 'style-rbf', 'base+style-rbf-global', 'base+style-rbf-trait'}
    if (not proof['complete'] or set(proof['experiments']) != expected
            or proof['external_scores_used_for_selection'] or proof['MBTI_or_LLM_features_used']):
        raise ProtocolViolation('Original style-RBF contrasts missing or externally selected')
    for record in proof['experiments'].values():
        path = output / record['directory']
        if file_hash(path / 'sealed_predictions.npy') != record['predictions_sha256'] or file_hash(path / 'fit_receipts.json') != record['fit_receipts_sha256']:
            raise ProtocolViolation('Style-RBF prediction or fitting provenance changed')
        verify_predictions(np.load(path / 'sealed_predictions.npy'),
                           json.loads((path / 'fit_receipts.json').read_text()), data['y'], data['folds'])
    study = Study(output); study.current = 'P04'; private = study.study / 'numerical_style_rbf_v6'
    extra = components(study, private, study.corpus_blocks('C0'), NoNewFits())
    base = OriginalEnsemble(private / 'historical_base', NoNewFits())
    with study.budget.measured('cpu'):
        proof['actual_fusion_verification'] = verify_fixed_fusions(study, base, extra, private, output, proof['experiments'])
    before = json.loads((output / 'usage_before_style.json').read_text())
    after = json.loads((output.parent / 'usage.json').read_text())
    if before['created'] != after['created'] or before['limits'] != after['limits']:
        raise ProtocolViolation('Original cumulative ledger reset or allocation changed')
    atomic(output / 'usage_after_style.json', after)
    proof['actual_resource_ledger'] = {'before_sha256': file_hash(output / 'usage_before_style.json'),
        'after_sha256': file_hash(output / 'usage_after_style.json'),
        'actual_shared_global_spending': after['spent'], 'actual_P04_spending': after['phase_spent']['P04'],
        'shared_with_concurrent_jobs_not_isolated_cost': True,
        'zero_new_fits_applies_only_to_verifier': True}
    if torch.cuda.is_initialized():
        raise ProtocolViolation('CPU-only style experiment initialized CUDA')
    proof['actual_verification_summary'] = {'actual_procedures_verified': 4,
        'actual_complete_original_outer_folds_verified': 20, 'inner_folds': 3,
        'actual_observed_targets': int(np.isfinite(data['y']).sum()),
        'all_prediction_target_mask_and_receipt_hashes_match': True,
        'actual_outer_fusions_verified': proof['actual_fusion_verification']['actual_outer_fusions_verified'],
        'actual_complete_branch_crossfits_verified': proof['actual_fusion_verification']['actual_complete_branch_crossfits_verified'],
        'no_new_regressor_fits_during_verifier': True, 'actual_device': 'cpu',
        'cuda_initialized': False, 'negative_and_complementarity_results_retained': True}
    remaining(output.parent); atomic(output / 'style_rbf.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.output.resolve()) if args.action == 'run' else verify(args.output.resolve())
    print(json.dumps({'complete': result['complete'], 'procedures': len(result['experiments'])}))
