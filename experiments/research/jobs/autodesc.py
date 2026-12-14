"""Independent existing autodescription/style experiments, without LLM waits.

No new extractor or supervisor: use frozen C0 matrices, registered candidate
grids and the existing full-branch crossfit fusion. Later text-selection and
auxiliary MBTI comparisons remain planned separately.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.protocol import file_hash, ProtocolViolation
from experiments.research.pipeline import Study, report_experiment
from experiments.research.native import OriginalEnsemble
from experiments.research.methods import autodescription_methods, tabular
from experiments.research.tabular import Candidate, nested_outer
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.verify import remaining, validate_dataset, verify_predictions


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    remaining(output.parent)
    study = Study(output); study.current = 'P04'
    raw = study.corpus_blocks('C0')
    blocks = {name: raw[name] for name in ('autodesc_counts', 'autodesc_presence', 'autodesc_rates', 'volume', 'style')}
    empty = raw['post_counts'] == 0
    private = study.study / 'numerical_autodesc_independent_v5'
    components = autodescription_methods(blocks, private / 'components', empty, study.budget)
    choices = [Candidate('style-rbf-' + str(alpha) + '-' + str(gamma), ('style',),
        algorithm='kernel', alpha=alpha, style_rbf_gamma=gamma)
        for alpha in study.spec['grids']['ridge_alphas'] for gamma in study.spec['grids']['kernel_rbf_gamma']]
    components['style-rbf'] = tabular(blocks, choices, private / 'components/style-rbf', empty, study.budget)
    for component in components.values():
        component.numeric_cache = private / 'kernels'
    source = study.cache / 'historical_base'; target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    base = OriginalEnsemble(target, study.budget)
    suite = {'base': base, **components}
    for name, component in components.items():
        for mode in ('global', 'trait'):
            suite[f'base+{name}-{mode}'] = FixedFusion(base, component, private / 'fusions' / name, mode)
    proof = {'complete': False, 'scope': 'independent_autodescription_style_not_full_P04',
        'outer_folds': 5, 'inner_folds': 3, 'test_labels_used': False,
        'external_scores_used_for_selection': False, 'negative_results_retained': True,
        'feature_manifest_sha256': file_hash(study.study / 'features/C0/manifest.json'),
        'feature_binding_sha256': file_hash(study.study / 'features/C0/binding.json'),
        'semantic_quality_claimed': False, 'core_audits_replaced': False,
        'auxiliary_mbti_targets_used': False, 'LLM_dependency': False,
        'final_ensemble_promotion_performed': False, 'individual_and_complementarity_complete': False,
        'fusion_mode_fixed_per_experiment': True, 'fully_tuned_branches_crossfitted_for_weights': True,
        'experiments': {}}
    for name, procedure in suite.items():
        directory = output / 'experiments' / name
        if not (directory / 'fit_receipts.json').exists():
            nested_outer(procedure, study.data['y'], study.data['folds'], directory)
        report = report_experiment(study, 'independent-autodesc-style', name, directory)
        proof['experiments'][name] = {'directory': str(directory.relative_to(output)),
            'metrics': report['metrics'], 'predictions_sha256': report['predictions_sha256'],
            'fit_receipts_sha256': report['fit_receipts_sha256']}
        atomic(output / 'partial.json', proof)
    proof.update(complete=True, individual_and_complementarity_complete=True)
    atomic(output / 'autodesc.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'autodesc.json').read_text())
    names = {'autodesc_counts', 'autodesc_presence', 'autodesc_rates', 'volume', 'style_hist', 'style-rbf'}
    expected = {'base'} | names | {'base+' + n + '-' + m for n in names for m in ('global', 'trait')}
    if not proof['complete'] or set(proof['experiments']) != expected or proof['external_scores_used_for_selection']:
        raise ProtocolViolation('Autodescription/style comparison incomplete or externally selected')
    study = Study(output); study.current = 'P04'; study.corpus_blocks('C0')
    if file_hash(output.parent / 'features/C0/manifest.json') != proof['feature_manifest_sha256'] or file_hash(output.parent / 'features/C0/binding.json') != proof['feature_binding_sha256']:
        raise ProtocolViolation('Autodescription input features changed')
    data = validate_dataset()
    for rec in proof['experiments'].values():
        directory = output / rec['directory']
        if file_hash(directory / 'sealed_predictions.npy') != rec['predictions_sha256'] or file_hash(directory / 'fit_receipts.json') != rec['fit_receipts_sha256']:
            raise ProtocolViolation('Autodescription/style predictions or receipts changed')
        verify_predictions(np.load(directory / 'sealed_predictions.npy'),
            json.loads((directory / 'fit_receipts.json').read_text()), data['y'], data['folds'])
    remaining(output.parent)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    value = (run if args.action == 'run' else verify)(args.output.resolve())
    print(json.dumps({k: value[k] for k in ('complete', 'scope', 'individual_and_complementarity_complete')}))
