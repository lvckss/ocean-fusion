"""Independent M1-M6 predictive contrasts using existing C0 feature artifacts.

Regex-derived MBTI features are exploratory measurements. These experiments
do not certify their semantic accuracy or promote any feature into the final
ensemble. The separate planned extraction audit remains in the core run.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.protocol import ProtocolViolation, file_hash
from experiments.research.pipeline import Study, report_experiment
from experiments.research.native import OriginalEnsemble
from experiments.research.methods import mbti_methods
from experiments.research.tabular import nested_outer
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.verify import remaining, validate_dataset, verify_predictions


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    remaining(output.parent)
    study = Study(output); study.current = 'P02'
    # Reuse frozen C0 matrices; never use Alejandro's globally fitted kernels.
    blocks = study.corpus_blocks('C0')
    selected = {name: blocks[name] for name in ('M1', 'M2', 'M3', 'M4', 'M5', 'M6')}
    private = study.study / 'numerical_mbti_independent_v5'
    components = mbti_methods(selected, private / 'components', blocks['post_counts'] == 0, study.budget)
    for component in components.values():
        component.numeric_cache = private / 'kernels'
    source = study.cache / 'historical_base'
    target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    base = OriginalEnsemble(target, study.budget)
    suite = {'base': base, **components}
    for name, component in components.items():
        for mode in ('global', 'trait'):
            suite[f'base+{name}-{mode}'] = FixedFusion(base, component, private / 'fusions' / name, mode)
    proof = {'complete': False, 'scope': 'independent_C0_MBTI_nested_not_full_P02',
        'outer_folds': 5, 'inner_folds': 3, 'test_labels_used': False,
        'external_scores_used_for_selection': False, 'negative_results_retained': True,
        'semantic_quality_claimed': False, 'core_extraction_audit_replaced': False,
        'C1_used': False, 'final_ensemble_promotion_performed': False,
        'individual_and_complementarity_complete': False,
        'weights_fit_from_crossfitted_fully_tuned_training_predictions': True,
        'mode_fixed_per_experiment': True,
        'feature_manifest_sha256': file_hash(study.study / 'features/C0/manifest.json'),
        'feature_binding_sha256': file_hash(study.study / 'features/C0/binding.json'),
        'experiments': {}}
    for name, procedure in suite.items():
        directory = output / 'experiments' / name
        if not (directory / 'fit_receipts.json').exists():
            nested_outer(procedure, study.data['y'], study.data['folds'], directory)
        report = report_experiment(study, 'independent-MBTI', name, directory)
        proof['experiments'][name] = {'directory': str(directory.relative_to(output)),
            'metrics': report['metrics'], 'predictions_sha256': report['predictions_sha256'],
            'fit_receipts_sha256': report['fit_receipts_sha256']}
        atomic(output / 'partial.json', proof)
    proof.update(complete=True, individual_and_complementarity_complete=True)
    atomic(output / 'mbti.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'mbti.json').read_text())
    names = {f'M{i}' for i in range(1, 7)}
    expected = {'base'} | names | {'base+' + n + '-' + m for n in names for m in ('global', 'trait')}
    if not proof['complete'] or set(proof['experiments']) != expected or proof['external_scores_used_for_selection']:
        raise ProtocolViolation('MBTI individual or complementarity experiment missing or externally selected')
    study = Study(output); study.current = 'P02'; study.corpus_blocks('C0')
    data = validate_dataset()
    if file_hash(output.parent / 'features/C0/manifest.json') != proof['feature_manifest_sha256'] or file_hash(output.parent / 'features/C0/binding.json') != proof['feature_binding_sha256']:
        raise ProtocolViolation('MBTI feature source changed')
    for rec in proof['experiments'].values():
        directory = output / rec['directory']
        if file_hash(directory / 'sealed_predictions.npy') != rec['predictions_sha256'] or file_hash(directory / 'fit_receipts.json') != rec['fit_receipts_sha256']:
            raise ProtocolViolation('MBTI sealed predictions or receipts changed')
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
