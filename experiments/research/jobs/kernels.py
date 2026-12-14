"""Matched-information Kernel Fusion versus Late Fusion on frozen C0.

Every method receives words, characters, style and the predefined M4 MBTI
representation. Descriptive OOF scores never select a mode or a kernel.
Original full P03 and its ablations remain separate planned experiments.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.protocol import digest, file_hash, ProtocolViolation
from experiments.research.pipeline import Study, report_experiment
from experiments.research.native import OriginalEnsemble
from experiments.research.methods import kernel_methods, ridge_candidates, tabular
from experiments.research.composition import JointFusion
from experiments.research.tabular import nested_outer
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.verify import remaining, validate_dataset, verify_predictions


class FixedJoint:
    def __init__(self, branches, cache, mode):
        self.joint = JointFusion(branches, cache, allow_base=False)
        self.mode = mode
        self.identity = digest({'kind': 'fixed_joint_no_mode_selection',
            'joint': self.joint.identity, 'mode': mode, 'source': file_hash(__file__)})

    def predict(self, targets, valid, seed):
        return {**self.joint.fit_mode(targets, valid, seed, self.mode),
                'mode_selection_performed': False, 'mode_fixed_per_experiment': True}


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    remaining(output.parent)
    study = Study(output); study.current = 'P03'
    raw = study.corpus_blocks('C0')
    blocks = {name: raw[name] for name in ('words', 'chars', 'style')}
    blocks['mbti'] = raw['M4']
    empty = raw['post_counts'] == 0
    private = study.study / 'numerical_kernels_independent_v5'
    components = kernel_methods(blocks, private / 'components', empty, study.budget)
    late = {name: tabular(blocks, ridge_candidates(name, [name]), private / 'late' / name,
                         empty, study.budget) for name in blocks}
    for procedure in list(components.values()) + list(late.values()):
        procedure.numeric_cache = private / 'kernels'
    for mode in ('global', 'trait'):
        components['F0-' + mode] = FixedJoint(late, private / 'late-fusion', mode)
    source = study.cache / 'historical_base'; target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    base = OriginalEnsemble(target, study.budget)
    suite = {'base': base, **components}
    for name, component in components.items():
        for mode in ('global', 'trait'):
            suite[f'base+{name}-{mode}'] = FixedFusion(base, component, private / 'fusions' / name, mode)
    proof = {'complete': False, 'scope': 'matched_information_kernel_late_contrasts_not_full_P03',
        'outer_folds': 5, 'inner_folds': 3, 'test_labels_used': False,
        'external_scores_used_for_selection': False, 'negative_results_retained': True,
        'same_inputs_for_all_methods': ['words', 'chars', 'style', 'M4'],
        'C1_used': False, 'semantic_quality_claimed': False, 'final_promotion_performed': False,
        'individual_and_complementarity_complete': False, 'all_configurations': {'F1': 36, 'F2': 72},
        'fixed_fusion_mode_per_experiment': True,
        'training_only_transform_trace_RBF_distance_and_weights': True, 'experiments': {}}
    for name, procedure in suite.items():
        directory = output / 'experiments' / name
        if not (directory / 'fit_receipts.json').exists():
            nested_outer(procedure, study.data['y'], study.data['folds'], directory)
        report = report_experiment(study, 'matched-kernel-late', name, directory)
        proof['experiments'][name] = {'directory': str(directory.relative_to(output)),
            'metrics': report['metrics'], 'predictions_sha256': report['predictions_sha256'],
            'fit_receipts_sha256': report['fit_receipts_sha256']}
        atomic(output / 'partial.json', proof)
    proof.update(complete=True, individual_and_complementarity_complete=True)
    atomic(output / 'kernels.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'kernels.json').read_text())
    names = {'F1', 'F2', 'F1-F2-selector', 'F0-global', 'F0-trait'}
    expected = {'base'} | names | {'base+' + n + '-' + m for n in names for m in ('global', 'trait')}
    if not proof['complete'] or set(proof['experiments']) != expected or proof['external_scores_used_for_selection']:
        raise ProtocolViolation('Kernel/late comparison incomplete or externally selected')
    data = validate_dataset()
    for rec in proof['experiments'].values():
        directory = output / rec['directory']
        if file_hash(directory / 'sealed_predictions.npy') != rec['predictions_sha256'] or file_hash(directory / 'fit_receipts.json') != rec['fit_receipts_sha256']:
            raise ProtocolViolation('Kernel/late prediction or receipt changed')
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
