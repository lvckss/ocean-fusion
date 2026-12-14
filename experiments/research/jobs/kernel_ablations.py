"""Existing matched kernel/late block ablations, independent of GPU tasks.

Every block is removed in turn; no removal is chosen from external scores.
Keep individual procedures and both fixed original-ensemble complements.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.protocol import file_hash, ProtocolViolation
from experiments.research.pipeline import Study, report_experiment
from experiments.research.native import OriginalEnsemble
from experiments.research.methods import kernel_methods, ridge_candidates, tabular
from experiments.research.tabular import nested_outer
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.jobs.kernels import FixedJoint
from experiments.research.jobs.retrieval import seed_primitive_cache
from experiments.research.verify import remaining, validate_dataset, verify_predictions


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text())); remaining(output.parent)
    study = Study(output); study.current = 'P03'; raw = study.corpus_blocks('C0')
    blocks = {name: raw[name] for name in ('words', 'chars', 'style')}; blocks['mbti'] = raw['M4']
    empty = raw['post_counts'] == 0; private = study.study / 'numerical_kernel_ablations_v5'
    source = study.cache / 'historical_base'; target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    base = OriginalEnsemble(target, study.budget)
    seed_primitive_cache(study.study / 'kernel_cache_v4', private / 'kernels')
    full = kernel_methods(blocks, private / 'full-reference', empty, study.budget)
    late = {name: tabular(blocks, ridge_candidates(name, [name]), private / 'late' / name,
                         empty, study.budget) for name in blocks}
    for p in late.values(): p.numeric_cache = private / 'kernels'
    components = {}
    for dropped in blocks:
        keep = [i for i, name in enumerate(blocks) if name != dropped]
        reduced = {name: value for name, value in blocks.items() if name != dropped}
        choices = []
        for family in ('F1', 'F2'):
            for candidate in full[family].candidates:
                weights = tuple(candidate.weights[i] for i in keep); total = sum(weights)
                if total > 0:
                    choices.append(replace(candidate, name=candidate.name + '-without-' + dropped,
                        blocks=tuple(candidate.blocks[i] for i in keep), weights=tuple(w / total for w in weights)))
        key = 'kernel-without-' + dropped
        components[key] = tabular(reduced, choices, private / 'components' / key, empty, study.budget)
        components[key].numeric_cache = private / 'kernels'
        for mode in ('global', 'trait'):
            components['late-' + mode + '-without-' + dropped] = FixedJoint(
                {name: p for name, p in late.items() if name != dropped}, private / 'late-fusions' / dropped, mode)
    suite = {'base': base, **components}
    for name, p in components.items():
        for mode in ('global', 'trait'):
            suite['base+' + name + '-' + mode] = FixedFusion(base, p, private / 'fusions' / name, mode)
    reference = study.study / 'matched_kernel_late_v5'
    accepted = json.loads((reference / 'state.json').read_text())['done']['matched-kernel-late']
    if file_hash(reference / 'kernels.json') != accepted['evidence_sha256']:
        raise ProtocolViolation('Matched full-model reference changed')
    proof = {'complete': False, 'scope': 'all_matched_block_ablations_not_full_P03_hybrid',
        'outer_folds': 5, 'inner_folds': 3, 'test_labels_used': False,
        'external_scores_used_for_selection': False, 'negative_results_retained': True,
        'removed_blocks': list(blocks), 'MBTI_representation_fixed_before_scores': 'M4',
        'every_removal_evaluated_individually_and_with_base': True,
        'late_and_complement_modes_fixed_per_experiment': True,
        'full_reference_run': str(reference), 'full_reference_sha256': file_hash(reference / 'kernels.json'),
        'individual_and_complementarity_complete': False, 'experiments': {}}
    for name, p in suite.items():
        directory = output / 'experiments' / name
        if not (directory / 'fit_receipts.json').exists():
            nested_outer(p, study.data['y'], study.data['folds'], directory)
        score = report_experiment(study, 'matched-kernel-ablations', name, directory)
        proof['experiments'][name] = {'directory': str(directory.relative_to(output)),
            'metrics': score['metrics'], 'predictions_sha256': score['predictions_sha256'],
            'fit_receipts_sha256': score['fit_receipts_sha256']}
        atomic(output / 'partial.json', proof)
    proof.update(complete=True, individual_and_complementarity_complete=True)
    atomic(output / 'ablations.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'ablations.json').read_text()); data = validate_dataset()
    components = {family + '-without-' + block for family in ('kernel', 'late-global', 'late-trait')
                  for block in ('words', 'chars', 'style', 'mbti')}
    expected = {'base'} | components | {'base+' + name + '-' + mode for name in components for mode in ('global', 'trait')}
    if not proof['complete'] or set(proof['experiments']) != expected or proof['external_scores_used_for_selection']:
        raise ProtocolViolation('Block ablation cases missing or externally selected')
    for rec in proof['experiments'].values():
        folder = output / rec['directory']
        if file_hash(folder / 'sealed_predictions.npy') != rec['predictions_sha256'] or file_hash(folder / 'fit_receipts.json') != rec['fit_receipts_sha256']:
            raise ProtocolViolation('Ablation predictions/receipts changed')
        verify_predictions(np.load(folder / 'sealed_predictions.npy'),
            json.loads((folder / 'fit_receipts.json').read_text()), data['y'], data['folds'])
    remaining(output.parent)
    proof['actual_verification_summary'] = {'procedures_verified': len(expected), 'all_37_required_cases_present': True,
        'all_prediction_and_receipt_hashes_matched': True, 'original_folds_and_masks_verified': True,
        'outer_folds': 5, 'inner_folds': 3, 'observed_targets': int(np.isfinite(data['y']).sum()),
        'all_four_block_removals_retained': True, 'external_scores_used_for_selection': False,
        'test_labels_used': False, 'verifier_source_sha256': file_hash(__file__)}
    atomic(output / 'ablations.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify']); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); result = (run if args.action == 'run' else verify)(args.output.resolve())
    print(json.dumps({k: result[k] for k in ('complete', 'scope', 'individual_and_complementarity_complete')}))
