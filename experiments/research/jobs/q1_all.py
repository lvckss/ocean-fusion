"""All three original Q1 inventories, with exact reuse of accepted BFI2 fits.

No generation, new post encoders, labels from test, or outer-OOF optimization.
Only the existing supervisor invokes this finite numerical experiment.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.inference import inventories as producer
from experiments.research.jobs.q1_bfi2 import teacher_blocks, SharedPointTabular
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.jobs.verify_fusion import NoNewFits, verify_fixed_fusions
from experiments.research.native import OriginalEnsemble, source_identity
from experiments.research.pipeline import Study, report_experiment
from experiments.research.protocol import (ROOT, DependencyBlocked, ProtocolViolation,
                                         array_hash, file_hash)
from experiments.research.questionnaires import Inventory, answer_features, parse_response, response_candidates
from experiments.research.methods import ridge_candidates
from experiments.research.tabular import nested_outer
from experiments.research.verify import remaining, validate_dataset, verify_predictions


def accepted_inventory(study, name, scope='train'):
    """Strict complete-roster loader, bound to actual native-accepted producers."""
    study = Path(study)
    required = producer.required_authors(scope)
    receipts = []
    canonical = None
    for path in sorted(study.glob('*/state.json')):
        state = json.loads(path.read_text())
        accepted = state.get('done', {}).get('teacher-inventory')
        if accepted is None:
            continue
        run = path.parent; proof_path = run / 'generation.json'
        if accepted['evidence_sha256'] != file_hash(proof_path):
            raise ProtocolViolation('Accepted inventory generation evidence changed')
        proof = json.loads(proof_path.read_text())
        if proof['inventory'] != name or proof['roster_scope'] != scope:
            continue
        manifest_path = run / 'response_manifest.json'
        if (not proof['complete'] or proof['labels_used'] or proof['test_labels_available']
                or proof['source_sha256'] != file_hash(producer.__file__)
                or proof['response_manifest_sha256'] != file_hash(manifest_path)):
            raise ProtocolViolation('Inventory source, labels or provenance manifest incompatible')
        manifest = json.loads(manifest_path.read_text())
        cache = study / 'teacher_inventories_v6' / name
        if (manifest['inventory'] != name or manifest['scope'] != scope
                or proof['binding_sha256'] != file_hash(cache / 'binding.json')
                or manifest['cache_binding_sha256'] != proof['binding_sha256']):
            raise ProtocolViolation('Inventory binding or author scope changed')
        calls = manifest['calls']
        if len(calls) != len(required) or {c['author'] for c in calls} != required:
            raise ProtocolViolation('Accepted inventory roster incomplete or duplicated')
        if proof['responses'] != [[c['author'], c['sha256']] for c in calls]:
            raise ProtocolViolation('Accepted inventory calls and response hashes differ')
        if canonical is not None and canonical != calls:
            raise ProtocolViolation('Conflicting accepted inventory outputs')
        canonical = calls
        receipts.append(dict(run=str(run), evidence='generation.json', sha256=file_hash(proof_path)))
    if canonical is None:
        raise DependencyBlocked(f'No accepted {name} {scope} producer; never substitute missing author rows')
    actual, checks = producer.checked_outputs(study, name, scope)
    if actual != canonical or checks['target_labels_read'] or checks['test_labels_available']:
        raise ProtocolViolation('Actual inventory text/prompt/model/mask checks differ from accepted outputs')
    inv = Inventory(**json.loads((study / 'inputs' / (name + '.json')).read_text()))
    ids = sorted(required); positions = {a: i for i, a in enumerate(ids)}
    values = np.full((len(ids), len(inv.items)), np.nan)
    for call in actual:
        saved = json.loads(Path(call['cache']).read_text())
        context = json.loads((study / 'teacher_bfi2_v5/contexts' / (str(call['author']) + '.json')).read_text())
        values[positions[call['author']]] = parse_response(saved['raw'], inv, {f['post_id'] for f in context['fragments']})
    return values, inv, dict(receipts=receipts, actual_checks=checks, author_ids=ids,
        answers_sha256=array_hash(values), mask_sha256=array_hash(np.isfinite(values)))


def input_blocks(study):
    """Train-only matrices. Later test generation never changes CV signatures."""
    answers, blocks, bfi_proof = teacher_blocks(study.study, require_test=False)
    all_answers = {'bfi2-60': answers}; proof = {'bfi2-60': bfi_proof}
    for name in ('rome-mbti60', 'ipip50'):
        values, inv, evidence = accepted_inventory(study.study, name, 'train')
        all_answers[name] = values; proof[name] = evidence
        blocks[name + '__raw'] = answer_features(values, inv)
        if name != 'rome-mbti60':
            blocks[name + '__aggregate'] = answer_features(values, inv, True)
    bag = study.bag('luar'); blocks['luar_mean'] = bag.means[:1288]
    folder = study.study / 'features/C0'
    manifest = json.loads((folder / 'manifest.json').read_text())
    if file_hash(folder / 'volume.npy') != manifest['files']['volume']:
        raise ProtocolViolation('Original label-free corpus volume changed')
    volume = np.load(folder / 'volume.npy')[:1288]
    expected_volume = np.c_[np.log1p(bag.counts[:1288]), bag.counts[:1288] > 0]
    if not np.array_equal(volume, expected_volume):
        raise ProtocolViolation('Questionnaire and corpus author/post counts differ')
    blocks['coverage'] = np.c_[*[np.isfinite(all_answers[n]).mean(1) for n in ('rome-mbti60','ipip50','bfi2-60')], volume]
    return blocks, proof, bag.counts[:1288] == 0


def build_components(study, blocks, private, empty, budget):
    choices = response_candidates(blocks, study.spec['grids'])
    components = {}
    # Keep the existing point numerical implementation/source envelope. The
    # point cache hashes only used feature blocks, targets, masks and exact IDs.
    # Therefore the old 44 BFI2 configs can be reused without aliasing unused
    # new inventory features or inventing a cross-procedure compatibility rule.
    shared = study.study / 'numerical_q1_bfi2_v5/point'
    source = {**source_identity(), 'all_inventory_job': file_hash(__file__)}
    for name in ('rome-mbti60', 'ipip50', 'bfi2-60'):
        for with_luar in ((False, True) if name == 'bfi2-60' else (False,)):
            for algorithm in ('ridge', 'catboost'):
                family = [c for c in choices if c.name.startswith(name + '-') and c.algorithm == algorithm
                          and ('luar_mean' in c.blocks) == with_luar]
                key = name + ('+U' if with_luar else '') + '-' + algorithm
                components[key] = SharedPointTabular(blocks, family, private / key, shared,
                    budget=budget, empty=empty, source=source)
    components['Q1-all77-selector'] = SharedPointTabular(blocks, choices, private / 'all77', shared,
        budget=budget, empty=empty, source=source)
    components['coverage-control'] = SharedPointTabular(blocks, ridge_candidates('coverage', ['coverage']),
        private / 'coverage', shared, budget=budget, empty=empty, source=source)
    for component in components.values():
        component.numeric_cache = study.study / 'numerical_q1_bfi2_v5/kernels'
    return components


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text())); remaining(output.parent)
    study = Study(output); study.current = 'P09a'
    atomic(output / 'usage_before_all77.json', json.loads((study.study / 'usage.json').read_text()))
    with study.budget.measured('cpu'):
        blocks, generation, empty = input_blocks(study)
    private = study.study / 'numerical_q1_all77_v6'
    components = build_components(study, blocks, private, empty, study.budget)
    source = study.cache / 'historical_base'; target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    base = OriginalEnsemble(target, study.budget); suite = {'base': base, **components}
    for name, component in components.items():
        for mode in ('global', 'trait'):
            suite['base+' + name + '-' + mode] = FixedFusion(base, component, private / 'fusions' / name, mode)
    proof = dict(complete=False, scope='all_inventory_Q1_exploratory_not_formal_support_audit_or_final_hybrid',
        configurations=77, outer_folds=5, inner_folds=3, generation=generation,
        feature_hashes={k: array_hash(v) for k,v in blocks.items()},
        component_identities={n:p.identity for n,p in components.items()},
        test_labels_used=False, test_features_used_for_CV=False, external_scores_used_for_selection=False,
        psychological_validity_claimed=False, negative_results_retained=True,
        individual_and_complementarity_complete=False, experiments={})
    for name, procedure in suite.items():
        directory = output / 'experiments' / name
        if not (directory / 'fit_receipts.json').exists():
            nested_outer(procedure, study.data['y'], study.data['folds'], directory)
        report = report_experiment(study, 'Q1-all77-inventories', name, directory)
        proof['experiments'][name] = dict(directory=str(directory.relative_to(output)),
            metrics=report['metrics'], predictions_sha256=report['predictions_sha256'],
            fit_receipts_sha256=report['fit_receipts_sha256'])
        atomic(output / 'partial.json', proof)
    proof.update(complete=True, individual_and_complementarity_complete=True)
    atomic(output / 'q1_all77.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'q1_all77.json').read_text())
    study = Study(output); study.current = 'P09a'
    with study.budget.measured('cpu'):
        blocks, generation, empty = input_blocks(study)
    if generation != proof['generation'] or {k:array_hash(v) for k,v in blocks.items()} != proof['feature_hashes']:
        raise ProtocolViolation('Q1 all-inventory inputs changed')
    private = study.study / 'numerical_q1_all77_v6'
    components = build_components(study, blocks, private, empty, NoNewFits())
    expected = {'base'} | set(components) | {'base+' + n + '-' + m for n in components for m in ('global','trait')}
    if (not proof['complete'] or len(expected) != 31 or set(proof['experiments']) != expected
            or proof['external_scores_used_for_selection']
            or proof['component_identities'] != {n:p.identity for n,p in components.items()}):
        raise ProtocolViolation('All77 Q1 families and complements incomplete or changed')
    data = validate_dataset()
    for rec in proof['experiments'].values():
        path = output / rec['directory']
        if file_hash(path / 'sealed_predictions.npy') != rec['predictions_sha256'] or file_hash(path / 'fit_receipts.json') != rec['fit_receipts_sha256']:
            raise ProtocolViolation('All77 Q1 predictions or receipts changed')
        verify_predictions(np.load(path / 'sealed_predictions.npy'),
            json.loads((path / 'fit_receipts.json').read_text()), data['y'], data['folds'])
    base = OriginalEnsemble(private / 'historical_base', NoNewFits())
    with study.budget.measured('cpu'):
        proof['actual_fusion_verification'] = verify_fixed_fusions(study, base, components, private, output, proof['experiments'])
    before = json.loads((output / 'usage_before_all77.json').read_text())
    after = json.loads((output.parent / 'usage.json').read_text())
    if before['created'] != after['created'] or before['limits'] != after['limits']:
        raise ProtocolViolation('Original all77 cumulative resource ledger reset or limits changed')
    atomic(output / 'usage_after_all77.json', after)
    proof['actual_verification_summary'] = dict(procedures_verified=len(expected), train_authors=1288,
        observed_targets=int(np.isfinite(data['y']).sum()),
        actual_outer_fusions_verified=proof['actual_fusion_verification']['actual_outer_fusions_verified'],
        actual_complete_branch_crossfits_verified=proof['actual_fusion_verification']['actual_complete_branch_crossfits_verified'],
        no_new_regressor_fits_during_verifier=True, no_teacher_generation=True,
        all_exact_response_files_and_original_shared_contexts_rechecked=True,
        all_folds_masks_prediction_and_receipt_hashes_rechecked=True,
        actual_shared_global_spending=after['spent'], actual_shared_P09_spending=after['phase_spent']['P09'],
        shared_ledger_not_isolated_experiment_cost=True,
        before_sha256=file_hash(output / 'usage_before_all77.json'), after_sha256=file_hash(output / 'usage_after_all77.json'))
    remaining(output.parent); atomic(output / 'q1_all77.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run','verify']); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); value = (run if args.action == 'run' else verify)(args.output.resolve())
    print(json.dumps(dict(complete=value['complete'], procedures=len(value['experiments']))))
