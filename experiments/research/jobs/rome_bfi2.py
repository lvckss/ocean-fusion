"""BFI2 continuous ROME, individual/complementary comparisons on existing supervisor."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.autonomy.run import atomic, check_frozen, identity
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.jobs.q1_bfi2 import teacher_blocks
from experiments.research.jobs.verify_fusion import NoNewFits, verify_fixed_fusions
from experiments.research.native import OriginalEnsemble
from experiments.research.pipeline import Study, report_experiment
from experiments.research.protocol import ROOT, ProtocolViolation, Targets, file_hash, array_hash
from experiments.research.questionnaires import Inventory
from experiments.research.rome.cv import RomeProcedure
from experiments.research.rome.model import configurations
from experiments.research.rome.training import AuxiliaryTargets
from experiments.research.selection import encode_items
from experiments.research.tabular import nested_outer
from experiments.research.verify import remaining, validate_dataset, verify_predictions


def prerequisite(study):
    run = study / 'q1_bfi2_first_v10'
    state = json.loads((run / 'state.json').read_text())
    accepted = state.get('done', {}).get('q1-bfi2-first')
    path = run / 'q1_bfi2.json'
    if not accepted or accepted['evidence_sha256'] != file_hash(path):
        raise ProtocolViolation('Required original Q1 comparison not supervisor-accepted')
    proof = json.loads(path.read_text())
    if (not proof['complete'] or not proof['neural_rome_implementation_allowed']
            or len(proof['experiments']) != 19
            or proof['actual_fusion_verification']['actual_complete_branch_crossfits_verified'] != 360):
        raise ProtocolViolation('Q1 individual/complement comparison incomplete')
    return dict(run=str(run), evidence='q1_bfi2.json', sha256=file_hash(path), task='q1-bfi2-first')


def build_components(study, private, answers, questions, inv, budget):
    bag = study.bag('luar'); aux = AuxiliaryTargets(np.arange(1288), answers)
    grid = configurations()
    families = {f: tuple(c for c in grid if c.family == f) for f in ('Q0', 'Q2', 'Q3', 'Q3-P', 'Q3-noaux')}
    families['ROME-all26-selector'] = grid
    return {name: RomeProcedure(bag, questions, inv, aux, choices, private / 'shared_models',
                                device='cuda', budget=budget) for name, choices in families.items()}


def prepare(study, private, budget):
    answers, _, generation = teacher_blocks(study.study, require_test=False)
    inv = Inventory(**json.loads((study.study / 'inputs/bfi2-60.json').read_text()))
    directory = study.study / 'items_bfi2_rome_v6'
    if (directory / 'manifest.json').exists():
        questions, _ = encode_items([inv], directory)
    else:
        with budget.measured('cuda'):
            questions, _ = encode_items([inv], directory)
    return answers, questions, inv, generation


def wait_for_gpu(output, predecessor, budget):
    """Serialize behind the existing GPU job, using its verified process identity.

    This is resource waiting inside a supervisor command, not another scheduler
    or a scientific acceptance gate. An unsuccessful predecessor does not block
    independent ROME work once the device is free.
    """
    while True:
        tick = time.monotonic()
        alive = predecessor is not None and identity(predecessor[0]) == predecessor[1]
        query = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=30, check=True)
        active = [int(p.strip()) for p in query.stdout.splitlines() if p.strip()]
        atomic(output / 'gpu_serialization.json', dict(time=time.time(), predecessor=predecessor,
            predecessor_verified_live=alive, actual_GPU_processes=active,
            status='waiting_for_gpu' if alive or active else 'device_free',
            waiting_is_not_GPU_compute=True, original_one_GPU_job_preserved=True))
        if not alive and not active:
            return
        check_frozen(json.loads((output / 'manifest.json').read_text()))
        time.sleep(10)
        budget.charge(active_wall_hours=(time.monotonic()-tick)/3600)


def run(output, predecessor=None):
    check_frozen(json.loads((output / 'manifest.json').read_text())); remaining(output.parent)
    dependency = prerequisite(output.parent)
    atomic(output / 'usage_before_ROME.json', json.loads((output.parent / 'usage.json').read_text()))
    study = Study(output); study.current = 'P09b'; budget = study.budget
    tests = [sys.executable, '-m', 'unittest', 'experiments.research.diagnostics.test_rome_regression', '-v']
    with budget.measured('cpu'):
        result = subprocess.run(tests, cwd=ROOT, capture_output=True, text=True, timeout=300)
    (output / 'actual_ROME_tests.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise ProtocolViolation('Actual ROME leakage/mask/nested tests failed; see retained log')
    wait_for_gpu(output, predecessor, budget)
    private = study.study / 'numerical_rome_bfi2_v6'
    answers, questions, inv, generation = prepare(study, private, budget)
    components = build_components(study, private, answers, questions, inv, budget)
    source = study.cache / 'historical_base'; target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    base = OriginalEnsemble(target, budget)
    suite = {'base': base, **components}
    for name, component in components.items():
        for mode in ('global', 'trait'):
            suite['base+' + name + '-' + mode] = FixedFusion(base, component, private / 'fusions' / name, mode)
    proof = dict(complete=False, scope='BFI2_ROME_architecture_not_full_P09_or_final_hybrid',
        prerequisite=dependency, outer_folds=5, inner_folds=3, configurations=26,
        generation=generation, question_vectors_sha256=array_hash(questions),
        item_manifest_sha256=file_hash(study.study / 'items_bfi2_rome_v6/manifest.json'),
        actual_test_log_sha256=file_hash(output / 'actual_ROME_tests.log'),
        actual_device='cuda', actual_dtype='float32', teacher_at_inference=False,
        teacher_masks_at_inference=False, original_post_embeddings_reused=True,
        test_labels_used=False, external_scores_used_for_selection=False,
        negative_results_retained=True, psychological_validity_claimed=False,
        individual_and_complementarity_complete=False,
        component_identities={n: p.identity for n, p in components.items()}, experiments={})
    for name, procedure in suite.items():
        directory = output / 'experiments' / name
        if not (directory / 'fit_receipts.json').exists():
            nested_outer(procedure, study.data['y'], study.data['folds'], directory)
        report = report_experiment(study, 'ROME-BFI2-continuous', name, directory)
        proof['experiments'][name] = dict(directory=str(directory.relative_to(output)),
            metrics=report['metrics'], predictions_sha256=report['predictions_sha256'],
            fit_receipts_sha256=report['fit_receipts_sha256'])
        atomic(output / 'partial.json', proof)
        remaining(output.parent)
    proof.update(complete=True, individual_and_complementarity_complete=True)
    atomic(output / 'rome_bfi2.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'rome_bfi2.json').read_text())
    if prerequisite(output.parent) != proof['prerequisite']:
        raise ProtocolViolation('ROME Q1 prerequisite changed')
    study = Study(output); study.current = 'P09b'; private = study.study / 'numerical_rome_bfi2_v6'
    # This cache must exist. The verifier may never invoke an encoder.
    vectors = study.study / 'items_bfi2_rome_v6/vectors.npy'
    item_manifest = study.study / 'items_bfi2_rome_v6/manifest.json'
    if (file_hash(item_manifest) != proof['item_manifest_sha256']
            or file_hash(vectors) != json.loads(item_manifest.read_text())['vectors_sha256']):
        raise ProtocolViolation('ROME frozen item embeddings changed')
    answers, _, generation = teacher_blocks(study.study, require_test=False)
    inv = Inventory(**json.loads((study.study / 'inputs/bfi2-60.json').read_text()))
    questions = np.load(vectors)
    if generation != proof['generation'] or array_hash(questions) != proof['question_vectors_sha256']:
        raise ProtocolViolation('ROME synthetic targets or item vectors changed')
    components = build_components(study, private, answers, questions, inv, NoNewFits())
    expected = {'base'} | set(components) | {'base+' + n + '-' + m for n in components for m in ('global', 'trait')}
    if (not proof['complete'] or set(proof['experiments']) != expected
            or proof['external_scores_used_for_selection'] or proof['test_labels_used']
            or proof['component_identities'] != {n: p.identity for n, p in components.items()}
            or proof['actual_test_log_sha256'] != file_hash(output / 'actual_ROME_tests.log')):
        raise ProtocolViolation('ROME comparison incomplete, externally selected, or modified')
    data = validate_dataset()
    for rec in proof['experiments'].values():
        path = output / rec['directory']
        if file_hash(path / 'sealed_predictions.npy') != rec['predictions_sha256'] or file_hash(path / 'fit_receipts.json') != rec['fit_receipts_sha256']:
            raise ProtocolViolation('ROME outer predictions/provenance changed')
        verify_predictions(np.load(path / 'sealed_predictions.npy'),
                           json.loads((path / 'fit_receipts.json').read_text()), data['y'], data['folds'])
    base = OriginalEnsemble(private / 'historical_base', NoNewFits())
    checks = []
    with study.budget.measured('cuda'):
        proof['actual_fusion_verification'] = verify_fixed_fusions(study, base, components, private, output, proof['experiments'])
        # All actual contexts used by individuals and fully tuned fusion branches.
        for name, component in components.items():
            for fold in range(5):
                fit = np.flatnonzero(data['folds'] != fold); valid = np.flatnonzero(data['folds'] == fold)
                scope = Targets(fit, data['y'][fit]); seed = 20261126 + fold
                checks.append(dict(component=name, fold=fold, kind='outer', **component.verify_context(scope, valid, seed)))
                from sklearn.model_selection import KFold
                for meta, (inside, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(fit)):
                    checks.append(dict(component=name, fold=fold, meta=meta, kind='complete_branch',
                        **component.verify_context(scope.subset(fit[inside]), fit[heldout], seed + 1001 + meta)))
    atomic(output / 'actual_ROME_checkpoint_checks.json', dict(contexts=checks, source_sha256=file_hash(__file__)))
    before = json.loads((output / 'usage_before_ROME.json').read_text())
    after = json.loads((output.parent / 'usage.json').read_text())
    if before['created'] != after['created'] or before['limits'] != after['limits']:
        raise ProtocolViolation('Original ROME cumulative resource ledger reset or limits changed')
    atomic(output / 'usage_after_ROME.json', after)
    proof['actual_verification_summary'] = dict(procedures_verified=len(expected),
        actual_nested_contexts_verified=len(checks), actual_checkpoint_references_verified=sum(c['actual_checkpoint_checks'] for c in checks),
        actual_outer_fusions_verified=proof['actual_fusion_verification']['actual_outer_fusions_verified'],
        actual_complete_branch_crossfits_verified=proof['actual_fusion_verification']['actual_complete_branch_crossfits_verified'],
        observed_targets=int(np.isfinite(data['y']).sum()), no_new_fits_in_verifier=True,
        checkpoint_checks_sha256=file_hash(output / 'actual_ROME_checkpoint_checks.json'),
        masks_normalizers_priors_epochs_and_replica_training_scoped=True,
        actual_test_log_sha256=proof['actual_test_log_sha256'],
        actual_shared_global_spending=after['spent'], actual_shared_P09_spending=after['phase_spent']['P09'],
        shared_ledger_not_isolated_experiment_cost=True,
        usage_before_sha256=file_hash(output / 'usage_before_ROME.json'), usage_after_sha256=file_hash(output / 'usage_after_ROME.json'))
    remaining(output.parent); atomic(output / 'rome_bfi2.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-predecessor', help='PID,boot-id,startticks of existing GPU worker')
    args = parser.parse_args()
    predecessor = None
    if args.gpu_predecessor:
        pid, boot, ticks = args.gpu_predecessor.split(',')
        predecessor = (int(pid), [boot, ticks])
    value = run(args.output.resolve(), predecessor) if args.action == 'run' else verify(args.output.resolve())
    print(json.dumps(dict(complete=value['complete'], procedures=len(value['experiments']))))
