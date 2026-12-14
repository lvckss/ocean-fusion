"""Joint CPU fusion of all predeclared, already evaluated primitive families.

Original estimators, original full tuned-branch crossfits, existing supervisor.
Only joint simplex weights are new. No primitive training or new embeddings.
This exploratory comparison does not replace full P05-P10 consolidation.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from sklearn.model_selection import KFold

from bigfive.fusion import fit_convex_fusion, predict_convex_fusion
from experiments.autonomy.run import atomic, check_frozen
from experiments.research.features import statistical_pooling
from experiments.research.jobs import kernels_zero_mbti, mean_mlp_cpu, q1_bfi2
from experiments.research.jobs.fixed_fusion import link_completed
from experiments.research.jobs.kernels import FixedJoint
from experiments.research.jobs.semantic_means import MeanRidgeCPU
from experiments.research.jobs.semantic_selection_cpu import prerequisites as semantic_dependencies
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.jobs.verify_mean_mlp import audit_cpu_components
from experiments.research.methods import ridge_candidates, tabular
from experiments.research.native import OriginalEnsemble
from experiments.research.pipeline import Study, report_experiment
from experiments.research.protocol import ROOT, ProtocolViolation, Targets, array_hash, digest, file_hash
from experiments.research.tabular import nested_outer
from experiments.research.verify import remaining, verify_predictions


class MemoizedBranch:
    """One-process reuse of exactly identical labelled fit/valid/seed requests."""
    def __init__(self, procedure):
        self.procedure = procedure; self.records = {}; self.hits = 0
        self.identity = digest(dict(primitive=procedure.identity,
            pure_execution_memoizer_source=file_hash(__file__)))

    def predict(self, targets, valid, seed):
        targets.assert_predict(valid)
        audit = targets.audit()
        key = digest(dict(fit=audit, valid=list(map(int, valid)), seed=int(seed)))
        if key in self.records:
            self.hits += 1
            return self.records[key]
        record = self.procedure.predict(targets, valid, seed)
        if (record['fit_audit'] != audit or record['predictions'].shape != (len(valid), 5)
                or not np.isfinite(record['predictions']).all()):
            raise ProtocolViolation('Memoized primitive returned a different fit scope or invalid predictions')
        self.records[key] = record
        return record


def dependencies(study):
    result = semantic_dependencies(study)
    for name, task, evidence in (
            ('pooling_mean_mlp_cpu_v6', 'pooling-mean-mlp-cpu', 'mean_mlp.json'),
            ('fixed_late_pooling_v5', 'fixed-late-pooling', 'fixed_fusion.json'),
            ('matched_kernel_zero_mbti_v8', 'matched-kernel-late-zero-mbti', 'kernels_zero_mbti.json'),
            ('q1_bfi2_first_v10', 'q1-bfi2-first', 'q1_bfi2.json')):
        origin = study / name; path = origin / evidence
        accepted = json.loads((origin / 'state.json').read_text()).get('done', {}).get(task)
        proof = json.loads(path.read_text())
        if not accepted or accepted['evidence_sha256'] != file_hash(path) or not proof['complete']:
            raise ProtocolViolation('Required original primitive procedure not native accepted: ' + name)
        manifest = json.loads((origin / 'manifest.json').read_text())
        for source in ('experiments/research/tabular.py', 'bigfive/models.py'):
            if manifest['protected'].get(str(ROOT / source)) != file_hash(ROOT / source):
                raise ProtocolViolation('Primitive numerical method incompatible: ' + name + '/' + source)
        details = {}
        if name == 'pooling_mean_mlp_cpu_v6':
            sidecar = proof['actual_CPU_checkpoint_verification']['all_checkpoint_file_records_sidecar']
            audit_path = origin / sidecar['file']
            if file_hash(audit_path) != sidecar['sha256']:
                raise ProtocolViolation('Original pooling checkpoint audit changed')
            actual = json.loads(audit_path.read_text())
            for record in actual['actual_checkpoint_records']:
                if file_hash(record['file']) != record['sha256']:
                    raise ProtocolViolation('Original pooling CPU weights changed')
            for record in actual['actual_context_checks']:
                if file_hash(record['context_file']) != record['context_sha256']:
                    raise ProtocolViolation('Original pooling CPU calibration changed')
            details = dict(checkpoints_rehashed=len(actual['actual_checkpoint_records']),
                contexts_rehashed=len(actual['actual_context_checks']), checkpoint_audit_sha256=sidecar['sha256'])
        result.append(dict(run=str(origin), task=task, evidence=evidence,
            sha256=file_hash(path), actual_source_checks=details))
    return result


def build(study, private):
    no_fits = NoNewFits(); branches = {}; groups = {}
    # Constructor identities and cache paths are those of the accepted jobs.
    # No selected calibration is substituted for a complete branch prediction.
    source = study.cache / 'historical_base'; target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    branches['base'] = OriginalEnsemble(target, no_fits)
    kernel, _, policy = kernels_zero_mbti.build(study,
        study.study / 'numerical_kernels_zero_mbti_v8', no_fits)
    groups['kernel'] = ['kernel/' + n for n in kernel]
    branches.update({'kernel/' + n:p for n,p in kernel.items()})
    semantic = {}
    for encoder in ('big5_mpnet', 'mpnet', 'luar', 'qwen3'):
        semantic[encoder + '-mean_ridge'] = MeanRidgeCPU(study.bag(encoder), encoder,
            study.study / 'numerical_semantic_mean_ridge_cpu_v5' / encoder, no_fits)
    semantic.update(mean_mlp_cpu.build_components(study, 'semantic',
        study.study / 'numerical_semantic_mean_mlp_cpu_v6', no_fits))
    groups['semantic'] = ['semantic/' + n for n in semantic]
    branches.update({'semantic/' + n:p for n,p in semantic.items()})
    bag = study.bag('luar'); blocks = statistical_pooling(bag.means, bag.seconds, bag.counts)
    pooled = {}; original = study.study / 'numerical_fixed_modes_v5'
    for form in ('S0', 'S1', 'S2', 'S3'):
        p = tabular(blocks, ridge_candidates(form, [form]), original / form, bag.counts == 0, no_fits)
        p.numeric_cache = original / 'kernel_cache'; pooled[form + '-ridge'] = p
    pooled.update(mean_mlp_cpu.build_components(study, 'pooling',
        study.study / 'numerical_pooling_mean_mlp_cpu_v6', no_fits))
    groups['pooling'] = ['pooling/' + n for n in pooled]
    branches.update({'pooling/' + n:p for n,p in pooled.items()})
    answers, blocks, generation = q1_bfi2.teacher_blocks(study.study, require_test=False)
    blocks['luar_mean'] = bag.means[:1288]
    blocks['coverage'] = np.c_[np.isfinite(answers).mean(1), np.log1p(bag.counts[:1288])]
    q1 = q1_bfi2.build_components(study, blocks, study.study / 'numerical_q1_bfi2_v5', bag.counts[:1288] == 0)
    for p in q1.values(): p.budget = no_fits
    groups['questionnaire'] = ['questionnaire/' + n for n in q1]
    branches.update({'questionnaire/' + n:p for n,p in q1.items()})
    if len(branches) != 28 or sorted(map(len, groups.values())) != [5, 6, 8, 8] or policy['actual_nonzero_M4_entries']:
        raise ProtocolViolation('The complete predeclared 28-branch CPU pool must be preserved')
    return {n:MemoizedBranch(p) for n,p in branches.items()}, groups, generation


def make_suite(branches, groups, private):
    subsets = {'joint': list(branches)}
    for group, names in groups.items(): subsets['without-group-' + group] = [n for n in branches if n not in names]
    for name in branches:
        if name != 'base': subsets['without-' + name] = [n for n in branches if n != name]
    suite = dict(branches); joints = {}
    for name, names in subsets.items():
        for mode in ('global', 'trait'):
            key = name + '-' + mode
            suite[key] = FixedJoint({n:branches[n] for n in names}, private / 'joints' / name, mode)
            joints[key] = (name, names, mode)
    return suite, joints


def verify_joints(branches, suite, joints, y, folds, output, experiments):
    checks = []
    for name, (_, names, mode) in joints.items():
        saved = np.load(output / experiments[name]['directory'] / 'sealed_predictions.npy')
        for outer in range(5):
            fit = np.flatnonzero(folds != outer); valid = np.flatnonzero(folds == outer)
            scope = Targets(fit, y[fit]); seed = 20261125 + outer + 1
            cached = suite[name].joint.fit_mode(scope, valid, seed, mode)
            design = np.empty((len(fit), len(names), 5)); scopes = []
            for meta, (inside, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(fit)):
                child = scope.subset(fit[inside]); rows = fit[heldout]
                for j, branch in enumerate(names):
                    design[heldout, j] = branches[branch].predict(child, rows, seed + 1000 + meta + 1)['predictions']
                scopes.append(dict(fit=child.audit(), valid=rows.tolist()))
            weights = fit_convex_fusion(scope.values, design, mode)
            heldout = np.stack([branches[n].predict(scope, valid, seed)['predictions'] for n in names], 1)
            prediction = predict_convex_fusion(weights, heldout)
            if (cached['fit_audit'] != scope.audit() or cached['calibration_scopes'] != scopes
                    or cached['branch_names'] != names or cached['mode'] != mode
                    or not np.array_equal(cached['weights']['weights'], weights['weights'])
                    or not np.array_equal(prediction, cached['predictions'])
                    or not np.array_equal(prediction, saved[valid])):
                raise ProtocolViolation('Joint weights, full tuned-branch crossfits or saved predictions changed')
            checks.append(dict(procedure=name, outer_fold=outer, branches=len(names),
                complete_tuned_branch_crossfits=3*len(names), design_sha256=array_hash(design),
                max_kkt_violation=max(d['kkt_violation'] for d in weights['diagnostics'])))
    return dict(actual_joint_outer_contexts_verified=len(checks),
        actual_complete_tuned_branch_crossfits_verified=sum(c['complete_tuned_branch_crossfits'] for c in checks),
        checks=checks, new_primitive_fits=0)


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text())); remaining(output.parent)
    study = Study(output); study.current = 'P05'; private = study.study / 'numerical_joint_cpu_v8'
    atomic(output / 'usage_before_joint.json', json.loads((study.study / 'usage.json').read_text()))
    with study.budget.measured('cpu'):
        tested = subprocess.run([sys.executable, '-m', 'unittest',
            'experiments.research.diagnostics.test_joint_cpu', '-v'], cwd=ROOT, capture_output=True, text=True, timeout=300)
        log = output / 'actual_joint_tests.log'; log.write_text(tested.stdout + tested.stderr)
        if tested.returncode or 'Ran 2 tests' not in tested.stderr or 'skipped=' in tested.stderr:
            raise ProtocolViolation('Actual joint scope/cache/weight corruption tests failed')
        deps = dependencies(study.study); quality = kernels_zero_mbti.quality_dependency(study.study)
        branches, groups, generation = build(study, private)
        suite, joints = make_suite(branches, groups, private)
        if len(suite) != 92 or len(joints) != 64: raise ProtocolViolation('CPU joint contrasts were pruned')
        proof = dict(complete=False, scope='all28_CPU_branch_joint_fusion_not_full_P05_P10',
            dependencies=deps, input_quality_dependency=quality, generation=generation,
            branches={n:p.identity for n,p in branches.items()}, groups=groups,
            hypotheses='Joint complementary signals can improve a fixed ensemble; individual RMSE never gates admission',
            fixed_modes=['global','trait'], new_primitive_fits=0, outer_folds=5, inner_folds=3,
            test_labels_used=False, external_scores_used_for_selection=False,
            exploratory_after_earlier_external_observations=True, final_model_selected=False,
            negative_results_retained=True, individual_and_complementarity_complete=False,
            post_embeddings_regenerated=False, GPU_or_teacher_generation=False, experiments={})
        for name, p in suite.items():
            path = output / 'experiments' / name
            if not (path / 'fit_receipts.json').exists(): nested_outer(p, study.data['y'], study.data['folds'], path)
            report = report_experiment(study, 'joint-CPU-all28', name, path)
            proof['experiments'][name] = dict(directory=str(path.relative_to(output)), metrics=report['metrics'],
                predictions_sha256=report['predictions_sha256'], fit_receipts_sha256=report['fit_receipts_sha256'])
            atomic(output / 'partial.json', proof)
        proof.update(complete=True, individual_and_complementarity_complete=True,
            actual_primitive_contexts_loaded=sum(len(p.records) for p in branches.values()),
            pure_memory_cache_hits=sum(p.hits for p in branches.values()))
        atomic(output / 'joint_cpu.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    study = Study(output); study.current = 'P05'; proof = json.loads((output / 'joint_cpu.json').read_text())
    with study.budget.measured('cpu'):
        if proof['dependencies'] != dependencies(study.study) or proof['input_quality_dependency'] != kernels_zero_mbti.quality_dependency(study.study):
            raise ProtocolViolation('Accepted primitive source dependencies changed')
        branches, groups, generation = build(study, study.study / 'numerical_joint_cpu_v8')
        suite, joints = make_suite(branches, groups, study.study / 'numerical_joint_cpu_v8')
        if (not proof['complete'] or len(suite) != 92 or set(suite) != set(proof['experiments'])
                or proof['groups'] != groups or proof['branches'] != {n:p.identity for n,p in branches.items()}
                or proof['generation'] != generation or proof['external_scores_used_for_selection']):
            raise ProtocolViolation('Joint branch pool, scope, source or complete contrasts changed')
        for name, record in proof['experiments'].items():
            path = output / record['directory']; saved = np.load(path / 'sealed_predictions.npy')
            if file_hash(path / 'sealed_predictions.npy') != record['predictions_sha256'] or file_hash(path / 'fit_receipts.json') != record['fit_receipts_sha256']:
                raise ProtocolViolation('Joint predictions or fit receipts changed')
            verify_predictions(saved, json.loads((path / 'fit_receipts.json').read_text()), study.data['y'], study.data['folds'])
            if name in branches:
                for outer in range(5):
                    fit = np.flatnonzero(study.data['folds'] != outer); valid = np.flatnonzero(study.data['folds'] == outer)
                    actual = branches[name].predict(Targets(fit, study.data['y'][fit]), valid, 20261125 + outer + 1)
                    if not np.array_equal(saved[valid], actual['predictions']):
                        raise ProtocolViolation('Individual output differs from accepted complete primitive procedure')
        actual = verify_joints(branches, suite, joints, study.data['y'], study.data['folds'], output, proof['experiments'])
        if (actual['actual_joint_outer_contexts_verified'] != 320
                or actual['actual_complete_tuned_branch_crossfits_verified'] != 25260
                or any(len(p.records) != 20 for p in branches.values()) or torch.cuda.is_initialized()):
            raise ProtocolViolation('All branch scopes, ablations and training-only weight checks are required')
        atomic(output / 'actual_all_joint_checks.json', actual)
        mlps = {n:p.procedure for n,p in branches.items() if isinstance(p.procedure, mean_mlp_cpu.MeanMLPCPU)}
        native = audit_cpu_components(mlps, study.data['y'])
        if (len(mlps) != 8 or native['actual_contexts_verified'] != 160
                or native['actual_fit_record_references_verified'] != 2240):
            raise ProtocolViolation('All original CPU optimizer/stopping/normalizer/replica contexts are required')
        atomic(output / 'actual_CPU_native_checks.json', native)
    before = json.loads((output / 'usage_before_joint.json').read_text()); after = json.loads((study.study / 'usage.json').read_text())
    if before['created'] != after['created'] or before['limits'] != after['limits']:
        raise ProtocolViolation('Shared accumulated resource ledger reset or limits changed')
    atomic(output / 'usage_after_joint.json', after)
    proof['actual_verification_summary'] = dict(procedures=92, outer_predictions_and_masks_checked=460,
        joint_outer_contexts=320, complete_tuned_branch_crossfit_references=25260,
        distinct_complete_primitive_contexts=560, new_primitive_fits=0, CUDA_initialized=False,
        original_MLP_weight_and_context_hashes_rechecked=True,
        actual_CPU_contexts_verified=160, actual_CPU_fit_record_references_verified=2240,
        actual_CPU_native_checks_sha256=file_hash(output / 'actual_CPU_native_checks.json'),
        all_joint_checks_sha256=file_hash(output / 'actual_all_joint_checks.json'),
        shared_usage_after_sha256=file_hash(output / 'usage_after_joint.json'),
        shared_resources_not_exclusive_job_cost=True)
    remaining(study.study); atomic(output / 'joint_cpu.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run','verify']); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); value = (run if args.action == 'run' else verify)(args.output.resolve())
    print(json.dumps(dict(complete=value['complete'], procedures=len(value['experiments']))))
