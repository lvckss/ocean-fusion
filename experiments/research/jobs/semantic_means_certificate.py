"""Recheck actual cached semantic fusion ancestry and cumulative CPU charges."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil

import numpy as np
from sklearn.model_selection import KFold

from bigfive.fusion import fit_convex_fusion, predict_convex_fusion
from experiments.autonomy.run import atomic, check_frozen
from experiments.research.jobs.fixed_fusion import FixedFusion
from experiments.research.jobs.semantic_means import MeanRidgeCPU, verify
from experiments.research.native import OriginalEnsemble
from experiments.research.pipeline import Study
from experiments.research.protocol import Budget, ProtocolViolation, Targets, array_hash, file_hash


class NoTraining:
    def charge(self, **increments):
        raise ProtocolViolation('Certificate attempted a new regressor fit')

    def measured(self, device):
        return nullcontext()


def certify(output, source):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    state = json.loads((source / 'state.json').read_text())
    if state['job_result']['returncode'] != 0:
        raise ProtocolViolation('Original training/verifier failed')
    prior_usage_path = output / 'actual_usage_before_certificate.json'
    shutil.copy2(output.parent / 'usage.json', prior_usage_path)
    prior_usage = json.loads(prior_usage_path.read_text())
    prior_local = prior_usage['phase_spent']['P05']
    for key in ('cpu_job_hours', 'active_wall_hours'):
        if prior_local.get(key, 0) <= 0 or prior_usage['spent'].get(key, 0) < prior_local[key]:
            raise ProtocolViolation('Original P05/global CPU charges were absent before certification')
    original = json.loads((source / 'semantic_means.json').read_text())
    for rec in original['experiments'].values():
        folder = source / rec['directory']; target = output / rec['directory']
        target.mkdir(parents=True, exist_ok=True)
        for name, key in [('sealed_predictions.npy', 'predictions_sha256'), ('fit_receipts.json', 'fit_receipts_sha256')]:
            if file_hash(folder / name) != rec[key]:
                raise ProtocolViolation('Original semantic output changed')
            shutil.copy2(folder / name, target / name)
    atomic(output / 'semantic_means.json', original)
    proof = verify(output)
    study = Study(output); study.current = 'P05'
    private = study.study / 'numerical_semantic_mean_ridge_cpu_v5'
    base = OriginalEnsemble(private / 'historical_base', NoTraining())
    checks = []
    with Budget(output.parent, phase='P05').measured('cpu'):
        for encoder in ('big5_mpnet', 'mpnet', 'luar', 'qwen3'):
            name = encoder + '-mean_ridge'
            extra = MeanRidgeCPU(study.bag(encoder), encoder, private / encoder, NoTraining())
            for mode in ('global', 'trait'):
                fusion = FixedFusion(base, extra, private / 'fusions' / name, mode)
                output_name = 'base+' + name + '-' + mode
                saved = np.load(output / proof['experiments'][output_name]['directory'] / 'sealed_predictions.npy')
                for fold in range(5):
                    fit = np.flatnonzero(study.data['folds'] != fold)
                    valid = np.flatnonzero(study.data['folds'] == fold)
                    scope = Targets(fit, study.data['y'][fit]); seed = 20261125 + fold + 1
                    cached = fusion.stack._fit(scope, valid, seed, mode)
                    expected_scopes = []
                    design = np.empty((len(fit), 2, 5))
                    for meta, (inside, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(fit)):
                        child = scope.subset(fit[inside]); rows = fit[heldout]
                        expected_scopes.append({'meta_train': child.ids.tolist(), 'meta_valid': rows.tolist()})
                        for j, branch in enumerate((base, extra)):
                            design[heldout, j] = branch.predict(child, rows, seed + 1000 + meta + 1)['predictions']
                    if cached['calibration_scopes'] != expected_scopes or not np.array_equal(cached['calibration'], design):
                        raise ProtocolViolation('Fusion calibration is not the cached complete tuned-branch crossfit')
                    weights = fit_convex_fusion(scope.values, design, mode)
                    outer_design = np.stack([branch.predict(scope, valid, seed)['predictions'] for branch in (base, extra)], axis=1)
                    prediction = predict_convex_fusion(weights, outer_design)
                    if not np.array_equal(prediction, cached['predictions']) or not np.array_equal(prediction, saved[valid]):
                        raise ProtocolViolation('Recomputed training-only fusion differs from saved outer predictions')
                    checks.append({'experiment': output_name, 'outer_fold': fold,
                        'fit_author_count': len(fit), 'crossfit_splits': 3,
                        'actual_complete_branch_predictions_checked': 6,
                        'calibration_sha256': array_hash(design),
                        'recomputed_fusion_matches_saved_outer_predictions_exactly': True})
    # Keep an immutable ledger snapshot; other live jobs may continue charging it.
    usage_path = output / 'actual_usage_snapshot.json'
    shutil.copy2(output.parent / 'usage.json', usage_path)
    usage = json.loads(usage_path.read_text()); local = usage['phase_spent']['P05']
    for key in ('cpu_job_hours', 'active_wall_hours'):
        if local.get(key, 0) <= 0 or usage['spent'].get(key, 0) < local[key]:
            raise ProtocolViolation('Actual P05 and global resource charges absent')
    analysis_path = source / 'attempts/independent-semantic-means-01/analysis.json'
    proof['crossfit_verification'] = {'actual_outer_fusions_verified': len(checks),
        'fully_tuned_inner_branch_predictions_checked': sum(v['actual_complete_branch_predictions_checked'] for v in checks),
        'all_cached_calibrations_and_scopes_match_replayed_complete_branches': True,
        'all_40_training_only_weight_recomputations_match_saved_outer_predictions': len(checks) == 40,
        'new_regressor_fits_for_certificate': 0, 'checks': checks}
    proof['actual_cpu_budget_evidence'] = {'usage_snapshot': usage_path.name,
        'usage_snapshot_sha256': file_hash(usage_path), 'original_created_preserved': usage['created'],
        'before_certificate_snapshot': prior_usage_path.name,
        'before_certificate_snapshot_sha256': file_hash(prior_usage_path),
        'P05_accumulated_before_any_certificate_resource_charge': prior_local,
        'global_accumulated_before_any_certificate_resource_charge': prior_usage['spent'],
        'actual_P05_accumulated': local, 'actual_global_accumulated': usage['spent'],
        'both_positive_CPU_and_wall_charges_checked': True,
        'budget_source_sha256': file_hash(Path(__file__).parents[1] / 'protocol.py')}
    proof['prior_review_preserved'] = {'source_run': str(source),
        'original_evidence_sha256': file_hash(source / 'semantic_means.json'),
        'analysis': json.loads(analysis_path.read_text()), 'analysis_sha256': file_hash(analysis_path),
        'original_predictions_and_receipts_reused_exactly': True}
    atomic(output / 'semantic_means.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    result = certify(args.output.resolve(), args.source.resolve())
    print(json.dumps({'complete': result['complete'], 'checked_fusions': result['crossfit_verification']['actual_outer_fusions_verified']}))
