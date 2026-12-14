"""Verify fixed late fusion against cached complete, tuned branch predictions."""
from contextlib import nullcontext

import numpy as np
from sklearn.model_selection import KFold

from bigfive.fusion import fit_convex_fusion, predict_convex_fusion
from experiments.research.jobs.fixed_fusion import FixedFusion
from experiments.research.protocol import Targets, ProtocolViolation, array_hash, file_hash


class NoNewFits:
    def charge(self, **increments):
        raise ProtocolViolation('Fusion verification attempted a new regressor fit')

    def measured(self, device):
        return nullcontext()


def verify_fixed_fusions(study, base, components, private, output, experiments):
    checks = []
    for name, extra in components.items():
        for mode in ('global', 'trait'):
            procedure = FixedFusion(base, extra, private / 'fusions' / name, mode)
            key = 'base+' + name + '-' + mode
            saved = np.load(output / experiments[key]['directory'] / 'sealed_predictions.npy')
            for fold in range(5):
                fit = np.flatnonzero(study.data['folds'] != fold)
                valid = np.flatnonzero(study.data['folds'] == fold)
                scope = Targets(fit, study.data['y'][fit]); seed = 20261125 + fold + 1
                cached = procedure.stack._fit(scope, valid, seed, mode)
                design = np.empty((len(fit), 2, 5)); scopes = []
                for meta, (inside, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(fit)):
                    child = scope.subset(fit[inside]); rows = fit[heldout]
                    scopes.append({'meta_train': child.ids.tolist(), 'meta_valid': rows.tolist()})
                    for j, branch in enumerate((base, extra)):
                        design[heldout, j] = branch.predict(child, rows, seed + 1000 + meta + 1)['predictions']
                if cached['calibration_scopes'] != scopes or not np.array_equal(cached['calibration'], design):
                    raise ProtocolViolation('Fusion design differs from complete tuned-branch crossfit')
                weights = fit_convex_fusion(scope.values, design, mode)
                external = np.stack([b.predict(scope, valid, seed)['predictions'] for b in (base, extra)], axis=1)
                prediction = predict_convex_fusion(weights, external)
                if not np.array_equal(prediction, cached['predictions']) or not np.array_equal(prediction, saved[valid]):
                    raise ProtocolViolation('Training-only fusion weights do not reproduce saved outer predictions')
                checks.append({'experiment': key, 'outer_fold': fold,
                    'complete_tuned_branch_crossfits_checked': 6, 'calibration_sha256': array_hash(design),
                    'original_training_splits_verified': True, 'outer_predictions_reproduced_exactly': True})
    return {'actual_outer_fusions_verified': len(checks),
        'actual_complete_branch_crossfits_verified': 6 * len(checks),
        'new_regressor_fits_for_verifier': 0, 'all_training_only_weight_recomputations_match_saved_outer_predictions': True,
        'external_labels_used_for_weight_fitting': False, 'checks': checks,
        'verifier_source_sha256': file_hash(__file__)}
