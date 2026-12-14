"""Audit actual native CPU checkpoints, optimizer selection and stopping scopes.

No training or model inference is performed. Reconstruct the original inner
splits and native fit envelopes, and compare stored normalizers and masks to
their corresponding training rows. Full model records remain in a sidecar.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split

from bigfive.mil import digest as native_digest, fit_normalizer
from bigfive.models import rmse_by_trait
from experiments.research.jobs.mean_mlp_cpu import native_fit_signature
from experiments.research.protocol import ProtocolViolation, file_hash
from experiments.semantic_mil.engine import Trainer


def audit_cpu_components(components, y):
    checks = []; models = {}
    for name, component in components.items():
        cfg = component.protocol; trainer = Trainer(component.data, y, component.directory, cfg, 'cpu')
        trainer.code = native_digest({'native_code': trainer.code,
            'CPU_adapter_sha256': file_hash(Path(__file__).with_name('mean_mlp_cpu.py')),
            'device': 'cpu', 'dtype': 'float32'})

        def checkpoint(candidate, fit, seed, stop=None, epochs=None):
            signature = native_fit_signature(trainer, 'mean_mlp', candidate, fit, seed, stop, epochs)
            path = component.directory / 'fits' / native_digest(signature) / 'complete.pt'
            if not path.exists():
                raise ProtocolViolation('Actual selected native CPU checkpoint missing')
            key = str(path)
            if key not in models:
                record = torch.load(path, map_location='cpu', weights_only=False)
                if record['signature'] != signature or not record['complete'] or not np.array_equal(record['fit_indices'], fit):
                    raise ProtocolViolation('CPU checkpoint source/device/fit/stopping signature differs')
                if not np.array_equal(record['training_label_mask'], np.isfinite(y[fit])):
                    raise ProtocolViolation('Actual native training mask differs, including valid zero labels')
                if not np.array_equal(record['prior'], np.nanmean(y[fit], axis=0)):
                    raise ProtocolViolation('CPU checkpoint prior uses different training labels')
                normalizer = fit_normalizer(component.data, fit)
                if (record['normalizer']['fit_indices'] != fit.tolist()
                        or not np.array_equal(normalizer['center'], record['normalizer']['center'])
                        or not np.array_equal(normalizer['scale'], record['normalizer']['scale'])):
                    raise ProtocolViolation('Actual CPU normalizer uses different author moments/scope')
                models[key] = {'component': name, 'file': key, 'sha256': file_hash(path),
                    'fit_authors': len(fit), 'stop_authors': 0 if stop is None else len(stop),
                    'device': signature['device'], 'complete': True,
                    'trainable_parameters': record['trainable_parameters'],
                    'native_record_training_seconds': record['training_seconds'],
                    'actual_mask_prior_normalizer_and_target_hashes_verified': True,
                    '_record': record}
            return models[key]['_record']

        for path in sorted((component.directory / 'contexts').glob('*/result.pt')):
            result = torch.load(path, map_location='cpu', weights_only=False); sig = result['signature']
            fit = np.asarray(sig['fit'], dtype=np.int64); valid = np.asarray(sig['valid'], dtype=np.int64); seed = sig['seed']
            if (not result['complete'] or np.intersect1d(fit, valid).size
                    or sig['kind'] != 'mean_mlp' or sig['source'] != component.data.source
                    or sig['code'] != trainer.code or sig['protocol'] != cfg or sig['anchors']
                    or sig['training_labels_sha256'] != hashlib.sha256(y[fit].tobytes()).hexdigest()):
                raise ProtocolViolation('Actual CPU context signature or original training labels differ')
            assignments = np.full(len(fit), -1, dtype=int); epochs = np.zeros((2, 3), dtype=int); paths = []
            for meta, (inside, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(fit)):
                assignments[heldout] = meta; inner_fit = fit[inside]
                early_fit, early_stop = train_test_split(inner_fit, test_size=cfg['early_stop_fraction'], random_state=seed+1000+meta)
                if np.intersect1d(early_fit, early_stop).size or not set(early_stop) <= set(inner_fit):
                    raise ProtocolViolation('Native stopping split leaked from inner heldout')
                for candidate, settings in enumerate(cfg['candidates']):
                    model_seed = seed+10000+meta*100+candidate
                    early = checkpoint(settings, early_fit, model_seed, stop=early_stop)
                    epoch = early['best_epoch']
                    if not 1 <= epoch <= cfg['max_epochs']:
                        raise ProtocolViolation('Native early stopping epoch outside original budget')
                    epochs[candidate, meta] = epoch
                    refit = checkpoint(settings, inner_fit, model_seed, epochs=int(epoch))
                    paths.extend([early['path'], refit['path']])
            calibration = result['fixed_candidate_calibration']
            scores = np.asarray([rmse_by_trait(y[fit], calibration[:, c]) for c in range(2)])
            chosen = int(scores.mean(1).argmin()); selected_epochs = max(1, int(np.median(epochs[chosen])))
            if (not np.array_equal(assignments, result['meta_folds'])
                    or not np.array_equal(epochs, result['inner_epochs'])
                    or not np.array_equal(scores, result['search_scores'])
                    or chosen != result['selected_candidate'] or selected_epochs != result['selected_epochs']
                    or not np.array_equal(result['calibration'], calibration[:, chosen])):
                raise ProtocolViolation('CPU optimizer/epoch/calibration selection differs from original inner CV')
            model = checkpoint(cfg['candidates'][chosen], fit, seed+90000+chosen, epochs=selected_epochs)
            replica = checkpoint(cfg['candidates'][chosen], fit, seed+90000+chosen+cfg['replicate_seed_offset'], epochs=selected_epochs)
            paths.extend([model['path'], replica['path']])
            if paths != result['fit_paths'] or model['path'] != result['model_path'] or replica['path'] != result['replicate_model_path']:
                raise ProtocolViolation('CPU fit/replicate paths do not match actual native records')
            checks.append({'component': name, 'context_file': str(path), 'context_sha256': file_hash(path),
                'original_train_authors': len(fit), 'heldout_authors': len(valid),
                'actual_native_fit_records_checked': len(paths), 'inner_folds': 3,
                'actual_selected_optimizer': chosen, 'actual_selected_epochs': selected_epochs,
                'train_only_early_stop_and_normalizers_verified': True,
                'original_candidate_and_replica_seed_rules_verified': True})
    public = [{k: v for k, v in record.items() if k != '_record'} for record in models.values()]
    return {'actual_contexts_verified': len(checks), 'actual_unique_CPU_checkpoints_verified': len(public),
        'actual_fit_record_references_verified': sum(c['actual_native_fit_records_checked'] for c in checks),
        'new_model_training_or_inference': 0, 'all_optimizer_epoch_mask_prior_normalizer_and_scope_checks_passed': True,
        'actual_context_checks': checks, 'actual_checkpoint_records': public,
        'source_sha256': file_hash(__file__)}
