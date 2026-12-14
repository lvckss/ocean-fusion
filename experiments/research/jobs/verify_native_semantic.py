"""Reconstruct all actual native semantic contexts and fit signatures without fitting."""
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split

from bigfive.models import rmse_by_trait
from experiments.research.jobs.mean_mlp_cpu import native_fit_signature
from experiments.research.jobs.native_semantic import validate_native_record
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.protocol import Targets, ProtocolViolation, file_hash


def audit_components(components, y):
    contexts = []; models = {}
    for name, component in components.items():
        cfg = component.protocol; kind = component.architecture
        for path in sorted((component.directory / 'contexts').glob('*/result.pt')):
            record = torch.load(path, map_location='cpu', weights_only=False)
            sig = record['signature']; fit = np.asarray(sig['fit']); valid = np.asarray(sig['valid']); seed = sig['seed']
            targets = Targets(fit, y[fit]); targets.assert_predict(valid)
            trainer = component.trainer(targets, fit_budget=NoNewFits())
            if (path.parent != component.context(targets, valid, seed) or not record['complete']
                    or sig['kind'] != kind or sig['source'] != component.data.source
                    or sig['code'] != trainer.code or sig['protocol'] != cfg or sig['anchors']):
                raise ProtocolViolation('Original semantic context, source, device namespace or anchors differ')
            import hashlib
            if sig['training_labels_sha256'] != hashlib.sha256(targets.values.tobytes()).hexdigest():
                raise ProtocolViolation('Original context target/mask values changed')
            actual_paths = []

            def checkpoint(settings, rows, model_seed, stop=None, epochs=None):
                fitted = trainer.fit(kind, settings, rows, model_seed, stop=stop, epochs=epochs)
                signature = native_fit_signature(trainer, kind, settings, rows, model_seed, stop, epochs)
                validate_native_record(trainer, fitted, signature)
                actual_paths.append(fitted['path'])
                p = Path(fitted['path'])
                models[str(p)] = dict(path=str(p), sha256=file_hash(p), device=component.device,
                    original_fit_authors=len(rows), original_stop_authors=0 if stop is None else len(stop),
                    native_training_seconds_including_historical_reuse_not_new_cost=fitted['training_seconds'],
                    actual_normalizer_mask_prior_source_and_scope_verified=True)
                return fitted

            epochs = np.zeros((len(cfg['candidates']), 3), dtype=int)
            assignment = np.full(len(fit), -1, dtype=int)
            for meta, (inside, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(fit)):
                inner = fit[inside]; assignment[heldout] = meta
                ef, es = train_test_split(inner, test_size=cfg['early_stop_fraction'], random_state=seed+1000+meta)
                for c, settings in enumerate(cfg['candidates']):
                    model_seed = seed+10000+meta*100+c
                    early = checkpoint(settings, ef, model_seed, stop=es)
                    epochs[c, meta] = early['best_epoch']
                    checkpoint(settings, inner, model_seed, epochs=int(early['best_epoch']))
            cal = record['fixed_candidate_calibration']
            scores = np.asarray([rmse_by_trait(targets.values, cal[:, c]) for c in range(len(cfg['candidates']))])
            chosen = int(scores.mean(1).argmin()); selected_epochs = max(1, int(np.median(epochs[chosen])))
            np.testing.assert_array_equal(assignment, record['meta_folds'])
            np.testing.assert_array_equal(epochs, record['inner_epochs'])
            np.testing.assert_array_equal(scores, record['search_scores'])
            np.testing.assert_array_equal(record['calibration'], cal[:, chosen])
            if chosen != record['selected_candidate'] or selected_epochs != record['selected_epochs']:
                raise ProtocolViolation('Native semantic optimizer or epochs not selected from inner CV')
            for offset, key in ((0,'model_path'), (cfg['replicate_seed_offset'],'replicate_model_path')):
                model = checkpoint(cfg['candidates'][chosen], fit, seed+90000+chosen+offset, epochs=selected_epochs)
                if model['path'] != record[key]:
                    raise ProtocolViolation('Native refit/replica does not match chosen configuration/epochs')
            if actual_paths != record['fit_paths']:
                raise ProtocolViolation('Native semantic actual fit provenance differs')
            contexts.append(dict(component=name, file=str(path), sha256=file_hash(path),
                checkpoint_references=len(actual_paths), actual_train_stop_and_selection_verified=True,
                actual_device=component.device, actual_empty_anchor_context=True))
    return dict(actual_contexts_verified=len(contexts), actual_unique_checkpoints_verified=len(models),
        actual_checkpoint_references_verified=sum(c['checkpoint_references'] for c in contexts),
        new_training_or_inference_in_this_audit=0, contexts=contexts, models=list(models.values()),
        source_sha256=file_hash(__file__))
