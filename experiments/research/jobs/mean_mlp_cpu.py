"""Existing mean-MLP controls on CPU while the GPU generates questionnaires.

Delegate the model, normalization, early stopping, optimizer search and seed
replicate to the original semantic trainer. CPU FP32 is explicitly distinct
from its CUDA BF16 execution: no numerical-equivalence claim or cross-device
checkpoint/context alias is permitted. No ROME architecture is implemented.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from bigfive.mil import digest as native_digest
from experiments.autonomy.run import atomic, check_frozen
from experiments.research.features import statistical_pooling
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.jobs.verify_fusion import NoNewFits, verify_fixed_fusions
from experiments.research.native import FeatureBags, OriginalEnsemble, source_identity
from experiments.research.pipeline import Study, report_experiment
from experiments.research.protocol import ROOT, ProtocolViolation, digest, file_hash
from experiments.research.tabular import nested_outer
from experiments.research.verify import remaining, validate_dataset, verify_predictions


def native_fit_signature(trainer, kind, candidate, fit, seed, stop, epochs):
    """The unchanged native Trainer.fit envelope, including its CPU device."""
    return {'source': trainer.data.source, 'code': trainer.code, 'kind': kind,
        'candidate': candidate, 'protocol': trainer.protocol, 'fit': fit.tolist(),
        'stop': None if stop is None else stop.tolist(), 'epochs': epochs,
        'seed': int(seed), 'device': trainer.device,
        'training_labels_sha256': hashlib.sha256(trainer.y[fit].tobytes()).hexdigest(),
        'stopping_labels_sha256': None if stop is None else hashlib.sha256(trainer.y[stop].tobytes()).hexdigest()}


class MeanMLPCPU:
    def __init__(self, data, encoder, directory, budget=None):
        from experiments.semantic_mil.engine import load_protocol
        self.data = data; self.encoder = encoder; self.directory = Path(directory)
        self.budget = budget; self.protocol = load_protocol(); self.ntrain = 1288
        self.identity = digest({'data': data.source, 'encoder': encoder, 'architecture': 'mean_mlp',
            'protocol': self.protocol, 'adapter_source': source_identity(),
            'CPU_adapter_sha256': file_hash(__file__), 'device': 'cpu', 'execution_dtype': 'float32',
            'CUDA_context_or_checkpoint_alias': False})

    def predict(self, targets, valid, seed):
        from experiments.semantic_mil.engine import Trainer, semantic_fold, configure
        targets.assert_predict(valid)
        configure('cpu', seed)
        y = np.full((self.ntrain, 5), np.nan); y[targets.ids] = targets.values
        budget = self.budget

        class ScopedTrainer(Trainer):
            def fit(self, kind, candidate, fit, model_seed, *, stop=None, epochs=None):
                fit = np.asarray(fit, dtype=np.int64)
                stop = None if stop is None else np.asarray(stop, dtype=np.int64)
                if not set(map(int, fit)) <= set(targets.ids) or (stop is not None and not set(map(int, stop)) <= set(targets.ids)):
                    raise ProtocolViolation('Mean MLP requested excluded training/stopping labels')
                if kind != 'mean_mlp' or self.device != 'cpu':
                    raise ProtocolViolation('CPU mean-MLP adapter requested another architecture/device')
                signature = native_fit_signature(self, kind, candidate, fit, model_seed, stop, epochs)
                path = self.output / 'fits' / native_digest(signature) / 'complete.pt'
                if budget is not None and not path.exists():
                    budget.charge(fits=1)
                record = super().fit(kind, candidate, fit, model_seed, stop=stop, epochs=epochs)
                if (record['signature'] != signature or not np.array_equal(record['fit_indices'], fit)
                        or record['normalizer']['fit_indices'] != fit.tolist()
                        or not np.array_equal(record['training_label_mask'], np.isfinite(self.y[fit]))):
                    raise ProtocolViolation('Reused native CPU fit/normalizer/target mask is incompatible')
                return record

        trainer = ScopedTrainer(self.data, y, self.directory, self.protocol, 'cpu')
        # Bind the adapter to individual checkpoints too, so a later adapter
        # revision cannot reuse fits merely because native code/device match.
        trainer.code = native_digest({'native_code': trainer.code,
            'CPU_adapter_sha256': file_hash(__file__), 'device': 'cpu', 'dtype': 'float32'})
        # Native semantic_fold's signature does not include device. Its context
        # directory therefore MUST bind this CPU-only procedure identity.
        key = digest({**targets.audit(), 'valid': list(map(int, valid)), 'seed': int(seed), 'procedure': self.identity})
        with budget.measured('cpu') if budget else nullcontext():
            record = semantic_fold(trainer, 'mean_mlp', targets.ids, np.asarray(valid), seed,
                                   self.directory / 'contexts' / key, anchors=())
        if torch.cuda.is_initialized():
            raise ProtocolViolation('CPU mean MLP initialized CUDA')
        return {'predictions': record['predictions'], 'selected': record['selected_candidate'],
            'inner_scores': record['search_scores'].tolist(), 'fit_audit': targets.audit(),
            'fixed_candidate_calibration': record['fixed_candidate_calibration'], 'meta_folds': record['meta_folds'],
            'model_path': record['model_path'], 'selected_epochs': record['selected_epochs'],
            'inner_epochs': record['inner_epochs'].tolist(), 'replica_predictions': record['replica_predictions'],
            'replicate_model_path': record['replicate_model_path'], 'actual_device': 'cpu', 'dtype': 'float32'}


def build_components(study, family, private, budget):
    if family == 'semantic':
        encoders = ('big5_mpnet', 'mpnet', 'luar', 'qwen3')
        return {name + '-mean_mlp': MeanMLPCPU(study.bag(name), name, private / name, budget) for name in encoders}
    if family == 'pooling':
        bag = study.bag('luar'); blocks = statistical_pooling(bag.means, bag.seconds, bag.counts)
        return {name + '-mlp': MeanMLPCPU(FeatureBags(blocks[name], bag.counts == 0, source_identity()),
                    'pooled-luar-' + name, private / name, budget) for name in ('S0', 'S1', 'S2', 'S3')}
    raise ProtocolViolation('Unknown preregistered mean-MLP family')


def run(output, family):
    check_frozen(json.loads((output / 'manifest.json').read_text())); remaining(output.parent)
    atomic(output / 'usage_before_MLP.json', json.loads((output.parent / 'usage.json').read_text()))
    study = Study(output); study.current = 'P05' if family == 'semantic' else 'P06'
    private = study.study / ('numerical_' + family + '_mean_mlp_cpu_v6')
    source = study.cache / 'historical_base'; target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    base = OriginalEnsemble(target, study.budget); components = build_components(study, family, private, study.budget)
    suite = {'base': base, **components}
    for name, component in components.items():
        for mode in ('global', 'trait'):
            suite['base+' + name + '-' + mode] = FixedFusion(base, component, private / 'fusions' / name, mode)
    proof = {'complete': False, 'family': family, 'scope': 'original_mean_MLP_CPU_controls_not_full_hybrid_or_ROME',
        'outer_folds': 5, 'inner_folds': 3, 'optimizer_candidates_per_component': 2,
        'original_semantic_model_and_semantic_fold_used': True,
        'normalization': 'original train-only author-balanced post component moments',
        'execution_device': 'cpu', 'execution_precision': 'float32',
        'CPU_CUDA_numerical_equivalence_claimed': False, 'CUDA_checkpoint_or_context_aliasing': False,
        'teacher_or_MBTI_features_used': False, 'post_embeddings_regenerated': False,
        'test_labels_used': False, 'external_scores_used_for_selection': False,
        'negative_results_retained': True, 'individual_and_complementarity_complete': False,
        'component_identities': {name: p.identity for name, p in components.items()},
        'component_data_sources': {name: p.data.source for name, p in components.items()},
        'source_sha256': file_hash(__file__), 'experiments': {}}
    for name, procedure in suite.items():
        path = output / 'experiments' / name
        if not (path / 'fit_receipts.json').exists():
            nested_outer(procedure, study.data['y'], study.data['folds'], path)
        report = report_experiment(study, 'independent-' + family + '-mean-MLP-CPU', name, path)
        proof['experiments'][name] = {'directory': str(path.relative_to(output)), 'metrics': report['metrics'],
            'predictions_sha256': report['predictions_sha256'], 'fit_receipts_sha256': report['fit_receipts_sha256']}
        atomic(output / 'partial.json', proof)
    proof.update(complete=True, individual_and_complementarity_complete=True)
    atomic(output / 'mean_mlp.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'mean_mlp.json').read_text()); family = proof['family']
    study = Study(output); study.current = 'P05' if family == 'semantic' else 'P06'
    private = study.study / ('numerical_' + family + '_mean_mlp_cpu_v6')
    components = build_components(study, family, private, NoNewFits())
    expected = {'base'} | set(components) | {'base+' + n + '-' + mode for n in components for mode in ('global', 'trait')}
    if (not proof['complete'] or set(proof['experiments']) != expected
            or proof['source_sha256'] != file_hash(__file__) or proof['external_scores_used_for_selection']):
        raise ProtocolViolation('Mean-MLP procedures incomplete or changed')
    if proof['component_identities'] != {n: p.identity for n, p in components.items()} or proof['component_data_sources'] != {n: p.data.source for n, p in components.items()}:
        raise ProtocolViolation('Mean-MLP data/context identities changed')
    data = validate_dataset()
    for rec in proof['experiments'].values():
        path = output / rec['directory']
        if file_hash(path / 'sealed_predictions.npy') != rec['predictions_sha256'] or file_hash(path / 'fit_receipts.json') != rec['fit_receipts_sha256']:
            raise ProtocolViolation('Mean-MLP prediction or fitting provenance changed')
        verify_predictions(np.load(path / 'sealed_predictions.npy'),
                           json.loads((path / 'fit_receipts.json').read_text()), data['y'], data['folds'])
    base = OriginalEnsemble(private / 'historical_base', NoNewFits())
    with study.budget.measured('cpu'):
        proof['actual_fusion_verification'] = verify_fixed_fusions(study, base, components, private, output, proof['experiments'])
    before = json.loads((output / 'usage_before_MLP.json').read_text()); after = json.loads((output.parent / 'usage.json').read_text())
    if before['created'] != after['created'] or before['limits'] != after['limits']:
        raise ProtocolViolation('Mean-MLP original cumulative ledger reset or limits changed')
    atomic(output / 'usage_after_MLP.json', after)
    proof['actual_resource_ledger'] = {'before_sha256': file_hash(output / 'usage_before_MLP.json'),
        'after_sha256': file_hash(output / 'usage_after_MLP.json'), 'actual_shared_global_spending': after['spent'],
        'actual_phase_spending': after['phase_spent'][study.current], 'shared_with_other_jobs_not_isolated_cost': True,
        'zero_new_fits_applies_only_to_verifier': True}
    if torch.cuda.is_initialized():
        raise ProtocolViolation('CPU mean-MLP verification initialized CUDA')
    proof['actual_verification_summary'] = {'actual_procedures_verified': len(expected),
        'actual_original_outer_predictions_and_masks_checked': 5 * len(expected), 'inner_folds': 3,
        'actual_observed_targets': int(np.isfinite(data['y']).sum()),
        'actual_outer_fusions_verified': proof['actual_fusion_verification']['actual_outer_fusions_verified'],
        'actual_complete_branch_crossfits_verified': proof['actual_fusion_verification']['actual_complete_branch_crossfits_verified'],
        'normalizers_and_early_stopping_scoped_to_native_train_only': True,
        'no_new_regressor_fits_during_verifier': True, 'CPU_device_and_source_bound_in_fit_and_context_caches': True,
        'cuda_initialized': False, 'all_individuals_and_complements_retained': True}
    remaining(output.parent); atomic(output / 'mean_mlp.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--family', choices=['semantic', 'pooling'])
    args = parser.parse_args()
    if args.action == 'run' and args.family is None:
        parser.error('--family is required for run')
    value = run(args.output.resolve(), args.family) if args.action == 'run' else verify(args.output.resolve())
    print(json.dumps({'complete': value['complete'], 'procedures': len(value['experiments']), 'family': value['family']}))
