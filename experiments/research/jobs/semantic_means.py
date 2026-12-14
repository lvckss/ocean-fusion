"""Existing four mean-Ridge controls and fixed ensemble complements, CPU only.

Delegate the complete inner selection to the existing semantic trainer. Its
mean-Ridge operations already run on NumPy/SciPy CPU; preserve its original
author-balanced post-moment normalization, rather than substitute scaling of
author means. Neural architectures and full P05 integration remain separate.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.native import OriginalEnsemble, SemanticProcedure
from experiments.research.pipeline import Study, report_experiment
from experiments.research.protocol import ProtocolViolation, digest, file_hash
from experiments.research.tabular import nested_outer
from experiments.research.verify import remaining, validate_dataset, verify_predictions


class MeanRidgeCPU(SemanticProcedure):
    """Same semantic_fold and ridge estimators, actual CPU resource accounting."""
    def __init__(self, data, encoder, directory, budget=None):
        super().__init__(data, encoder, 'mean_ridge', directory, budget)
        self.identity = digest({'original_procedure': self.identity,
            'execution': 'mean-ridge-CPU-identical-numerics', 'adapter_source': file_hash(__file__)})

    def predict(self, targets, valid, seed):
        from contextlib import nullcontext
        from experiments.semantic_mil.engine import Trainer, semantic_fold
        targets.assert_predict(valid)
        y = np.full((self.ntrain, 5), np.nan); y[targets.ids] = targets.values
        budget = self.budget

        class ScopedTrainer(Trainer):
            def ridge_grid(self, fit, heldout, alphas):
                if not set(map(int, fit)) <= set(targets.ids):
                    raise ProtocolViolation('Mean Ridge requested excluded labels')
                if budget:
                    budget.charge(fits=len(alphas))
                return super().ridge_grid(fit, heldout, alphas)

            def ridge_refit(self, fit, heldout, alphas):
                if not set(map(int, fit)) <= set(targets.ids):
                    raise ProtocolViolation('Mean Ridge refit requested excluded labels')
                from bigfive.mil import digest as native_digest
                expected = {'source': self.data.source, 'code': self.code, 'fit': fit.tolist(),
                    'alphas': alphas.tolist(), 'y': hashlib.sha256(self.y[fit].tobytes()).hexdigest()}
                if budget and not (self.output / 'ridge' / (native_digest(expected) + '.pt')).exists():
                    budget.charge(fits=1)
                record, prediction, seconds = super().ridge_refit(fit, heldout, alphas)
                if record['signature'] != expected or not np.array_equal(record['fit_indices'], fit):
                    raise ProtocolViolation('Reused native Ridge fit signature changed')
                if record['normalizer']['fit_indices'] != fit.tolist():
                    raise ProtocolViolation('Reused native normalizer fit scope changed')
                return record, prediction, seconds

        trainer = ScopedTrainer(self.data, y, self.directory, self.protocol, 'cpu')
        key = digest({**targets.audit(), 'valid': list(map(int, valid)), 'seed': int(seed), 'procedure': self.identity})
        with budget.measured('cpu') if budget else nullcontext():
            record = semantic_fold(trainer, 'mean_ridge', targets.ids, np.asarray(valid), seed,
                self.directory / 'contexts' / key, anchors=())
        if torch.cuda.is_initialized():
            raise ProtocolViolation('CPU-only mean Ridge unexpectedly initialized CUDA')
        return {'predictions': record['predictions'], 'selected': record['selected_candidate'],
            'inner_scores': record['search_scores'].tolist(), 'fit_audit': targets.audit(),
            'fixed_candidate_calibration': record['fixed_candidate_calibration'],
            'meta_folds': record['meta_folds'], 'model_path': record['model_path']}


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text())); remaining(output.parent)
    study = Study(output); study.current = 'P05'
    private = study.study / 'numerical_semantic_mean_ridge_cpu_v5'
    source = study.cache / 'historical_base'; target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    base = OriginalEnsemble(target, study.budget)
    encoders = ('big5_mpnet', 'mpnet', 'luar', 'qwen3')
    components = {name + '-mean_ridge': MeanRidgeCPU(study.bag(name), name,
        private / name, study.budget) for name in encoders}
    suite = {'base': base, **components}
    for name, component in components.items():
        for mode in ('global', 'trait'):
            suite['base+' + name + '-' + mode] = FixedFusion(
                base, component, private / 'fusions' / name, mode)
    proof = {'complete': False, 'scope': 'four_native_mean_ridge_controls_not_neural_or_full_P05',
        'outer_folds': 5, 'inner_folds': 3, 'test_labels_used': False,
        'external_scores_used_for_selection': False, 'negative_results_retained': True,
        'encoder_sources': {name: study.bag(name).source for name in encoders},
        'normalization': 'original train-only author-balanced post component moments',
        'same_existing_semantic_fold_and_ridge_grid': True, 'actual_device': 'cpu',
        'post_embeddings_regenerated': False, 'new_neural_architecture': False,
        'individual_and_complementarity_complete': False, 'experiments': {}}
    for name, procedure in suite.items():
        directory = output / 'experiments' / name
        if not (directory / 'fit_receipts.json').exists():
            nested_outer(procedure, study.data['y'], study.data['folds'], directory)
        score = report_experiment(study, 'independent-semantic-means', name, directory)
        proof['experiments'][name] = {'directory': str(directory.relative_to(output)),
            'metrics': score['metrics'], 'predictions_sha256': score['predictions_sha256'],
            'fit_receipts_sha256': score['fit_receipts_sha256']}
        atomic(output / 'partial.json', proof)
    proof.update(complete=True, individual_and_complementarity_complete=True)
    atomic(output / 'semantic_means.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'semantic_means.json').read_text()); data = validate_dataset()
    names = {name + '-mean_ridge' for name in ('big5_mpnet', 'mpnet', 'luar', 'qwen3')}
    expected = {'base'} | names | {'base+' + n + '-' + m for n in names for m in ('global', 'trait')}
    if not proof['complete'] or set(proof['experiments']) != expected or proof['external_scores_used_for_selection']:
        raise ProtocolViolation('Native semantic mean Ridge contrasts incomplete or externally selected')
    study = Study(output)
    if any(study.bag(name).source != source for name, source in proof['encoder_sources'].items()):
        raise ProtocolViolation('Native encoder moments changed')
    for record in proof['experiments'].values():
        folder = output / record['directory']
        if file_hash(folder / 'sealed_predictions.npy') != record['predictions_sha256'] or file_hash(folder / 'fit_receipts.json') != record['fit_receipts_sha256']:
            raise ProtocolViolation('Native mean Ridge predictions/receipts changed')
        verify_predictions(np.load(folder / 'sealed_predictions.npy'),
            json.loads((folder / 'fit_receipts.json').read_text()), data['y'], data['folds'])
    if torch.cuda.is_initialized():
        raise ProtocolViolation('CPU-only verification unexpectedly initialized CUDA')
    remaining(output.parent)
    proof['actual_verification_summary'] = {'procedures_verified': len(expected),
        'all_13_required_cases_present': True, 'all_prediction_and_receipt_hashes_matched': True,
        'original_fold_mask_and_target_hashes_verified': True, 'four_encoder_moment_sources_verified': True,
        'outer_folds': 5, 'inner_folds': 3, 'observed_targets': int(np.isfinite(data['y']).sum()),
        'cuda_initialized': False, 'test_labels_used': False, 'external_scores_used_for_selection': False,
        'verifier_source_sha256': file_hash(__file__)}
    atomic(output / 'semantic_means.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = (run if args.action == 'run' else verify)(args.output.resolve())
    print(json.dumps({k: result[k] for k in ('complete', 'scope', 'individual_and_complementarity_complete')}))
