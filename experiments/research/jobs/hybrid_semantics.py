"""Full P05 Study extension: original models, joint inner architecture search.

This changes the architecture-selection procedure prospectively. It preserves
the original full phase suite and complete branch crossfitting for fusion. The
native training engine and existing supervisor are unchanged.
"""
from contextlib import nullcontext
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import joblib
import numpy as np
import torch
from sklearn.model_selection import KFold

from bigfive.mil import fit_normalizer
from bigfive.models import rmse_by_trait
from experiments.research import pipeline
from experiments.research.composition import marginal_suite
from experiments.research.jobs.encoder_joint import JointEncoderSearch
from experiments.research.jobs.cached_core import prerequisite, quality
from experiments.research.jobs.evidence_reuse import ReusedEvidenceStudy
from experiments.research.jobs.native_semantic import NativeSemantic
from experiments.research.jobs.semantic_means import MeanRidgeCPU
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.autonomy.run import atomic, check_frozen
from experiments.research.protocol import (ProtocolViolation, array_hash, digest,
    file_hash)
from experiments.semantic_mil.engine import Trainer, load_protocol, semantic_fold
from bigfive.mil import digest as native_digest


class HybridMeanRidge:
    """Original CPU ridge usable in the same process as GPU neural branches.

No CPU/GPU neural alias: mean ridge itself uses NumPy/SciPy in the unchanged
engine. Existing mean-ridge contexts are read only after their exact native
signature is checked. New scopes get their own three-fold search.
"""
    def __init__(self, data, encoder, directory, budget=None, *, protocol=None,
                 legacy_directory=None, legacy_identity=None):
        self.data, self.encoder, self.directory = data, encoder, Path(directory)
        self.architecture = 'mean_ridge'; self.budget = budget
        self.protocol = load_protocol() if protocol is None else protocol
        self.legacy_directory = None if legacy_directory is None else Path(legacy_directory)
        self.legacy_identity = legacy_identity
        self.identity = digest(dict(kind='original_mean_ridge_in_full_hybrid_v1',
            data=data.source, means=array_hash(data.means), seconds=array_hash(data.seconds),
            counts=array_hash(data.counts), encoder=encoder, protocol=self.protocol,
            source_sha256=file_hash(__file__), native_engine_sha256=file_hash(pipeline.ROOT/'experiments/semantic_mil/engine.py'),
            numerical_device='cpu', normalization='original_author_balanced_post_moments', anchors=[]))

    def trainer(self, targets):
        y = np.full((1288, 5), np.nan); y[targets.ids] = targets.values
        allowed = set(map(int, targets.ids)); budget = self.budget

        class ScopedRidge(Trainer):
            def ridge_grid(self, fit, valid, alphas):
                if (not set(map(int, fit)) <= allowed or not set(map(int, valid)) <= allowed
                        or np.intersect1d(fit, valid).size):
                    raise ProtocolViolation('Mean-ridge inner fit/validation escapes training scope')
                if budget is not None: budget.charge(fits=len(alphas))
                return super().ridge_grid(fit, valid, alphas)

            def ridge_refit(self, fit, valid, alphas):
                if not np.array_equal(fit, targets.ids):
                    raise ProtocolViolation('Mean-ridge final refit has a different training scope')
                targets.assert_predict(valid)
                signature = dict(source=self.data.source, code=self.code, fit=fit.tolist(),
                    alphas=alphas.tolist(), y=hashlib.sha256(self.y[fit].tobytes()).hexdigest())
                path = self.output/'ridge'/(native_digest(signature)+'.pt')
                if budget is not None and not path.exists(): budget.charge(fits=1)
                result, prediction, seconds = super().ridge_refit(fit, valid, alphas)
                validate_ridge_model(self, result, signature)
                return result, prediction, seconds

        return ScopedRidge(self.data, y, self.directory, self.protocol, 'cpu')

    def context(self, targets, valid, seed, *, legacy=False):
        identity = self.legacy_identity if legacy else self.identity
        directory = self.legacy_directory if legacy else self.directory
        if directory is None or identity is None: return None
        return directory/'contexts'/digest(dict(**targets.audit(),
            valid=list(map(int, valid)), seed=int(seed), procedure=identity))

    def predict(self, targets, valid, seed):
        valid = np.asarray(valid, dtype=np.int64); targets.assert_predict(valid)
        trainer = self.trainer(targets)
        own = self.context(targets, valid, seed)
        archive = self.context(targets, valid, seed, legacy=True)
        directory = own
        if not (own/'result.pt').exists() and archive is not None and (archive/'result.pt').exists():
            directory = archive
        with self.budget.measured('cpu') if self.budget else nullcontext():
            record = semantic_fold(trainer, 'mean_ridge', targets.ids, valid, seed, directory, anchors=())
            expected = dict(source=self.data.source, code=trainer.code, protocol=self.protocol,
                kind='mean_ridge', fit=targets.ids.tolist(), valid=valid.tolist(), anchors=[],
                seed=int(seed), training_labels_sha256=hashlib.sha256(targets.values.tobytes()).hexdigest())
            if not record['complete'] or record['signature'] != expected:
                raise ProtocolViolation('Mean-ridge context is not the exact original native procedure')
            assignment = np.full(len(targets.ids), -1, dtype=int)
            for fold, (_, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(targets.ids)):
                assignment[heldout] = fold
            scores = np.asarray([rmse_by_trait(targets.values, record['fixed_candidate_calibration'][:, j])
                                 for j in range(len(self.protocol['ridge_alphas']))])
            chosen = scores.argmin(0)
            if (not np.array_equal(record['meta_folds'], assignment)
                    or not np.array_equal(record['search_scores'], scores)
                    or not np.array_equal(record['selected_candidate'], chosen)
                    or record['alphas'] != np.asarray(self.protocol['ridge_alphas'])[chosen].tolist()):
                raise ProtocolViolation('Reused mean-ridge calibration/inner selection changed')
            model = torch.load(record['model_path'], map_location='cpu', weights_only=False)
            signature = dict(source=self.data.source, code=trainer.code, fit=targets.ids.tolist(),
                alphas=record['alphas'], y=expected['training_labels_sha256'])
            validate_ridge_model(trainer, model, signature)
        return dict(predictions=record['predictions'], selected=record['selected_candidate'],
            inner_scores=record['search_scores'].tolist(), fit_audit=targets.audit(),
            fixed_candidate_calibration=record['fixed_candidate_calibration'], meta_folds=record['meta_folds'],
            model_path=record['model_path'], actual_native_context=str(directory/'result.pt'),
            actual_native_context_sha256=file_hash(directory/'result.pt'),
            legacy_context_reused_read_only=directory != own)


def validate_ridge_model(trainer, record, signature):
    fit = np.asarray(signature['fit'], dtype=np.int64)
    if record['signature'] != signature or not record['complete']:
        raise ProtocolViolation('Mean-ridge weights refer to different source/labels/alphas')
    np.testing.assert_array_equal(record['fit_indices'], fit)
    np.testing.assert_array_equal(record['prior'], np.nanmean(trainer.y[fit], axis=0))
    expected = fit_normalizer(trainer.data, fit)
    for key in ('center', 'scale', 'fit_indices'):
        np.testing.assert_array_equal(record['normalizer'][key], expected[key])
    if not all(np.isfinite(record['model'][key]).all() for key in ('coef', 'intercept')):
        raise ProtocolViolation('Mean-ridge model contains nonfinite coefficients')


class HybridStudy(ReusedEvidenceStudy):
    """Keep the original P05 suite and forward pool; replace only its search."""
    def build(self, phase):
        if phase != 'P05' or phase in self.branches:
            return super().build(phase)
        base = self.build('P04')[1]; components = {}; encoders = {}
        for encoder in ('big5_mpnet', 'mpnet', 'luar', 'qwen3'):
            data = self.bag(encoder)
            legacy = MeanRidgeCPU(data, encoder,
                self.study/'numerical_semantic_mean_ridge_cpu_v5'/encoder)
            procedures = {'mean_ridge': HybridMeanRidge(data, encoder,
                self.study/'numerical_hybrid_semantics_v7'/encoder/'mean_ridge', self.budget,
                legacy_directory=legacy.directory, legacy_identity=legacy.identity)}
            procedures.update({kind: NativeSemantic(data, encoder, kind,
                self.study/'numerical_semantic_attention_v6'/(encoder+'__'+kind), self.budget)
                for kind in ('mean_mlp', 'shared', 'htsa')})
            components.update({encoder+'-'+kind: p for kind, p in procedures.items()})
            encoders[encoder] = JointEncoderSearch(list(procedures.values()),
                self.study/'numerical_hybrid_semantics_v7'/encoder/'architecture')
        suite, selector = self.finish_build(phase, base, encoders)
        suite.update(marginal_suite(base, components, self.cache/'P05-v7/architecture-marginals', joint=False))
        suite['H0'] = self.original(); suite['H1'] = base
        suite['reference-shared'] = pipeline.StackProcedure(self.original(), components['luar-shared'],
                                                           self.cache/'P05-v7/reference')
        suite['H2'] = suite['joint']; suite['phase-selector'] = selector
        self.branches[phase] = (suite, selector)
        self.hybrid_semantic_components, self.hybrid_encoder_searches = components, encoders
        return suite, selector


def audit_joint_searches(searches, y):
    """Reconstruct actual selections from each branch's original inner records."""
    from experiments.research.protocol import Targets
    checks = []
    for name, search in searches.items():
        for path in sorted(Path(search.cache).glob('*.joblib')):
            payload = joblib.load(path); record = payload['result']
            fit = np.asarray(record['fit_audit']['fit_ids'], dtype=np.int64)
            if np.any(fit < 0) or np.any(fit >= 1288):
                raise ProtocolViolation('Architecture search used non-training target IDs')
            targets = Targets(fit, y[fit])
            valid = np.asarray(record['architecture_validation_ids'], dtype=np.int64)
            seed = record['architecture_seed']; targets.assert_predict(valid)
            expected = digest(dict(procedure=search.identity, **targets.audit(),
                valid=valid.tolist(), seed=int(seed)))
            if (path.stem != expected or payload['signature'] != expected
                    or record['architecture_procedure_identity'] != search.identity
                    or record['fit_audit'] != targets.audit()):
                raise ProtocolViolation('Architecture cache key/source/targets differ')
            assignment = np.full(len(fit), -1, dtype=int)
            for fold, (_, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(fit)):
                assignment[heldout] = fold
            scores = []; predictions = []
            for branch, provenance in zip(search.procedures, record['architecture_calibration_provenance'], strict=True):
                previous = branch.budget; branch.budget = NoNewFits()
                try: result = branch.predict(targets, valid, seed)
                finally: branch.budget = previous
                cal = result['fixed_candidate_calibration']
                if (result['fit_audit'] != targets.audit() or not np.array_equal(result['meta_folds'], assignment)
                        or provenance['procedure'] != branch.identity
                        or provenance['fixed_calibration_sha256'] != array_hash(cal)
                        or provenance['fixed_candidates'] != cal.shape[1]):
                    raise ProtocolViolation('Architecture provenance differs from original inner calibrations')
                losses = np.asarray([rmse_by_trait(targets.values, cal[:, j]) for j in range(cal.shape[1])])
                chosen = losses.argmin(0) if branch.architecture == 'mean_ridge' else int(losses.mean(1).argmin())
                if not np.array_equal(result['selected'], chosen) or not np.array_equal(provenance['selected'], chosen):
                    raise ProtocolViolation('Architecture branch changed its inner hyperparameter selection')
                selected = (cal[np.arange(len(fit))[:, None], chosen[None, :], np.arange(5)[None, :]]
                            if np.ndim(chosen) else cal[:, chosen])
                if provenance['selected_calibration_sha256'] != array_hash(selected):
                    raise ProtocolViolation('Architecture selected calibration changed')
                scores.append(float(rmse_by_trait(targets.values, selected).mean()))
                predictions.append(result['predictions'])
            chosen = int(np.argmin(scores))
            if (record['architecture_selected'] != chosen
                    or not np.array_equal(record['architecture_inner_scores'], scores)
                    or not np.array_equal(record['predictions'], predictions[chosen])):
                raise ProtocolViolation('Architecture winner or its heldout predictions were changed')
            checks.append(dict(encoder=name, file=str(path), sha256=file_hash(path),
                fit_authors=len(fit), validation_authors=len(valid), original_inner_folds=3,
                full_selected_branches_checked=len(search.procedures), no_new_fits=True))
    if not checks:
        raise ProtocolViolation('No actual full-hybrid architecture selections to verify')
    return dict(actual_architecture_contexts_verified=len(checks), checks=checks,
        actual_branch_calibrations_verified=sum(c['full_selected_branches_checked'] for c in checks),
        external_or_test_labels_used=False, new_fits_in_this_audit=0)


def execute(output, phase, action):
    """Finite scientific command delegated to the unchanged supervisor/pipeline."""
    check_frozen(json.loads((output/'manifest.json').read_text()))
    previous = pipeline.Study, pipeline.prerequisite, pipeline.accepted_phase_quality
    pipeline.Study, pipeline.prerequisite, pipeline.accepted_phase_quality = HybridStudy, prerequisite, quality
    try:
        if action == 'run':
            test_proof = None
            if phase == 'P05':
                study = HybridStudy(output); study.current = phase
                with study.budget.measured('cpu'):
                    result = subprocess.run([sys.executable, '-m', 'unittest',
                        'experiments.research.diagnostics.test_encoder_joint',
                        'experiments.research.diagnostics.test_hybrid_semantics', '-v'],
                        cwd=pipeline.ROOT, capture_output=True, text=True, timeout=300)
                path = output/'actual_hybrid_semantic_tests.log'; path.write_text(result.stdout+result.stderr)
                count = re.search(r'Ran (\d+) tests? in', result.stderr)
                if result.returncode or not count or int(count[1]) != 4 or 'skipped=' in result.stderr:
                    raise ProtocolViolation('Actual hybrid selection/reuse integration tests failed')
                test_proof = dict(log=path.name, log_sha256=file_hash(path),
                    actual_tests_executed=int(count[1]), failures=0, errors=0, skipped=0,
                    synthetic_only=True, predictive_scientific_evidence=False)
            proof = pipeline.run_phase(output, phase)
            proof['hybrid_semantic_procedure_v7'] = dict(source_sha256=file_hash(__file__),
                search_source_sha256=file_hash(Path(__file__).with_name('encoder_joint.py')),
                original_model_and_engine_unchanged=True, original_full_phase_suite_preserved=True,
                architecture_and_hyperparameters_joint_original_inner_search=True,
                complete_fusion_branch_crossfit_still_required=True,
                historical_extra_architecture_selection_layer_numerically_equivalent=False,
                outer_scores_used_for_selection=False, prospective_variant_exploratory=True,
                post_embeddings_regenerated=False, tests=test_proof)
            atomic(output/'phases'/phase/'receipt.json', proof)
            return proof
        proof = json.loads((output/'phases'/phase/'receipt.json').read_text())
        if (proof['hybrid_semantic_procedure_v7']['source_sha256'] != file_hash(__file__)
                or proof['hybrid_semantic_procedure_v7']['search_source_sha256'] != file_hash(Path(__file__).with_name('encoder_joint.py'))):
            raise ProtocolViolation('Full hybrid semantic procedure changed after fitting')
        result = pipeline.verify_phase(output, phase)
        if phase == 'P05':
            study = HybridStudy(output); study.current = phase; study.build(phase)
            with study.budget.measured('cuda'):
                actual = audit_joint_searches(study.hybrid_encoder_searches, study.data['y'])
            atomic(output/'phases'/phase/'actual_architecture_selection_checks.json', actual)
            proof['hybrid_semantic_procedure_v7']['actual_selection_verification'] = dict(
                actual_architecture_contexts_verified=actual['actual_architecture_contexts_verified'],
                actual_branch_calibrations_verified=actual['actual_branch_calibrations_verified'],
                new_fits=0, sha256=file_hash(output/'phases'/phase/'actual_architecture_selection_checks.json'))
            atomic(output/'phases'/phase/'receipt.json', proof)
        return result
    finally:
        pipeline.Study, pipeline.prerequisite, pipeline.accepted_phase_quality = previous


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--phase', choices=pipeline.ORDER[5:], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    value = execute(args.output.resolve(), args.phase, args.action)
    print(json.dumps(dict(phase=args.phase, action=args.action, complete=value.get('complete', value.get('verified')))))
