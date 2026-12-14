"""BFI-2-first real nested Ridge/CatBoost comparison, before any ROME code.

This is an exploratory predictive comparison of synthetic responses. It is
neither a psychometric validation nor completion of all three inventories.
Only the existing supervisor schedules this scientific job.
"""
import argparse
import fcntl
import hashlib
import inspect
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.protocol import (ROOT, SPEC, ProtocolViolation,
    DependencyBlocked, digest, array_hash, file_hash)
from experiments.research.questionnaires import answer_features, parse_response
from experiments.research.inference.teacher import PromptFragment, signature, compatible_response_path, effective_records
from experiments.research.diagnostics.questionnaire_pilot import authors, inventory, asset_check
from experiments.research.pipeline import Study, report_experiment
from experiments.research.native import source_identity, OriginalEnsemble
from experiments.research.tabular import Candidate, TabularProcedure, nested_outer
from experiments.research.methods import ridge_candidates
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.jobs.verify_fusion import NoNewFits, verify_fixed_fusions
from experiments.research.verify import remaining, validate_dataset, verify_predictions


def validate_response(saved, context, author, members, contexts, inv, source, dtype):
    """Verify exact teacher signature; the loader has no target-label API."""
    if saved.get('author_index') != author or saved.get('target_labels_used') is not False:
        raise ProtocolViolation('Teacher author/label declaration mismatch')
    if context['author_index'] != author:
        raise ProtocolViolation('Context belongs to another author')
    fragments = [PromptFragment(context['author_id'], f['post_id'], f['body_sha256'],
                 f['fragment_start'], f['fragment_text']) for f in context['fragments']]
    expected = signature(source, inv, fragments, members, contexts, dtype)
    if saved['signature'] != expected:
        raise ProtocolViolation('Teacher model/prompt/provenance/backend signature mismatch')
    if saved.get('grammar_callbacks', 0) <= 0 or saved['input_tokens'] > 4096 or saved['output_tokens'] > 1024:
        raise ProtocolViolation('Unverified teacher token/grammar conditions')
    values = parse_response(saved['raw'], inv, {f.post_id for f in fragments})
    if int(np.isfinite(values).sum()) != saved['finite_items']:
        raise ProtocolViolation('Teacher item mask changed')
    return values


def teacher_blocks(study, require_test=True):
    """Load exhaustive accepted responses for the requested ORIGINAL author scope.

    CV needs all1288 training authors. All323 test features remain scheduled
    independently and are required for later Q1 test prediction. No missing
    training author is represented by a fabricated or imputed response row.
    """
    study = Path(study).resolve()
    cache = study / 'teacher_bfi2_v5'
    binding = json.loads((cache / 'binding.json').read_text())
    expected_binding = {
        'input_manifest_sha256': file_hash(ROOT / 'data/features_v3/post_embeddings/inputs/manifest.json'),
        'model_manifest_sha256': file_hash(ROOT / 'data/models/research/qwen3_1_7b/source.json'),
        'selector_source_sha256': file_hash(ROOT / 'experiments/research/selection.py'),
        'packing_source_sha256': file_hash(ROOT / 'experiments/research/contexts.py'),
        'prompt_payload_source_sha256': hashlib.sha256(inspect.getsource(PromptFragment).encode()).hexdigest(),
    }
    if any(binding.get(key) != value for key, value in expected_binding.items()):
        raise ProtocolViolation('Teacher source binding incompatible with current inputs/code')
    roster, pilot = authors()
    order = pilot + [a for a in range(len(roster)) if a not in pilot]
    if binding['author_order_sha256'] != digest(order):
        raise ProtocolViolation('Teacher author order changed')
    inv = next(i for i in inventory(study) if i.name == 'bfi2-60')
    if inv.identity not in binding['inventories']:
        raise ProtocolViolation('Teacher inventory changed')
    source = asset_check()
    required = set(range(1611 if require_test else 1288))
    accepted = {}
    receipts = []
    for run in sorted(study.glob('teacher_bfi2_v5_chunk*')):
        if not (run / 'state.json').exists():
            continue
        state = json.loads((run / 'state.json').read_text())
        decision = state.get('done', {}).get('teacher-bfi2-chunk')
        if decision is None:
            continue
        path = run / 'teacher_chunk.json'
        if file_hash(path) != decision['evidence_sha256']:
            raise ProtocolViolation('Accepted teacher evidence changed')
        proof = json.loads(path.read_text())
        if proof['cache_binding_sha256'] != file_hash(cache / 'binding.json') or proof['target_labels_read']:
            raise ProtocolViolation('Teacher acceptance binds a different generation')
        if any(call['author'] in required for call in proof['calls']):
            receipts.append({'run': str(run), 'sha256': file_hash(path)})
        for call in proof['calls']:
            if call['author'] not in required:
                continue
            if call['author'] in accepted and accepted[call['author']]['sha256'] != call['sha256']:
                raise ProtocolViolation('Conflicting accepted teacher responses')
            accepted[call['author']] = call
    if set(accepted) != required:
        scope = 'authors' if require_test else 'training authors'
        raise DependencyBlocked(f'Full BFI2 coverage not ready: {len(accepted)}/{len(required)} accepted {scope}')
    contexts = {}
    for offset in range(0, 1611, 4):
        members = order[offset:offset+4]
        if required.intersection(members):
            for a in members:
                contexts[str(a)] = json.loads((cache / 'contexts' / f'{a}.json').read_text())
    answers = np.full((len(required), 60), np.nan)
    files = []
    for offset in range(0, 1611, 4):
        members = order[offset:offset+4]
        for a in members:
            if a not in required:
                continue
            call = accepted[a]
            path = Path(call['cache'])
            if path.resolve().parent != (cache / 'responses').resolve() or file_hash(path) != call['sha256']:
                raise ProtocolViolation('Teacher response missing, moved or modified')
            context = contexts[str(a)]
            if digest(context) != call['context_sha256']:
                raise ProtocolViolation('Certified teacher context changed')
            saved = json.loads(path.read_text())
            answers[a] = validate_response(saved, context, a, members, contexts, inv, source, binding['dtype'])
            if path != compatible_response_path(cache, saved['signature'], a, contexts):
                raise ProtocolViolation('Response filename does not bind signature')
            files.append({'author': a, 'sha256': call['sha256']})
    cached_authors = list(effective_records(cache)[0])
    if len(cached_authors) != len(set(cached_authors)) or not set(cached_authors) <= set(range(1611)):
        raise ProtocolViolation('Unexpected duplicate/incompatible teacher entries')
    blocks = {'bfi2-60__raw': answer_features(answers, inv),
              'bfi2-60__aggregate': answer_features(answers, inv, True)}
    proof = {'accepted_chunk_receipts': receipts, 'response_files': files,
             'cache_binding_sha256': file_hash(cache / 'binding.json'),
             'answers_sha256': array_hash(answers), 'answer_mask_sha256': array_hash(np.isfinite(answers)),
             'authors': len(required), 'items': 60, 'generation_labels_used': False,
             'includes_test_features': require_test, 'full_study_roster_required': 1611,
             'author_scope': 'all_original_authors' if require_test else 'all_original_training_authors_for_CV',
             'synthetic_responses_not_actual_questionnaire_measurements': True}
    return answers, blocks, proof


def candidates(spec):
    result = []
    for form in ('raw', 'aggregate'):
        for with_luar in (False, True):
            blocks = ('bfi2-60__' + form,) + (('luar_mean',) if with_luar else ())
            name = 'bfi2-60-' + form + ('+U' if with_luar else '')
            result.extend(ridge_candidates(name, blocks, spec['ridge_alphas']))
            result.extend(Candidate(f'{name}-catboost-{i}', blocks, algorithm='catboost',
                catboost=tuple(sorted(config.items()))) for i, config in enumerate(spec['catboost']))
    if len(result) != 44:
        raise ProtocolViolation('BFI2 first comparison requires all44 fixed configurations')
    return result


class SharedPointTabular(TabularProcedure):
    """Exact point-model reuse across the four families and all44 selector.

    A fixed candidate does not depend on other candidates in the search. Its
    cache binds used features, labels/masks/IDs, prediction IDs, seed, empty
    fallback and numerical code. Selected-procedure caches still bind the
    entire candidate set. Locks protect only cache writes, not scheduling.
    """
    def __init__(self, blocks, choices, cache, shared, **kwargs):
        super().__init__(blocks, choices, cache=cache, **kwargs)
        self.shared = Path(shared)
        self.point_sources = {str(p.relative_to(ROOT)): file_hash(p) for p in
            (ROOT / 'experiments/research/tabular.py', ROOT / 'bigfive/models.py', Path(__file__))}

    def _cached(self, kind, signature, build):
        if kind != 'fixed':
            return super()._cached(kind, signature, build)
        used = signature['candidate']['blocks']
        key = digest({'kind': 'fixed-numerical-point-q1-v1', **signature,
            'features': {b: array_hash(self.blocks[b]) for b in used},
            'empty': None if self.empty is None else array_hash(self.empty), 'sources': self.point_sources})
        self.shared.mkdir(parents=True, exist_ok=True)
        path = self.shared / (key + '.joblib')
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                cached = joblib.load(path)
                if cached['signature'] != key:
                    raise ProtocolViolation('Shared point cache mismatch')
                return cached['result']
            value = build()
            tmp = path.with_suffix('.tmp')
            joblib.dump({'signature': key, 'result': value}, tmp)
            tmp.replace(path)
            return value


def build_components(study, blocks, private, empty):
    choices = candidates(study.spec['grids'])
    components = {}
    source = {**source_identity(), 'q1_job': file_hash(__file__)}
    for algorithm in ('ridge', 'catboost'):
        for with_luar in (False, True):
            name = 'bfi2-60' + ('+U' if with_luar else '') + '-' + algorithm
            family = [c for c in choices if c.algorithm == algorithm and ('luar_mean' in c.blocks) == with_luar]
            components[name] = SharedPointTabular(blocks, family, private / name, private / 'point',
                budget=study.budget, empty=empty, source=source)
    components['Q1-BFI2-selector'] = SharedPointTabular(blocks, choices, private / 'all44', private / 'point',
        budget=study.budget, empty=empty, source=source)
    components['coverage-control'] = SharedPointTabular(blocks,
        ridge_candidates('coverage', ['coverage']), private / 'coverage', private / 'point',
        budget=study.budget, empty=empty, source=source)
    # Keep both Gram and fixed-point write namespaces private to this job.
    for p in components.values():
        p.numeric_cache = private / 'kernels'
    return components


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    remaining(output.parent)
    atomic(output / 'usage_before_Q1.json', json.loads((output.parent / 'usage.json').read_text()))
    answers, blocks, generation = teacher_blocks(output.parent, require_test=False)
    study = Study(output)
    study.current = 'P09a'
    private = study.study / 'numerical_q1_bfi2_v5'
    bag = study.bag('luar')
    n = len(answers)
    if n != len(study.data['y']) or n != 1288:
        raise ProtocolViolation('Q1 CV must contain every original training author')
    blocks['luar_mean'] = bag.means[:n]
    blocks['coverage'] = np.c_[np.isfinite(answers).mean(1), np.log1p(bag.counts[:n])]
    components = build_components(study, blocks, private, bag.counts[:n] == 0)
    # Immutable compatible base caches are linked; new writes have their own namespace.
    source = study.cache / 'historical_base'
    target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    base = OriginalEnsemble(target, study.budget)
    suite = {'base': base, **components}
    for name, component in components.items():
        for mode in ('global', 'trait'):
            suite[f'base+{name}-{mode}'] = FixedFusion(base, component, private / 'fusions' / name, mode)
    proof = {'complete': False, 'scope': 'BFI2_first_Q1_not_all_inventories_or_full_P09',
        'outer_folds': 5, 'inner_folds': 3, 'configurations': 44, 'generation': generation,
        'test_labels_used': False, 'external_scores_used_for_selection': False,
        'all_negative_results_retained': True, 'individual_and_complementarity_complete': False,
        'neural_rome_implementation_allowed': False, 'psychological_validity_claimed': False,
        'fusion_modes_fixed_per_experiment': True, 'experiments': {}}
    for name, procedure in suite.items():
        directory = output / 'experiments' / name
        if not (directory / 'fit_receipts.json').exists():
            nested_outer(procedure, study.data['y'], study.data['folds'], directory)
        report = report_experiment(study, 'Q1-BFI2-first', name, directory)
        proof['experiments'][name] = {'directory': str(directory.relative_to(output)),
            'metrics': report['metrics'], 'predictions_sha256': report['predictions_sha256'],
            'fit_receipts_sha256': report['fit_receipts_sha256']}
        atomic(output / 'partial.json', proof)
    proof.update(complete=True, individual_and_complementarity_complete=True,
                 neural_rome_implementation_allowed=True)
    atomic(output / 'q1_bfi2.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'q1_bfi2.json').read_text())
    answers, blocks, generation = teacher_blocks(output.parent, require_test=False)
    if generation != proof['generation']:
        raise ProtocolViolation('Q1 inputs changed after training')
    names = {'bfi2-60' + u + '-' + a for u in ('', '+U') for a in ('ridge', 'catboost')}
    names |= {'Q1-BFI2-selector', 'coverage-control'}
    expected = {'base'} | names | {'base+' + n + '-' + m for n in names for m in ('global', 'trait')}
    if not proof['complete'] or set(proof['experiments']) != expected or proof['external_scores_used_for_selection']:
        raise ProtocolViolation('Q1 families/complements incomplete or externally selected')
    data = validate_dataset()
    for rec in proof['experiments'].values():
        directory = output / rec['directory']
        if file_hash(directory / 'sealed_predictions.npy') != rec['predictions_sha256'] or file_hash(directory / 'fit_receipts.json') != rec['fit_receipts_sha256']:
            raise ProtocolViolation('Q1 sealed prediction/receipt changed')
        verify_predictions(np.load(directory / 'sealed_predictions.npy'),
            json.loads((directory / 'fit_receipts.json').read_text()), data['y'], data['folds'])
    study = Study(output); study.current = 'P09a'
    private = study.study / 'numerical_q1_bfi2_v5'; bag = study.bag('luar'); n = len(answers)
    blocks['luar_mean'] = bag.means[:n]
    blocks['coverage'] = np.c_[np.isfinite(answers).mean(1), np.log1p(bag.counts[:n])]
    components = build_components(study, blocks, private, bag.counts[:n] == 0)
    for component in components.values():
        component.budget = NoNewFits()
    base = OriginalEnsemble(private / 'historical_base', NoNewFits())
    with study.budget.measured('cpu'):
        proof['actual_fusion_verification'] = verify_fixed_fusions(
            study, base, components, private, output, proof['experiments'])
    usage = json.loads((output.parent / 'usage.json').read_text())
    before_usage = json.loads((output / 'usage_before_Q1.json').read_text())
    if before_usage['created'] != usage['created'] or before_usage['limits'] != usage['limits']:
        raise ProtocolViolation('Original cumulative Q1 budget ledger was reset or changed')
    atomic(output / 'usage_after_Q1.json', usage)
    proof['actual_resource_ledger'] = {
        'before_snapshot': 'usage_before_Q1.json',
        'before_snapshot_sha256': file_hash(output / 'usage_before_Q1.json'),
        'after_snapshot': 'usage_after_Q1.json',
        'after_snapshot_sha256': file_hash(output / 'usage_after_Q1.json'),
        'actual_global_accumulated': usage['spent'],
        'actual_P09_accumulated': usage['phase_spent']['P09'],
        'original_created_and_limits_preserved': True,
        'shared_global_ledger_includes_other_concurrent_phases': True,
        'P09_can_include_concurrent_label_free_teacher_CPU_GPU_and_tokens': True,
        'these_cumulative_values_are_not_Q1_isolated_resource_claims': True,
        'zero_new_regressor_fits_applies_only_to_verifier_not_the_original_Q1_training': True,
    }
    remaining(output.parent)
    proof['actual_verification_summary'] = {
        'procedures_verified': len(expected), 'all_19_required_cases_present': True,
        'original_fold_mask_and_target_hashes_verified': True,
        'all_prediction_and_receipt_hashes_matched': True,
        'accepted_teacher_response_files_verified': len(generation['response_files']),
        'all_1288_original_training_authors_present': generation['authors'] == 1288,
        'accepted_chunk_evidence_hashes_and_model_prompt_author_signatures_recomputed': True,
        'teacher_answers_and_item_masks_recomputed': True,
        'teacher_generation_labels_used': generation['generation_labels_used'],
        'test_features_used_for_CV': generation['includes_test_features'],
        'outer_folds': 5, 'inner_folds': 3,
        'observed_targets': int(np.isfinite(data['y']).sum()),
        'external_scores_used_for_selection': False, 'test_labels_used': False,
        'verifier_source_sha256': file_hash(__file__),
    }
    atomic(output / 'q1_bfi2.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    value = (run if args.action == 'run' else verify)(args.output.resolve())
    print(json.dumps({k: value[k] for k in ('complete', 'scope', 'individual_and_complementarity_complete')}))
