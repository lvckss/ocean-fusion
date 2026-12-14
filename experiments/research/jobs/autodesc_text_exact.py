"""Existing autodescriptive versus length-matched text contrasts, CPU only.

The original pipeline owns both document selection and fit-local TFIDF. This
driver evaluates the two preregistered views independently and with the base;
it does not replace P04's semantic audit or its final hybrid integration.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.auxiliary import DocumentView
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.jobs.retrieval import seed_primitive_cache
from experiments.research.jobs.text_controls import documents as exact_documents
from experiments.research.methods import ridge_candidates, tabular
from experiments.research.native import OriginalEnsemble
from experiments.research.pipeline import Study, report_experiment
from experiments.research.protocol import ProtocolViolation, digest, file_hash
from experiments.research.tabular import nested_outer
from experiments.research.verify import remaining, validate_dataset, verify_predictions


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    remaining(output.parent)
    study = Study(output); study.current = 'P04'
    private = study.study / 'numerical_autodesc_text_v5'
    source = study.cache / 'historical_base'; target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    seed_primitive_cache(study.study / 'kernel_cache_v4', private / 'kernels')
    base = OriginalEnsemble(target, study.budget)
    with study.budget.measured('cpu'):
        selected, matched = exact_documents(study)
    documents_path = study.study / 'features/autodescription_documents_exact_fast_v5.json'
    documents = json.loads(documents_path.read_text())
    if len(selected) != len(study.names) or len(matched) != len(study.names):
        raise ProtocolViolation('Autodescription document roster changed')
    if documents['source'] != study.bag('mpnet').source:
        raise ProtocolViolation('Autodescription source embeddings changed')
    raw = study.corpus_blocks('C0'); empty = raw['post_counts'] == 0
    components = {}
    for name, texts in [('autodesc', selected), ('matched', matched)]:
        blocks = {kind: DocumentView(texts, kind) for kind in ('words', 'chars')}
        p = tabular(blocks, ridge_candidates(name, list(blocks)), private / 'components' / name,
                    empty, study.budget)
        p.numeric_cache = private / 'kernels'; components['tfidf-' + name] = p
    suite = {'base': base, **components}
    for name, component in components.items():
        for mode in ('global', 'trait'):
            suite['base+' + name + '-' + mode] = FixedFusion(
                base, component, private / 'fusions' / name, mode)
    proof = {'complete': False, 'scope': 'independent_autodescriptive_matched_text_not_full_P04',
        'outer_folds': 5, 'inner_folds': 3, 'test_labels_used': False,
        'external_scores_used_for_selection': False, 'negative_results_retained': True,
        'selection': 'exact original greedy length control; precomputed hashes and length buckets',
        'source': documents['source'], 'documents_sha256': file_hash(documents_path),
        'documents_content_sha256': {k: digest(documents[k]) for k in ('selected', 'matched')},
        'document_authors': len(selected), 'selection_uses_target_labels': False,
        'feature_binding_sha256': file_hash(study.study / 'features/C0/binding.json'),
        'control_overlap_allowed_when_insufficient_alternatives': True,
        'vocabulary_and_idf_fitted_in_each_training_context': True,
        'post_embeddings_regenerated': False, 'semantic_quality_claimed': False,
        'core_audits_replaced': False, 'auxiliary_mbti_targets_used': False,
        'individual_and_complementarity_complete': False, 'experiments': {}}
    for name, procedure in suite.items():
        directory = output / 'experiments' / name
        if not (directory / 'fit_receipts.json').exists():
            nested_outer(procedure, study.data['y'], study.data['folds'], directory)
        score = report_experiment(study, 'independent-autodesc-text', name, directory)
        proof['experiments'][name] = {'directory': str(directory.relative_to(output)),
            'metrics': score['metrics'], 'predictions_sha256': score['predictions_sha256'],
            'fit_receipts_sha256': score['fit_receipts_sha256']}
        atomic(output / 'partial.json', proof)
    proof.update(complete=True, individual_and_complementarity_complete=True)
    atomic(output / 'autodesc_text.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'autodesc_text.json').read_text())
    names = {'tfidf-autodesc', 'tfidf-matched'}
    expected = {'base'} | names | {'base+' + n + '-' + m for n in names for m in ('global', 'trait')}
    if not proof['complete'] or set(proof['experiments']) != expected or proof['external_scores_used_for_selection']:
        raise ProtocolViolation('Autodescription text contrasts missing or externally selected')
    study = Study(output); study.current = 'P04'; study.corpus_blocks('C0')
    path = study.study / 'features/autodescription_documents_exact_fast_v5.json'
    documents = json.loads(path.read_text())
    if file_hash(path) != proof['documents_sha256'] or documents['source'] != study.bag('mpnet').source:
        raise ProtocolViolation('Autodescription documents/source changed')
    for name in ('selected', 'matched'):
        if len(documents[name]) != len(study.names) or digest(documents[name]) != proof['documents_content_sha256'][name]:
            raise ProtocolViolation('Autodescription author views changed')
    if file_hash(study.study / 'features/C0/binding.json') != proof['feature_binding_sha256']:
        raise ProtocolViolation('Original corpus source binding changed')
    data = validate_dataset()
    for record in proof['experiments'].values():
        folder = output / record['directory']
        if file_hash(folder / 'sealed_predictions.npy') != record['predictions_sha256'] or file_hash(folder / 'fit_receipts.json') != record['fit_receipts_sha256']:
            raise ProtocolViolation('Autodescription predictions/fit receipts changed')
        verify_predictions(np.load(folder / 'sealed_predictions.npy'),
            json.loads((folder / 'fit_receipts.json').read_text()), data['y'], data['folds'])
    remaining(output.parent)
    proof['actual_verification_summary'] = {'procedures_verified': len(expected),
        'original_fold_mask_and_target_hashes_verified': True,
        'all_prediction_and_receipt_hashes_matched': True,
        'source_and_document_hashes_recomputed': True, 'document_author_rows_per_view': len(study.names),
        'outer_folds': 5, 'inner_folds': 3, 'observed_targets': int(np.isfinite(data['y']).sum()),
        'external_scores_used_for_selection': False, 'test_labels_used': False,
        'verifier_source_sha256': file_hash(__file__)}
    atomic(output / 'autodesc_text.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = (run if args.action == 'run' else verify)(args.output.resolve())
    print(json.dumps({k: result[k] for k in ('complete', 'scope', 'individual_and_complementarity_complete')}))
