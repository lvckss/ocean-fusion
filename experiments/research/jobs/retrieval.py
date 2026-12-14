"""All existing R0/R1/R2/R3 retrieval controls, independently of LLM generation.

No new selector or encoder. Stream one post-selection view at a time, use
verified fixed embeddings, and evaluate all individual and fixed global/trait
original-ensemble additions. Full P07/hybrid phase integration remains separate.
"""
import argparse
import gc
import json
import shutil
from pathlib import Path
import joblib
import numpy as np

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.protocol import ROOT, file_hash, ProtocolViolation
from experiments.research.pipeline import Study, report_experiment
from experiments.research.native import OriginalEnsemble
from experiments.research.methods import tabular, ridge_candidates
from experiments.research.tabular import nested_outer
from experiments.research.auxiliary import DocumentView
from experiments.research.features import statistical_pooling
from experiments.research.selection import PostSelector, selected_moments, encode_items
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.verify import remaining, validate_dataset, verify_predictions
from bigfive.post_embeddings import PostCorpus


def seed_primitive_cache(source, target):
    """Share immutable exact-key primitives; writers keep private temporary files."""
    count = 0
    for kind in ('blocks', 'grids'):
        (target / kind).mkdir(parents=True, exist_ok=True)
        for p in (source / kind).glob('*.joblib'):
            q = target / kind / p.name
            if q.exists() or q.is_symlink():
                continue
            resolved = p.resolve()
            if not resolved.is_file():
                continue
            if joblib.load(resolved)['signature'] != p.stem:
                raise ProtocolViolation('Primitive cache signature mismatch')
            # Resolve existing links to their actual immutable file, never to
            # another namespace's symlink; this cannot create a link cycle.
            q.symlink_to(resolved); count += 1
    return count


def reuse_previous_R3(study, name, procedure, destination):
    old = study.study / 'r3_independent_v4'
    if not name.startswith('R3-32-'):
        return None
    proof = json.loads((old / 'selection.json').read_text())
    accepted = json.loads((old / 'state.json').read_text())['done']['r3-individuals']
    if file_hash(old / 'selection.json') != accepted['evidence_sha256']:
        raise ProtocolViolation('Accepted earlier R3 evidence changed')
    record = proof['experiments'][name]; source = old / record['directory']
    receipts = json.loads((source / 'fit_receipts.json').read_text())
    if receipts['procedure'] != procedure.identity:
        return None
    if file_hash(source / 'sealed_predictions.npy') != record['predictions_sha256'] or file_hash(source / 'fit_receipts.json') != record['fit_receipts_sha256']:
        raise ProtocolViolation('Earlier R3 artifacts changed')
    verify_predictions(np.load(source / 'sealed_predictions.npy'), receipts, study.data['y'], study.data['folds'])
    destination.mkdir(parents=True, exist_ok=True)
    for filename in ('sealed_predictions.npy', 'fit_receipts.json'):
        if not (destination / filename).exists():
            shutil.copy2(source / filename, destination / filename)
    return {'source': str(source), 'predictions_sha256': record['predictions_sha256'],
            'procedure_identity_exactly_equal': True, 'new_model_training_performed': False}


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    remaining(output.parent)
    study = Study(output); study.current = 'P07'
    private = study.study / 'numerical_retrieval_independent_v5'
    source = study.cache / 'historical_base'; target = private / 'historical_base'
    for folder in [source] + [p for p in source.rglob('*') if p.is_dir()]:
        link_completed(folder, target / folder.relative_to(source))
    base = OriginalEnsemble(target, study.budget)
    seeded = seed_primitive_cache(study.study / 'kernel_cache_v4', private / 'kernels')
    proof = {'complete': False, 'scope': 'independent_complete_retrieval_contrasts_not_full_P07_hybrid',
        'outer_folds': 5, 'inner_folds': 3, 'test_labels_used': False,
        'external_scores_used_for_selection': False, 'negative_results_retained': True,
        'post_embeddings_regenerated': False, 'item_encoder_calls_new': 0,
        'private_kernel_cache_seeded_exact_keys': seeded,
        'all_three_feature_views_per_selection': True, 'full_corpus_controls': True,
        'label_free_selection_fitted_parameters': False, 'fixed_modes': ['global', 'trait'],
        'individual_and_complementarity_complete': False, 'experiments': {}, 'reuse': {}, 'selections': {}}

    def evaluate(name, procedure):
        directory = output / 'experiments' / name
        if not (directory / 'fit_receipts.json').exists():
            reused = reuse_previous_R3(study, name, procedure, directory)
            if reused:
                proof['reuse'][name] = reused
            else:
                nested_outer(procedure, study.data['y'], study.data['folds'], directory)
        report = report_experiment(study, 'independent-retrieval', name, directory)
        proof['experiments'][name] = {'directory': str(directory.relative_to(output)),
            'metrics': report['metrics'], 'predictions_sha256': report['predictions_sha256'],
            'fit_receipts_sha256': report['fit_receipts_sha256']}
        atomic(output / 'partial.json', proof)

    def component(name, blocks, choices, empty):
        procedure = tabular(blocks, choices, private / 'components' / name, empty, study.budget)
        procedure.numeric_cache = private / 'kernels'
        evaluate(name, procedure)
        for mode in ('global', 'trait'):
            evaluate('base+' + name + '-' + mode,
                FixedFusion(base, procedure, private / 'fusions' / name, mode))

    evaluate('base', base)
    for encoder in ('mpnet', 'luar'):
        bag = study.bag(encoder)
        blocks = statistical_pooling(bag.means, bag.seconds, bag.counts)
        component('R0-' + encoder, blocks, ridge_candidates('R0', ['S2']), bag.counts == 0)
    raw = study.corpus_blocks('C0')
    blocks = {kind: raw[kind] for kind in ('words', 'chars')}
    component('R0-tfidf', blocks, ridge_candidates('R0', ['words', 'chars']), raw['post_counts'] == 0)
    selector = PostSelector(study.bag('mpnet'))
    inv = study.inventories()[1]; items = study.study / 'items50'
    if not (items / 'manifest.json').exists():
        raise ProtocolViolation('Signed IPIP50 query cache missing; this CPU job does not generate embeddings')
    queries, _ = encode_items([inv], items); domains = np.asarray(inv.domains)
    proof['retrieval_query_cache_sha256'] = file_hash(items / 'manifest.json')
    try:
        for method in ('R1', 'R2', 'R3'):
            for k in (32, 128):
                key = f'{method}-{k}'
                with study.budget.measured('cpu'):
                    rows = [selector.select(a, method, k, queries, domains) for a in range(len(study.names))]
                selection = output / 'selections' / (key + '.json')
                selection.parent.mkdir(parents=True, exist_ok=True)
                atomic(selection, {'label_free': True, 'method': method, 'maximum_posts': k,
                    'source': study.bag('mpnet').source, 'rows': [r.tolist() for r in rows]})
                proof['selections'][key] = {'file': str(selection.relative_to(output)),
                    'sha256': file_hash(selection), 'authors': len(rows), 'maximum_posts': k}
                for encoder in ('mpnet', 'luar'):
                    bag = study.bag(encoder)
                    with study.budget.measured('cpu'):
                        mean, second, counts = selected_moments(bag, rows)
                    blocks = statistical_pooling(mean, second, counts)
                    component(key + '-' + encoder, blocks, ridge_candidates(key, ['S2']), counts == 0)
                docs = [' \n '.join(selector.corpus.texts(r)) for r in rows]
                blocks = {kind: DocumentView(docs, kind) for kind in ('words', 'chars')}
                component(key + '-tfidf', blocks, ridge_candidates(key, ['words', 'chars']),
                          np.asarray([len(r) == 0 for r in rows]))
                del blocks, docs, rows; gc.collect()
    finally:
        selector.close()
    proof.update(complete=True, individual_and_complementarity_complete=True)
    atomic(output / 'retrieval.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'retrieval.json').read_text())
    names = {m + '-' + e for m in ['R0'] + [f'{r}-{k}' for r in ('R1', 'R2', 'R3') for k in (32, 128)]
             for e in ('mpnet', 'luar', 'tfidf')}
    expected = {'base'} | names | {'base+' + n + '-' + mode for n in names for mode in ('global', 'trait')}
    if not proof['complete'] or set(proof['experiments']) != expected or proof['external_scores_used_for_selection']:
        raise ProtocolViolation('Retrieval controls or complements missing or externally selected')
    data = validate_dataset()
    expected_selections = {f'{method}-{k}' for method in ('R1', 'R2', 'R3') for k in (32, 128)}
    if set(proof['selections']) != expected_selections:
        raise ProtocolViolation('Selection provenance incomplete')
    corpus = PostCorpus(ROOT / 'data/features_v3/post_embeddings/inputs')
    try:
        available = np.bincount(corpus.index['author_index'].astype(int), minlength=1611)
        for key, rec in proof['selections'].items():
            path = output / rec['file']
            if file_hash(path) != rec['sha256']:
                raise ProtocolViolation('Saved selected rows changed')
            selection = json.loads(path.read_text()); limit = rec['maximum_posts']
            if selection['label_free'] is not True or len(selection['rows']) != 1611 or selection['method'] + '-' + str(selection['maximum_posts']) != key:
                raise ProtocolViolation('Selection is not the full original author roster')
            for a, raw in enumerate(selection['rows']):
                rows = np.asarray(raw, dtype=int)
                if len(rows) != min(limit, available[a]) or len(np.unique(rows)) != len(rows):
                    raise ProtocolViolation('Wrong selected post count or duplicated rows')
                if np.any(rows < 0) or np.any(rows >= len(corpus.index)) or np.any(corpus.index['author_index'][rows] != a):
                    raise ProtocolViolation('Selected rows outside original author')
    finally:
        corpus.close()
    for rec in proof['experiments'].values():
        directory = output / rec['directory']
        if file_hash(directory / 'sealed_predictions.npy') != rec['predictions_sha256'] or file_hash(directory / 'fit_receipts.json') != rec['fit_receipts_sha256']:
            raise ProtocolViolation('Retrieval predictions or receipts changed')
        verify_predictions(np.load(directory / 'sealed_predictions.npy'),
            json.loads((directory / 'fit_receipts.json').read_text()), data['y'], data['folds'])
    if proof['post_embeddings_regenerated'] or proof['item_encoder_calls_new']:
        raise ProtocolViolation('Existing fixed embeddings were regenerated')
    remaining(output.parent)
    # The supervisor sees JSON only. Export the checks actually completed
    # above, rather than asking it to infer them from verify's exit status.
    proof['selection_integrity_verification'] = {
        'selection_files_checked': len(expected_selections),
        'all_selection_file_hashes_matched': True,
        'original_authors_per_selection': 1611,
        'author_selection_pairs_checked': 1611 * len(expected_selections),
        'all_selected_rows_belong_to_original_author': True,
        'all_selected_row_ids_unique_within_author': True,
        'all_counts_equal_min_k_available': True,
        'row_bounds_checked_against_original_input_index': True,
        'prediction_files_and_fit_receipts_checked': len(expected),
        'all_original_outer_folds_and_label_masks_verified': True,
        'outer_folds': 5, 'inner_folds': 3,
        'observed_training_labels': int(np.isfinite(data['y']).sum()),
        'test_labels_used': False,
        'verifier_source_sha256': file_hash(__file__)}
    atomic(output / 'retrieval.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = (run if args.action == 'run' else verify)(args.output.resolve())
    print(json.dumps({k: result[k] for k in ('complete', 'scope', 'individual_and_complementarity_complete')}))
