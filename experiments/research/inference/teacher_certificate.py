"""Verify existing teacher data, preserving failures and narrowly proven repairs.

Each part rechecks actual responses, source bodies and exact signatures. A
known empty-author collision requires real supervisor-accepted replacement
generation; this certificate never generates or fabricates questionnaire data.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from bigfive.post_embeddings import PostCorpus
from experiments.autonomy.run import atomic, check_frozen
from experiments.research.protocol import ROOT, ProtocolViolation, file_hash, digest
from experiments.research.inference.teacher import compatible_response_path, response_path
from experiments.research.diagnostics.questionnaire_pilot import authors, inventory, asset_check
from experiments.research.jobs.q1_bfi2 import validate_response


def evidence(source, offset, size, repair_run=None):
    original = json.loads((source / 'teacher_chunk.json').read_text())
    if not original['complete'] or original['target_labels_read'] or original['real_regressors_trained']:
        raise ProtocolViolation('Original evidence incomplete or supervised')
    state = json.loads((source / 'state.json').read_text())
    if state['job_result']['returncode'] != 0:
        raise ProtocolViolation('Original generation or verifier failed')
    if offset < 0 or not 1 <= size <= 128:
        raise ProtocolViolation('Invalid certificate partition')
    calls = [dict(c) for c in original['calls'][offset:offset+size]]
    if len(calls) != size:
        raise ProtocolViolation('Certificate partition exceeds actual generated calls')
    study = source.parent; cache = study / 'teacher_bfi2_v5'
    binding = json.loads((cache / 'binding.json').read_text())
    if file_hash(cache / 'binding.json') != original['cache_binding_sha256']:
        raise ProtocolViolation('Teacher binding changed after generation')
    if binding['input_manifest_sha256'] != file_hash(ROOT / 'data/features_v3/post_embeddings/inputs/manifest.json'):
        raise ProtocolViolation('Teacher input roster changed')
    model = asset_check(); roster, pilot = authors()
    order = pilot + [a for a in range(1611) if a not in pilot]
    inv = next(i for i in inventory(study) if i.name == 'bfi2-60')
    corpus = PostCorpus(ROOT / 'data/features_v3/post_embeddings/inputs')
    schema_counts = {}
    repairs = []
    producer_calls = {}; producer_binding = None
    if repair_run is not None:
        accepted = json.loads((repair_run / 'state.json').read_text()).get('done', {}).get('teacher-bfi2-chunk')
        producer_path = repair_run / 'teacher_chunk.json'
        if accepted is None or accepted['evidence_sha256'] != file_hash(producer_path):
            raise ProtocolViolation('Repair generation not yet supervisor-accepted')
        producer = json.loads(producer_path.read_text())
        producer_state = json.loads((repair_run / 'state.json').read_text())
        producer_calls = {c['author']: c for c in producer['calls']}
        producer_binding = {'run': str(repair_run), 'evidence_sha256': file_hash(producer_path),
            'supervisor_native_accepted': True, 'native_acceptance': accepted,
            'native_state_sha256': file_hash(repair_run / 'state.json'),
            'generation_and_verification_returncode': producer_state['job_result']['returncode'],
            'new_generation_output_calls': producer['new_calls'],
            'generation_source_sha256': producer['source_sha256'],
            'cache_identity': producer['cache_identity']}
    try:
        for position, call in enumerate(calls):
            a = call['author']; start = order.index(a) // 4 * 4; members = order[start:start+4]
            contexts = {str(i): json.loads((cache / 'contexts' / f'{i}.json').read_text()) for i in members}
            context = contexts[str(a)]
            if digest(context) != call['context_sha256']:
                raise ProtocolViolation('Certified context differs from original')
            rows = np.asarray(context['rows'], dtype=int)
            if len(np.unique(rows)) != len(rows) or np.any(corpus.index['author_index'][rows] != a):
                raise ProtocolViolation('Foreign or duplicate source rows')
            expected_author = ('author-' + hashlib.sha256(roster[a]['username'].encode()).hexdigest()[:16]
                if context['fragments'] else 'empty-author-' + str(a))
            if context['author_id'] != expected_author:
                raise ProtocolViolation('Source author differs')
            bodies = {int(corpus.index[row]['source_post_id']): body for row, body in zip(rows, corpus.texts(rows))}
            for f in context['fragments']:
                body = bodies[f['post_id']]; begin = f['fragment_start']; text = f['fragment_text']
                if hashlib.sha256(body.encode()).hexdigest() != f['body_sha256'] or body[begin:begin+len(text)] != text:
                    raise ProtocolViolation('Actual body hash or fragment offset differs')
            path = Path(call['cache'])
            if path.resolve().parent != (cache / 'responses').resolve() or file_hash(path) != call['sha256']:
                raise ProtocolViolation('Cached response differs')
            saved = json.loads(path.read_text())
            expected_path = compatible_response_path(cache, saved['signature'], a, contexts)
            if saved['author_index'] != a or path != expected_path:
                # Only the demonstrated empty-author collision may be repaired.
                # The replacement must be a real, accepted new generation and
                # contain exactly the same all-null questionnaire values.
                raw = json.loads(saved['raw'])
                if saved['signature']['provenance'] or any(v is not None for v in raw['responses']) or any(raw['support_ids']):
                    raise ProtocolViolation('Repair is not the known empty-author collision')
                replacement = producer_calls.get(a)
                if replacement is None:
                    raise ProtocolViolation('No accepted replacement for ambiguous author')
                fixed = Path(replacement['cache'])
                if file_hash(fixed) != replacement['sha256']:
                    raise ProtocolViolation('Replacement changed')
                repaired = json.loads(fixed.read_text())
                if fixed != response_path(cache, repaired['signature'], a) or repaired['author_index'] != a:
                    raise ProtocolViolation('Replacement lacks a new author-bound key')
                if json.loads(repaired['raw']) != raw:
                    raise ProtocolViolation('Empty-cache repair changed questionnaire responses')
                repairs.append({'author': a, 'old_file': str(path), 'old_sha256': call['sha256'],
                    'new_file': str(fixed), 'new_sha256': replacement['sha256'],
                    'replacement_source': producer_binding, 'responses_changed': False,
                    'actual_generation_call': replacement, 'saved_author_index': repaired['author_index'],
                    'new_per_author_cache_key_verified': True,
                    'positive_real_grammar_callbacks': repaired['grammar_callbacks']})
                calls[position] = call = dict(replacement); path = fixed; saved = repaired
            validate_response(saved, context, a, members, contexts, inv, model, binding['dtype'])
            parsed = json.loads(saved['raw'])
            schema_counts[str(a)] = {'item_ids': len(parsed['item_ids']),
                'responses': len(parsed['responses']), 'support_lists': len(parsed['support_ids']),
                'finite_items': saved['finite_items'], 'abstentions': sum(v is None for v in parsed['responses']),
                'nullable_schema_passed': True, 'author_retained': True}
            if path != compatible_response_path(cache, saved['signature'], a, contexts) or digest(saved['signature']['messages']) != call['message_sha256']:
                raise ProtocolViolation('Teacher response or message signature differs')
    finally:
        corpus.close()
    selected = {c['author'] for c in calls}
    history = []
    for review in sorted((source / 'attempts/teacher-bfi2-chunk-01').glob('review-*')):
        i = int(review.name.rsplit('-', 1)[1])
        log = (review / 'step-0.log').read_text()
        prior = json.loads((review / 'result.json').read_text())
        outcome = 'input_too_large' if 'input_too_large' in log else 'completed_review'
        entry = {'review': i, 'returncode': prior['returncode'],
            'result_file': str(review / 'result.json'), 'result_sha256': file_hash(review / 'result.json'),
            'log_file': str(review / 'step-0.log'), 'log_sha256': file_hash(review / 'step-0.log'),
            'verified_outcome': outcome}
        if prior['returncode'] == 0:
            answer = json.loads((review / 'answer.json').read_text())
            entry.update(decision=answer['decision'], analysis=answer['analysis'],
                answer_sha256=file_hash(review / 'answer.json'))
        elif outcome != 'input_too_large':
            raise ProtocolViolation('Unclassified original review failure')
        history.append(entry)
    result = dict(original)
    result['original_source_reported_cached_authors'] = result.pop('total_cached_authors')
    result['certified_partition_authors'] = len(selected)
    result.update(scope='posthoc_teacher_response_partition_not_new_generation_or_Q1',
        calls=calls, new_calls=0, certified_existing_calls=len(calls), planned_new_batches=0,
        dataset_complete=False, generation_reused_without_reexecution=True,
        original_generation_run=str(source), original_evidence_sha256=file_hash(source / 'teacher_chunk.json'),
        original_total_generated_calls=original['new_calls'], certificate_offset=offset,
        certificate_size=size, certificate_source_sha256=file_hash(__file__),
        source_bodies_offsets_author_and_full_signatures_reverified=True,
        empty_author_repairs=repairs, repair_generation=producer_binding,
        questionnaire_schema={'item_ids': list(range(1, 61)), 'response_entries': 60,
            'support_lists': 60, 'finite_item_range_inclusive': [0, 60],
            'finite_item_minimum': 0, 'null_means_valid_abstention_not_missing_author': True,
            'all_null_response_valid_when_each_support_is_empty': True,
            'original_parser_source_sha256': file_hash(ROOT / 'experiments/research/questionnaires.py'),
            'no_abstention_replaced_with_fabricated_answer': True},
        per_author_schema_counts=schema_counts, original_failed_reviews_preserved_and_verified=history,
        current_controller_prior_reviews_can_be_empty=True,
        reviewer_input_limit_characters=1048576,
        original_review_error='See original_failed_reviews_preserved_and_verified; original generation and verifier returned0',
        contexts_verified={str(a): original['contexts_verified'][str(a)] for a in selected},
        batch_timings_synchronized=[b for b in original['batch_timings_synchronized'] if set(b['members']) <= selected])
    return result


def execute(output, source, offset, size, verify=False, repair_run=None):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    result = evidence(source, offset, size, repair_run)
    if verify:
        if json.loads((output / 'teacher_chunk.json').read_text()) != result:
            raise ProtocolViolation('Teacher partition certificate changed')
    else:
        atomic(output / 'teacher_chunk.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--offset', type=int, required=True)
    parser.add_argument('--size', type=int, default=128)
    parser.add_argument('--repair-run', type=Path)
    args = parser.parse_args()
    result = execute(args.output.resolve(), args.source.resolve(), args.offset, args.size, args.action == 'verify',
                     None if args.repair_run is None else args.repair_run.resolve())
    print(json.dumps({k: result[k] for k in ('complete', 'scope', 'certified_existing_calls', 'new_calls')}))
