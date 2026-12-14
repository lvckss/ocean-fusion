"""Complete BFI-2 train/test rosters with the unchanged batched teacher.

Keep full generation provenance in a sidecar and send a compact, actually
verified certificate to the existing supervisor. This changes checkpoints
and evidence serialization only, never prompts, model inference or responses.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bigfive.post_embeddings import PostCorpus
from experiments.autonomy.run import atomic, check_frozen
from experiments.research.diagnostics.questionnaire_pilot import authors, asset_check, inventory
from experiments.research.inference import teacher
from experiments.research.jobs.q1_bfi2 import validate_response
from experiments.research.protocol import (ROOT, Budget, DependencyBlocked,
    ProtocolViolation, digest, file_hash)


def accepted_authors(study):
    study = Path(study).resolve()
    result = {}
    for run in study.glob('teacher_bfi2_v5_chunk*'):
        state = run / 'state.json'
        if not state.exists():
            continue
        accepted = json.loads(state.read_text()).get('done', {}).get('teacher-bfi2-chunk')
        if accepted is None:
            continue
        path = run / 'teacher_chunk.json'
        if file_hash(path) != accepted['evidence_sha256']:
            raise ProtocolViolation('Accepted teacher evidence changed')
        proof = json.loads(path.read_text())
        if proof['target_labels_read'] or proof['cache_binding_sha256'] != file_hash(study / 'teacher_bfi2_v5/binding.json'):
            raise ProtocolViolation('Supervised teacher generation is forbidden')
        for call in proof['calls']:
            author = call['author']
            if not 0 <= author < 1611 or (author in result and result[author] != call['sha256']):
                raise ProtocolViolation('Conflicting accepted original author responses')
            result[author] = call['sha256']
    return set(result)


def run(output, scope):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    study = output.parent; cache = study / 'teacher_bfi2_v5'
    roster, pilot = authors(); order = pilot + [a for a in range(len(roster)) if a not in pilot]
    if set(order[:1288]) != set(range(1288)):
        raise ProtocolViolation('Train/test generation boundary changed')
    required = set(range(1288)) if scope == 'train' else set(range(1288, 1611))
    certified = accepted_authors(study)
    if scope == 'test' and not set(range(1288)) <= certified:
        raise DependencyBlocked('Complete accepted train responses precede test generation')
    request_path = output / 'scope_request.json'
    request = {'scope': scope, 'required_authors': sorted(required),
        'accepted_before_checkpoint': sorted(required & certified)}
    if request_path.exists():
        existing = json.loads(request_path.read_text())
        if existing['scope'] != scope or existing['required_authors'] != sorted(required):
            raise ProtocolViolation('Checkpoint author scope changed')
        request = existing
    else:
        atomic(request_path, request)
    certify = required - set(request['accepted_before_checkpoint'])
    if not certify:
        raise DependencyBlocked('Requested roster is already accepted; no generation needed')
    records, _ = teacher.effective_records(cache)
    batches = sum(any(a in required and a not in records for a in order[i:i+4])
                  for i in range(0, len(order), 4))
    full_path = output / 'teacher_generation_full.json'
    if batches:
        full = teacher.run(output, study, batches)
        atomic(full_path, full)
    elif full_path.exists():
        full = json.loads(full_path.read_text())
    else:
        raise DependencyBlocked('Recover orphaned response provenance before certification')
    records, ignored = teacher.effective_records(cache)
    if not required <= set(records):
        raise ProtocolViolation('Incomplete original author scope after generation')
    contexts = {str(a): json.loads((cache / 'contexts' / f'{a}.json').read_text())
                for a in range(1611) if (cache / 'contexts' / f'{a}.json').exists()}
    calls = []
    for author in sorted(certify):
        path = records[author]; saved = json.loads(path.read_text()); context = contexts[str(author)]
        calls.append({'author': author, 'cache': str(path), 'sha256': file_hash(path),
            'context_sha256': digest(context), 'message_sha256': digest(saved['signature']['messages']),
            'input_tokens': saved['input_tokens'], 'output_tokens': saved['output_tokens'],
            'callbacks': saved['grammar_callbacks'], 'finite_items': saved['finite_items']})
    proof = {k: v for k, v in full.items() if k != 'contexts_verified'}
    proof.update(calls=calls, scope='teacher_original_roster_checkpoint_only_not_Q1_or_psychological_validation',
        roster_scope=scope, scope_request_sha256=file_hash(request_path),
        required_roster_author_count=len(required),
        native_accepted_authors_before_checkpoint=len(request['accepted_before_checkpoint']),
        certified_response_files=len(calls), total_cached_authors=len(records),
        dataset_complete=set(records) == set(range(1611)),
        full_generation_evidence={'file': full_path.name, 'sha256': file_hash(full_path)},
        generation_calls_reported_in_full_sidecar=full['new_calls'],
        existing_uncertified_responses_reverified=len(certify - {c['author'] for c in full['calls']}),
        ignored_ambiguous_or_superseded_legacy_entries=ignored,
        evidence_adapter_source_sha256=file_hash(__file__))
    atomic(output / 'teacher_chunk.json', proof)
    return verify(output)


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    study = output.parent; cache = study / 'teacher_bfi2_v5'
    proof = teacher.verify(output)
    sidecar = proof['full_generation_evidence']; full_path = output / sidecar['file']
    if file_hash(full_path) != sidecar['sha256']:
        raise ProtocolViolation('Full generation provenance sidecar changed')
    full = json.loads(full_path.read_text())
    if full['target_labels_read'] or full['real_regressors_trained']:
        raise ProtocolViolation('Original generation was supervised or overclaimed fitting')
    request_path = output / 'scope_request.json'
    if file_hash(request_path) != proof['scope_request_sha256']:
        raise ProtocolViolation('Original checkpoint scope changed')
    request = json.loads(request_path.read_text())
    required = set(range(1288)) if request['scope'] == 'train' else set(range(1288, 1611))
    if request['scope'] not in ('train', 'test') or request['required_authors'] != sorted(required) or proof['roster_scope'] != request['scope']:
        raise ProtocolViolation('Original complete train/test checkpoint scope reduced or changed')
    before = request['accepted_before_checkpoint']
    if before != sorted(set(before) & required) or not set(before) <= accepted_authors(study):
        raise ProtocolViolation('Prior accepted author coverage is not native-certified')
    expected = set(request['required_authors']) - set(request['accepted_before_checkpoint'])
    if {c['author'] for c in proof['calls']} != expected or len(proof['calls']) != len(expected):
        raise ProtocolViolation('Certified response roster missing/duplicated original authors')
    summary = verify_calls(study, proof['calls'])
    binding = json.loads((cache / 'binding.json').read_text())
    if proof['cache_binding_sha256'] != file_hash(cache / 'binding.json'):
        raise ProtocolViolation('Generation binding/order changed')
    proof['actual_verification_summary'] = {**summary,
        'all_requested_original_authors_present_once': True,
        'required_original_roster_author_count': len(required),
        'prior_native_accepted_author_count_checked': len(request['accepted_before_checkpoint']),
        'prior_native_acceptance_evidence_hashes_checked': True,
        'prior_accepted_plus_newly_certified_cover_complete_requested_roster':
            set(request['accepted_before_checkpoint']) | expected == required,
        'full_generation_provenance_sidecar_sha256_verified': True,
        'original_fixed_batch4_model_prompt_and_responses_unchanged': True,
        'target_labels_read': False, 'test_labels_available': False,
        'real_regressors_trained': 0, 'psychological_validity_claimed': False,
        'verifier_source_sha256': file_hash(__file__)}
    if len(json.dumps(proof, indent=2, ensure_ascii=False)) > 800000:
        raise ProtocolViolation('Native evidence would exceed the observed input limit')
    atomic(output / 'teacher_chunk.json', proof)
    return proof


def verify_calls(study, calls):
    """Recheck actual cached outputs and source bodies without loading targets."""
    study = Path(study).resolve()
    cache = study / 'teacher_bfi2_v5'
    roster, pilot = authors(); order = pilot + [a for a in range(1611) if a not in pilot]
    binding = json.loads((cache / 'binding.json').read_text())
    if binding['author_order_sha256'] != digest(order) or binding['input_manifest_sha256'] != file_hash(ROOT / 'data/features_v3/post_embeddings/inputs/manifest.json'):
        raise ProtocolViolation('Generation order or original corpus input manifest changed')
    inv = next(i for i in inventory(study) if i.name == 'bfi2-60'); model = asset_check()
    if not calls or len({c['author'] for c in calls}) != len(calls):
        raise ProtocolViolation('Response verification requires unique actual authors')
    corpus = PostCorpus(ROOT / 'data/features_v3/post_embeddings/inputs')
    fragments_checked = 0
    try:
        with Budget(study, phase='P09').measured('cpu'):
            for call in calls:
                author = call['author']; offset = order.index(author) // 4 * 4; members = order[offset:offset+4]
                contexts = {str(a): json.loads((cache / 'contexts' / f'{a}.json').read_text()) for a in members}
                context = contexts[str(author)]; rows = np.asarray(context['rows'], dtype=int)
                if len(np.unique(rows)) != len(rows) or np.any(corpus.index['author_index'][rows] != author):
                    raise ProtocolViolation('Foreign/duplicate source publication rows')
                expected_author = ('author-' + hashlib.sha256(roster[author]['username'].encode()).hexdigest()[:16]
                    if context['fragments'] else 'empty-author-' + str(author))
                if context['author_id'] != expected_author or digest(context) != call['context_sha256']:
                    raise ProtocolViolation('Source author/context differs')
                bodies = {int(corpus.index[row]['source_post_id']): text for row, text in zip(rows, corpus.texts(rows))}
                for fragment in context['fragments']:
                    body = bodies[fragment['post_id']]; begin = fragment['fragment_start']; text = fragment['fragment_text']
                    if hashlib.sha256(body.encode()).hexdigest() != fragment['body_sha256'] or body[begin:begin+len(text)] != text:
                        raise ProtocolViolation('Actual source body hash/offset differs')
                    fragments_checked += 1
                path = Path(call['cache'])
                if path.resolve().parent != (cache / 'responses').resolve() or file_hash(path) != call['sha256']:
                    raise ProtocolViolation('Actual cached response file changed or moved')
                saved = json.loads(path.read_text())
                validate_response(saved, context, author, members, contexts, inv, model, binding['dtype'])
                if path != teacher.compatible_response_path(cache, saved['signature'], author, contexts):
                    raise ProtocolViolation('Response filename does not bind this author/signature')
                if any(call[key] != saved[stored] for key, stored in [('callbacks', 'grammar_callbacks'),
                    ('input_tokens', 'input_tokens'), ('output_tokens', 'output_tokens'), ('finite_items', 'finite_items')]):
                    raise ProtocolViolation('Response token/mask/callback metadata differs from actual file')
                if digest(saved['signature']['messages']) != call['message_sha256']:
                    raise ProtocolViolation('Certified prompt changed')
    finally:
        corpus.close()
    return {'actual_certified_response_files': len(calls),
        'actual_source_fragments_rechecked': fragments_checked,
        'source_body_hashes_offsets_and_owner_IDs_recomputed': True,
        'all_model_prompt_batch_author_and_decoder_signatures_recomputed': True,
        'all_response_file_and_context_hashes_recomputed': True,
        'minimum_positive_grammar_callbacks': min(c['callbacks'] for c in calls)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scope', choices=['train', 'test'], default='train')
    args = parser.parse_args()
    result = run(args.output.resolve(), args.scope) if args.action == 'run' else verify(args.output.resolve())
    print(json.dumps({k: result[k] for k in ('complete', 'roster_scope', 'certified_response_files', 'dataset_complete')}))
