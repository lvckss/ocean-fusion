"""Certify existing teacher responses in bounded evidence parts, without LLM generation.

The original 256-author run and both failed reviewer calls stay untouched.
Its complete evidence exceeds the review API's 1,048,576-character limit.
Each part rechecks the actual responses, source bodies and exact signatures;
the existing supervisor reviews every part under the original conditions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from bigfive.post_embeddings import PostCorpus
from experiments.autonomy.run import atomic, check_frozen
from experiments.research.protocol import ROOT, ProtocolViolation, file_hash, digest
from experiments.research.inference.teacher import verify as verify_original
from experiments.research.diagnostics.questionnaire_pilot import authors, inventory, asset_check
from experiments.research.jobs.q1_bfi2 import validate_response


def evidence(source, offset, size):
    original = verify_original(source)
    state = json.loads((source / 'state.json').read_text())
    if state['job_result']['returncode'] != 0:
        raise ProtocolViolation('Original generation or verifier failed')
    if offset < 0 or not 1 <= size <= 128:
        raise ProtocolViolation('Invalid certificate partition')
    calls = original['calls'][offset:offset+size]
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
    try:
        for call in calls:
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
            validate_response(saved, context, a, members, contexts, inv, model, binding['dtype'])
            if digest(saved['signature']) != path.stem or digest(saved['signature']['messages']) != call['message_sha256']:
                raise ProtocolViolation('Teacher response or message signature differs')
    finally:
        corpus.close()
    selected = {c['author'] for c in calls}
    result = dict(original)
    result.update(scope='posthoc_teacher_response_partition_not_new_generation_or_Q1',
        calls=calls, new_calls=0, certified_existing_calls=len(calls), planned_new_batches=0,
        dataset_complete=False, generation_reused_without_reexecution=True,
        original_generation_run=str(source), original_evidence_sha256=file_hash(source / 'teacher_chunk.json'),
        original_total_generated_calls=original['new_calls'], certificate_offset=offset,
        certificate_size=size, certificate_source_sha256=file_hash(__file__),
        source_bodies_offsets_author_and_full_signatures_reverified=True,
        reviewer_input_limit_characters=1048576,
        original_review_error='input_too_large; generation and original verifier returned0',
        contexts_verified={str(a): original['contexts_verified'][str(a)] for a in selected},
        batch_timings_synchronized=[b for b in original['batch_timings_synchronized'] if set(b['members']) <= selected])
    return result


def execute(output, source, offset, size, verify=False):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    result = evidence(source, offset, size)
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
    args = parser.parse_args()
    result = execute(args.output.resolve(), args.source.resolve(), args.offset, args.size, args.action == 'verify')
    print(json.dumps({k: result[k] for k in ('complete', 'scope', 'certified_existing_calls', 'new_calls')}))
