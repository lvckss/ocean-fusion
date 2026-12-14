"""Generate the remaining preregistered inventories from existing text contexts.

This is the same pinned, greedy, SDPA batch-four teacher used for BFI-2.
Only the official inventory and its output count/range change. No author
embedding, post selection, target label or fitted population statistic is
generated here. The existing supervisor invokes this finite scientific job.
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from bigfive.post_embeddings import PostCorpus
from experiments.autonomy.run import atomic, check_frozen
from experiments.research.diagnostics.questionnaire_pilot import authors, asset_check, inventory
from experiments.research.generation import questionnaire_messages
from experiments.research.inference.teacher import PromptFragment, response_path, signature
from experiments.research.jobs.q1_bfi2 import validate_response
from experiments.research.protocol import Budget, ROOT, ProtocolViolation, file_hash, digest
from experiments.research.questionnaires import parse_response
from experiments.research.structured import QuestionnaireGrammar


def required_authors(scope):
    if scope == 'train':
        return set(range(1288))
    if scope == 'test':
        return set(range(1288, 1611))
    raise ProtocolViolation('Unknown original author scope')


def context_fragments(context):
    return [PromptFragment(context['author_id'], f['post_id'], f['body_sha256'],
                           f['fragment_start'], f['fragment_text'])
            for f in context['fragments']]


def verify_context(corpus, context, author, username):
    if context['author_index'] != author:
        raise ProtocolViolation('Context belongs to another author')
    rows = np.asarray(context['rows'], dtype=int)
    if len(np.unique(rows)) != len(rows) or np.any(corpus.index['author_index'][rows] != author):
        raise ProtocolViolation('Foreign or duplicate source publication rows')
    expected = ('author-' + hashlib.sha256(username.encode()).hexdigest()[:16]
                if context['fragments'] else 'empty-author-' + str(author))
    if context['author_id'] != expected:
        raise ProtocolViolation('Context identity differs from original author')
    bodies = {int(corpus.index[row]['source_post_id']): text
              for row, text in zip(rows, corpus.texts(rows))}
    for fragment in context['fragments']:
        body = bodies[fragment['post_id']]
        start = fragment['fragment_start']; text = fragment['fragment_text']
        if (hashlib.sha256(body.encode()).hexdigest() != fragment['body_sha256']
                or body[start:start+len(text)] != text):
            raise ProtocolViolation('Source body or fragment offset changed')
    return len(context['fragments'])


def inputs(study, name, scope):
    """Use exactly the existing jointly packed contexts, without label access."""
    if name not in ('rome-mbti60', 'ipip50'):
        raise ProtocolViolation('BFI2 already generated; do not regenerate it')
    inv = next(i for i in inventory(study) if i.name == name)
    roster, pilot = authors(); order = pilot + [a for a in range(1611) if a not in pilot]
    if set(order[:1288]) != set(range(1288)):
        raise ProtocolViolation('Original train/test boundary changed')
    shared = study / 'teacher_bfi2_v5'
    binding = json.loads((shared / 'binding.json').read_text())
    if (binding['author_order_sha256'] != digest(order)
            or inv.identity not in binding['inventories']
            or binding['input_manifest_sha256'] != file_hash(ROOT / 'data/features_v3/post_embeddings/inputs/manifest.json')
            or binding['selector_source_sha256'] != file_hash(ROOT / 'experiments/research/selection.py')
            or binding['packing_source_sha256'] != file_hash(ROOT / 'experiments/research/contexts.py')):
        raise ProtocolViolation('Original shared packing or inventory changed')
    required = required_authors(scope)
    batches = [order[i:i+4] for i in range(0, 1611, 4) if required.intersection(order[i:i+4])]
    if any(not set(members) <= required for members in batches):
        raise ProtocolViolation('A fixed batch crosses the train/test boundary')
    contexts = {str(a): json.loads((shared / 'contexts' / f'{a}.json').read_text())
                for members in batches for a in members}
    # Bind reuse to the BFI2 contexts actually accepted by the existing
    # supervisor, rather than accepting arbitrary edited text prefixes.
    accepted = {}
    for run in study.glob('teacher_bfi2_v5_chunk*'):
        state_path = run / 'state.json'
        if not state_path.exists():
            continue
        receipt = json.loads(state_path.read_text()).get('done', {}).get('teacher-bfi2-chunk')
        if receipt is None:
            continue
        proof_path = run / 'teacher_chunk.json'
        if file_hash(proof_path) != receipt['evidence_sha256']:
            raise ProtocolViolation('Original accepted BFI2 context evidence changed')
        proof = json.loads(proof_path.read_text())
        if proof['target_labels_read'] or proof['cache_binding_sha256'] != file_hash(shared / 'binding.json'):
            raise ProtocolViolation('Original context acceptance is supervised or incompatible')
        for call in proof['calls']:
            a = call['author']
            if a not in required:
                continue
            if a in accepted and accepted[a] != call['context_sha256']:
                raise ProtocolViolation('Conflicting accepted source contexts')
            accepted[a] = call['context_sha256']
    if set(accepted) != required or any(digest(contexts[str(a)]) != accepted[a] for a in required):
        raise ProtocolViolation('Original accepted shared contexts incomplete or changed')
    return inv, roster, binding, batches, contexts


def checked_outputs(study, name, scope):
    """Recompute actual body, owner, prompt, decoder, mask and file checks."""
    inv, roster, binding, batches, contexts = inputs(study, name, scope)
    cache = study / 'teacher_inventories_v6' / name
    source = asset_check(); corpus = PostCorpus(ROOT / 'data/features_v3/post_embeddings/inputs')
    calls = []; fragments = 0
    try:
        for members in batches:
            for a in members:
                context = contexts[str(a)]
                fragments += verify_context(corpus, context, a, roster[a]['username'])
                sig = signature(source, inv, context_fragments(context), members, contexts, binding['dtype'])
                path = response_path(cache, sig, a)
                saved = json.loads(path.read_text())
                values = validate_response(saved, context, a, members, contexts, inv, source, binding['dtype'])
                calls.append({'author': a, 'cache': str(path), 'sha256': file_hash(path),
                              'context_sha256': digest(context),
                              'finite_items': int(np.isfinite(values).sum()),
                              'grammar_callbacks': saved['grammar_callbacks']})
    finally:
        corpus.close()
    if {c['author'] for c in calls} != required_authors(scope) or len(calls) != len(required_authors(scope)):
        raise ProtocolViolation('Incomplete or duplicate original author coverage')
    return calls, {'actual_original_authors': len(calls), 'actual_item_count': len(inv.items),
                   'actual_source_fragments_rechecked': fragments,
                   'actual_body_owner_offset_prompt_model_decoder_mask_checks': True,
                   'shared_post_contexts_reused_without_new_selection': True,
                   'target_labels_read': False, 'test_labels_available': False,
                   'post_embeddings_regenerated': 0, 'regressors_trained': 0,
                   'psychological_validity_claimed': False}


def run(output, name, scope):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    study = output.parent; budget = Budget(study, phase='P09')
    inv, roster, binding, batches, contexts = inputs(study, name, scope)
    cache = study / 'teacher_inventories_v6' / name
    (cache / 'responses').mkdir(parents=True, exist_ok=True)
    source = asset_check(); dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if binding['dtype'] != str(dtype):
        raise ProtocolViolation('Teacher numerical precision differs from BFI2')
    cache_binding = {'inventory': inv.identity, 'shared_context_binding_sha256': file_hash(study / 'teacher_bfi2_v5/binding.json'),
                     'model_source_sha256': file_hash(ROOT / 'data/models/research/qwen3_1_7b/source.json'),
                     'source_sha256': file_hash(__file__), 'shared_teacher_sha256': file_hash(ROOT / 'experiments/research/inference/teacher.py')}
    if (cache / 'binding.json').exists() and json.loads((cache / 'binding.json').read_text()) != cache_binding:
        raise ProtocolViolation('Remaining-inventory cache incompatible')
    atomic(cache / 'binding.json', cache_binding)
    with budget.measured('cpu'):
        corpus = PostCorpus(ROOT / 'data/features_v3/post_embeddings/inputs')
        try:
            source_fragments = sum(verify_context(corpus, contexts[str(a)], a, roster[a]['username'])
                                   for members in batches for a in members)
        finally:
            corpus.close()
    atomic(output / 'source_preflight.json', {'inventory': name, 'scope': scope,
        'accepted_original_contexts_verified': len(required_authors(scope)),
        'actual_source_fragments_rechecked': source_fragments,
        'labels_used': False, 'new_post_encoder_calls': 0})
    pending = []; previous = 0
    for members in batches:
        group_missing = False
        for a in members:
            context = contexts[str(a)]; sig = signature(source, inv, context_fragments(context), members, contexts, dtype)
            path = response_path(cache, sig, a)
            if path.exists():
                saved = json.loads(path.read_text())
                validate_response(saved, context, a, members, contexts, inv, source, dtype); previous += 1
            else:
                group_missing = True
        if group_missing:
            pending.append(members)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / 'data/models/research/qwen3_1_7b', local_files_only=True, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    timings = []; generated_authors = []; started = time.monotonic()
    torch.set_num_threads(4)
    if pending:
        with budget.measured('cuda'):
            model = AutoModelForCausalLM.from_pretrained(ROOT / 'data/models/research/qwen3_1_7b', local_files_only=True,
                                                       dtype=dtype, attn_implementation='sdpa').to('cuda').eval()
            cap = min(10 * 1024**3, int(.85 * torch.cuda.get_device_properties(0).total_memory))
            for members in pending:
                frags = [context_fragments(contexts[str(a)]) for a in members]
                payloads = [questionnaire_messages(inv, f) for f in frags]
                encoded = tokenizer.apply_chat_template(payloads, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_dict=True, return_tensors='pt', padding=True)
                length = encoded['input_ids'].shape[1]
                if length > 4096:
                    raise ProtocolViolation('Inventory exceeds original prompt cap')
                grammars = [QuestionnaireGrammar(tokenizer, len(inv.items), inv.lower, inv.upper,
                                               [f.post_id for f in fs]) for fs in frags]
                for grammar in grammars:
                    if grammar.maximum_tokens > 1024:
                        raise ProtocolViolation('Inventory cannot fit original output cap')
                    grammar.encode = lru_cache(maxsize=None)(grammar.encode)
                def allowed(batch_id, token_ids):
                    tokens = token_ids[length:].tolist(); grammar = grammars[batch_id]
                    if tokenizer.eos_token_id in tokens:
                        return [tokenizer.eos_token_id]
                    grammar.callback_invocations += 1
                    return grammar.allowed(tokens)
                tensors = {k: v.to('cuda') for k, v in encoded.items()}
                budget.charge(input_tokens=int(encoded['attention_mask'].sum()))
                torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); tick = time.monotonic()
                with torch.inference_mode():
                    generated = model.generate(**tensors, do_sample=False, max_new_tokens=1024,
                        pad_token_id=tokenizer.pad_token_id, prefix_allowed_tokens_fn=allowed)
                torch.cuda.synchronize(); elapsed = time.monotonic() - tick; peak = torch.cuda.max_memory_reserved()
                if peak > cap:
                    raise ProtocolViolation('Original VRAM cap exceeded')
                timings.append({'members': members, 'seconds': elapsed, 'peak_vram_bytes': peak})
                for i, a in enumerate(members):
                    tokens = generated[i, length:].tolist()
                    if tokenizer.eos_token_id in tokens:
                        tokens = tokens[:tokens.index(tokenizer.eos_token_id)+1]
                    raw = tokenizer.decode(tokens, skip_special_tokens=True)
                    sig = signature(source, inv, frags[i], members, contexts, dtype)
                    path = response_path(cache, sig, a)
                    saved = {'signature': sig, 'raw': raw, 'input_tokens': int(encoded['attention_mask'][i].sum()),
                             'output_tokens': len(tokens), 'grammar_callbacks': grammars[i].callback_invocations,
                             'author_index': a, 'target_labels_used': False,
                             'finite_items': int(np.isfinite(parse_response(raw, inv, {f.post_id for f in frags[i]})).sum()),
                             'generation_batch_seconds': elapsed, 'peak_vram_bytes': peak}
                    validate_response(saved, contexts[str(a)], a, members, contexts, inv, source, dtype)
                    if not path.exists():
                        atomic(path, saved); generated_authors.append(a)
                    budget.charge(output_tokens=len(tokens))
                atomic(output / 'progress.json', {'inventory': name, 'scope': scope,
                    'original_authors_required': len(required_authors(scope)), 'already_cached_before_run': previous,
                    'new_authors_saved': generated_authors, 'completed_batches': len(timings), 'planned_batches': len(pending)})
                del generated, tensors, encoded; torch.cuda.empty_cache()
            del model; torch.cuda.empty_cache()
    with budget.measured('cpu'):
        calls, actual = checked_outputs(study, name, scope)
    atomic(output / 'response_manifest.json', {'inventory': name, 'scope': scope, 'calls': calls,
                                             'cache_binding_sha256': file_hash(cache / 'binding.json')})
    atomic(output / 'generation.json', {'complete': True, 'inventory': name, 'roster_scope': scope,
        'scope': 'label_free_inventory_generation_not_Q1_or_psychological_validation',
        'responses': [[c['author'], c['sha256']] for c in calls],
        'response_manifest_sha256': file_hash(output / 'response_manifest.json'),
        'binding_sha256': file_hash(cache / 'binding.json'), 'actual_verification_summary': actual,
        'source_sha256': file_hash(__file__), 'new_authors_saved': len(generated_authors),
        'previously_cached_authors': previous, 'batch_timings_synchronized': timings,
        'elapsed_seconds_including_reused_rows': time.monotonic()-started,
        'labels_used': False, 'test_labels_available': False, 'negative_results_retained': True})
    return verify(output)


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    proof = json.loads((output / 'generation.json').read_text()); study = output.parent
    if not proof['complete'] or proof['labels_used'] or proof['test_labels_available'] or proof['source_sha256'] != file_hash(__file__):
        raise ProtocolViolation('Invalid or source-incompatible generation evidence')
    manifest_path = output / 'response_manifest.json'
    if file_hash(manifest_path) != proof['response_manifest_sha256']:
        raise ProtocolViolation('Response provenance manifest changed')
    manifest = json.loads(manifest_path.read_text())
    if manifest['inventory'] != proof['inventory'] or manifest['scope'] != proof['roster_scope']:
        raise ProtocolViolation('Response inventory/scope changed')
    cache = study / 'teacher_inventories_v6' / proof['inventory']
    if proof['binding_sha256'] != file_hash(cache / 'binding.json') or manifest['cache_binding_sha256'] != proof['binding_sha256']:
        raise ProtocolViolation('Response binding changed')
    with Budget(study, phase='P09').measured('cpu'):
        calls, actual = checked_outputs(study, proof['inventory'], proof['roster_scope'])
    if manifest['calls'] != calls or proof['responses'] != [[c['author'], c['sha256']] for c in calls] or proof['actual_verification_summary'] != actual:
        raise ProtocolViolation('Actual output verification differs from certified evidence')
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inventory', choices=['rome-mbti60', 'ipip50'])
    parser.add_argument('--scope', choices=['train', 'test'], default='train')
    args = parser.parse_args()
    if args.action == 'run' and args.inventory is None:
        parser.error('--inventory is required for generation')
    result = run(args.output.resolve(), args.inventory, args.scope) if args.action == 'run' else verify(args.output.resolve())
    print(json.dumps({'complete': result['complete'], 'inventory': result['inventory'],
                      'scope': result['roster_scope'], 'actual_authors': result['actual_verification_summary']['actual_original_authors']}))
