"""Original E1/E2 extraction, reusing accepted R3 selection and exact packing.

No target-label API, new encoder, supervisor, prompt or decoder. Memoization
only removes repeated body reads and tokenization within one author's packing.
The original FrozenGenerator and strict citation validator remain unchanged.
"""
import argparse
import gc
import json
from functools import lru_cache
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from bigfive.mil import BagStore
from experiments.autonomy.run import atomic,check_frozen
from experiments.research.contexts import pack
from experiments.research.diagnostics.questionnaire_pilot import authors,asset_check
from experiments.research.features import deterministic_sample
from experiments.research.generation import FrozenGenerator,validate_evidence,Fragment
from experiments.research.generation import evidence_messages
from experiments.research.pipeline import sample_record
from experiments.research.protocol import (ROOT,SPEC,Budget,DependencyBlocked,ProtocolViolation,
                                         digest,file_hash)
from experiments.research.selection import PostSelector
from experiments.research.verify import remaining


class PackingMemo:
    """One-author pure cache, keeping the original fragment/packing functions."""
    def __init__(self, selector, tokenizer):
        self.selector,self.tokenizer=selector,tokenizer
        self.body_reads=0;self.requested_body_reads=0
        self.encode_calls=0;self.requested_encode_calls=0
        self._texts={}
        self._encode=lru_cache(maxsize=512)(self._plain_encode)
        self.proxy=SimpleNamespace(bags=selector.bags,corpus=SimpleNamespace(texts=self.texts))
        self.proxy.fragments=lambda author,rows,tok,**kw:PostSelector.fragments(self.proxy,author,rows,tok,**kw)

    def _plain_encode(self,text):
        self.encode_calls+=1
        return tuple(self.tokenizer.encode(text,add_special_tokens=False))

    def encode(self,text,**kwargs):
        if kwargs=={'add_special_tokens':False}:
            self.requested_encode_calls+=1
            return list(self._encode(text))
        return self.tokenizer.encode(text,**kwargs)

    def __getattr__(self,name):
        return getattr(self.tokenizer,name)

    def texts(self,rows):
        self.requested_body_reads+=1;key=tuple(map(int,rows))
        if key not in self._texts:
            self.body_reads+=1;self._texts[key]=tuple(self.selector.corpus.texts(rows))
        return list(self._texts[key])

    def author(self,author,rows):
        self._texts.clear();self._encode.cache_clear()
        return {kind:pack(self.proxy,author,rows,self,kind=kind) for kind in ('E1','E2')}


def accepted_selection(study):
    source=Path(study)/'retrieval_independent_v9_certificate'
    state=json.loads((source/'state.json').read_text());accepted=state.get('done',{}).get('independent-retrieval')
    evidence=source/'retrieval.json'
    if not accepted or file_hash(evidence)!=accepted['evidence_sha256']:
        raise DependencyBlocked('Original R3-32 selection not native accepted')
    proof=json.loads(evidence.read_text());selected=proof['selections']['R3-32'];path=source/selected['file']
    if file_hash(path)!=selected['sha256']:
        raise ProtocolViolation('Original accepted R3 selection changed')
    value=json.loads(path.read_text())
    if not value['label_free'] or value['method']!='R3' or value['maximum_posts']!=32 or len(value['rows'])!=1611:
        raise ProtocolViolation('Original R3-32 selection scope changed')
    roster,pilot=authors()
    bag=BagStore(ROOT/'data/features_v3/post_embeddings','mpnet',
                 ROOT/'experiments/results/semantic_mil_v1/author_moments/mpnet')
    if bag.source!=value['source'] or [r['username'] for r in roster]!=[r['username'] for r in bag.authors]:
        raise ProtocolViolation('Selected corpus, encoder or author order changed')
    rows=[]
    for author,items in enumerate(value['rows']):
        indices=np.asarray(items,dtype=np.int64)
        if (len(indices)!=min(32,int(bag.counts[author])) or len(set(indices))!=len(indices)
                or np.any(indices<0) or np.any(indices>=len(bag.index))
                or np.any(bag.index['author_index'][indices]!=author)):
            raise ProtocolViolation('Original selected post count, bounds or author ownership changed')
        rows.append(indices)
    binding=dict(run=str(source),evidence_sha256=file_hash(evidence),
        selection_sha256=file_hash(path),data_source=bag.source,
        original_author_metadata_sha256=file_hash(ROOT/'data/features_v3/post_embeddings/inputs/authors.csv'))
    return roster,pilot,bag,rows,binding


def preparation_binding(binding,source):
    import torch,transformers
    return dict(**binding,model_source=source,
        generator_source_sha256=file_hash(ROOT/'experiments/research/generation.py'),
        packing_source_sha256=file_hash(ROOT/'experiments/research/contexts.py'),
        selector_source_sha256=file_hash(ROOT/'experiments/research/selection.py'),
        prompt_document_sha256=file_hash(ROOT/'docs/autonomy/research/PROMPTS.md'),
        adapter_source_sha256=file_hash(__file__),torch_version=torch.__version__,
        transformers_version=transformers.__version__)


def prepare(output):
    """CPU-only context materialization, checked against original pack for all1611 authors."""
    from transformers import AutoTokenizer
    output=Path(output);output.mkdir(parents=True,exist_ok=True);study=output.parent
    started=time.monotonic()
    with Budget(study,phase='P08').measured('cpu'):
        roster,pilot,bag,rows,binding=accepted_selection(study)
        source=asset_check();binding=preparation_binding(binding,source)
        if (output/'manifest.json').exists():
            previous=json.loads((output/'manifest.json').read_text())
            if previous['binding']!=binding or not previous['complete'] or len(previous['contexts'])!=3222:
                raise ProtocolViolation('Existing prepared evidence inputs are not the same original procedure')
            for record in previous['contexts'].values():
                if file_hash(Path(record['path']))!=record['sha256']:
                    raise ProtocolViolation('Original prepared context changed')
            return previous
        tokenizer=AutoTokenizer.from_pretrained(ROOT/'data/models/research/qwen3_1_7b',local_files_only=True)
        selector=PostSelector(bag);memo=PackingMemo(selector,tokenizer);records={}
        try:
            for author in range(1611):
                contexts=memo.author(author,rows[author])
                for kind,(fragments,cap,length) in contexts.items():
                    reference,reference_cap,reference_length=pack(selector,author,rows[author],tokenizer,kind=kind)
                    if (fragments,cap,length)!=(reference,reference_cap,reference_length):
                        raise ProtocolViolation('Memoized evidence packing differs from original context')
                    ident=fragments[0].author_id if fragments else 'empty-author-'+str(author)
                    signature=dict(source=source,messages=evidence_messages(ident,fragments,kind),
                        kind=kind,max_new_tokens=1024,do_sample=False,enable_thinking=False)
                    path=output/'contexts'/f'{author}-{kind}.json';path.parent.mkdir(exist_ok=True)
                    value=dict(author=author,author_index=author,rows=rows[author].tolist(),kind=kind,author_id=ident,
                        fragments=[f.payload() for f in fragments],post_token_cap=cap,max_prompt_tokens=length,
                        expected_generator_signature=signature)
                    if path.exists():
                        if json.loads(path.read_text())!=value:
                            raise ProtocolViolation('Existing prepared evidence context incompatible; do not overwrite')
                    else:atomic(path,value)
                    records[f'{author}-{kind}']=dict(path=str(path),sha256=file_hash(path),cache_key=digest(signature))
                if author%32==0:
                    atomic(output/'progress.json',dict(authors_prepared=author+1,total_authors=1611,
                        contexts_prepared=len(records),original_reference_contexts_matched=len(records)))
                    print(json.dumps(dict(prepared_evidence_author=author,contexts=len(records))),flush=True)
        finally:selector.close()
        manifest=dict(complete=True,scope='exact_original_E1_E2_CPU_context_preparation_not_LLM_generation',
            binding=binding,contexts=records,actual_authors=1611,actual_original_reference_contexts_matched=len(records),
            memoized_body_reads=memo.body_reads,original_body_read_requests=memo.requested_body_reads,
            memoized_encode_calls=memo.encode_calls,original_encode_requests=memo.requested_encode_calls,
            new_post_embeddings=0,LLM_inference_calls=0,target_labels_read=False,test_labels_available=False,
            elapsed_seconds=time.monotonic()-started)
        atomic(output/'manifest.json',manifest)
    return manifest


def obtain_response(generator,context):
    """Preserve the original one-format-retry total, including interrupted runs."""
    signature=context['expected_generator_signature'];key=digest(signature)
    path=generator.cache/(key+'.json');failed=generator.cache/(key+'.failed.json')
    fragments=[Fragment(context['author_id'],f['post_id'],f['body_sha256'],f['fragment_start'],f['fragment_text']) for f in context['fragments']]
    if path.exists() or not failed.exists():
        return generator.evidence(context['author_id'],fragments,context['kind'])
    saved=json.loads(failed.read_text())
    if saved['signature']!=signature or not 1<=len(saved['attempts'])<=2:
        raise ProtocolViolation('Original evidence failure belongs to another prompt or retry allowance')
    if len(saved['attempts'])==2:
        raise DependencyBlocked('Original evidence format retry already exhausted; preserve both attempts')
    # A previous process stopped after its first failed format attempt. Execute
    # only its remaining fixed retry, not another two-attempt search.
    raw,cost=generator.generate(signature['messages'],limit=2400,retry=True)
    attempts=saved['attempts']+[dict(raw=raw,**cost)]
    try:validate_evidence(raw,context['author_id'],fragments)
    except ProtocolViolation as error:
        atomic(failed,dict(signature=signature,attempts=attempts,error=str(error),previous_error=saved['error']))
        raise DependencyBlocked('Original evidence format retry failed; both attempts retained') from error
    result=dict(signature=signature,raw=raw,attempts=attempts,schema_valid=True,quality_review_complete=False)
    atomic(path,result);return result


def run(output):
    import torch
    check_frozen(json.loads((output/'manifest.json').read_text()));remaining(output.parent)
    study=output.parent;budget=Budget(study,phase='P08');spec=json.loads(SPEC.read_text())
    atomic(output/'usage_before_evidence.json',json.loads((study/'usage.json').read_text()))
    prepared=study/'evidence_contexts_v6'
    if not (prepared/'manifest.json').exists():prepare(prepared)
    with budget.measured('cpu'):
        roster,pilot,bag,rows,selection_binding=accepted_selection(study)
        source=asset_check();binding=preparation_binding(selection_binding,source)
        preparation=json.loads((prepared/'manifest.json').read_text())
        if preparation['binding']!=binding or not preparation['complete'] or len(preparation['contexts'])!=3222:
            raise ProtocolViolation('Prepared original evidence context source changed')
    folder=output/'generation';folder.mkdir(exist_ok=True)
    binding.update(prepared_context_manifest_sha256=file_hash(prepared/'manifest.json'))
    if (folder/'input_binding.json').exists() and json.loads((folder/'input_binding.json').read_text())!=binding:
        raise ProtocolViolation('Evidence producer context or numerical source changed')
    atomic(folder/'input_binding.json',binding)
    if (folder/'complete.json').exists() and (output/'evidence_generation.json').exists():
        return verify(output,persist=False)
    records={};samples=[];calls=[];failure=None
    order=pilot+[a for a in range(1611) if a not in pilot]
    pending=0
    for rec in preparation['contexts'].values():
        if not (folder/'cache'/(rec['cache_key']+'.json')).exists():pending+=1
    device='cuda' if pending else 'cpu'
    with budget.measured(device):
        generator=FrozenGenerator(ROOT/'data/models/research/qwen3_1_7b',spec['grids']['llm_revision'],folder/'cache',budget,load=bool(pending))
    started=time.monotonic();new_calls=0;new_seconds=0.
    try:
        for position,author in enumerate(order):
            with budget.measured(device):
                if position%32==0:
                    # The exact existing disk/Codex/elapsed check runs at each
                    # bounded32-author boundary, not redundantly per output.
                    remaining(study);check_frozen(json.loads((output/'manifest.json').read_text()))
                records[str(author)]={}
                for kind in ('E1','E2'):
                    prepared_record=preparation['contexts'][f'{author}-{kind}'];context_path=Path(prepared_record['path'])
                    if file_hash(context_path)!=prepared_record['sha256']:raise ProtocolViolation('Prepared source context changed')
                    context=json.loads(context_path.read_text());ident=context['author_id']
                    fragments=[Fragment(ident,f['post_id'],f['body_sha256'],f['fragment_start'],f['fragment_text']) for f in context['fragments']]
                    expected_path=folder/'cache'/(prepared_record['cache_key']+'.json');reused=expected_path.exists()
                    try:
                        if pending:torch.cuda.synchronize()
                        tick=time.monotonic();saved=obtain_response(generator,context)
                        if pending:torch.cuda.synchronize()
                        elapsed=time.monotonic()-tick
                    except DependencyBlocked as error:
                        failed=folder/'cache'/(prepared_record['cache_key']+'.failed.json')
                        failure=dict(author=author,kind=kind,error=str(error),
                            stop='original_single_format_retry_failed' if failed.exists() else 'technical_generation_stop',
                            failure_cache=str(failed) if failed.exists() else None,
                            failure_cache_sha256=file_hash(failed) if failed.exists() else None,
                            context=str(context_path),context_sha256=file_hash(context_path))
                        break
                    value=validate_evidence(saved['raw'],ident,fragments)
                    path=generator.cache/(digest(saved['signature'])+'.json')
                    calls.append(dict(author=author,kind=kind,path=str(path),sha256=file_hash(path),
                        context=str(context_path),context_sha256=file_hash(context_path),
                        actual_synchronized_seconds=elapsed,reused_existing_response=reused,observations=len(value['observations'])))
                    if not reused:new_calls+=1;new_seconds+=elapsed
                    records[str(author)][kind]=dict(raw=saved['raw'],fragments=[f.payload() for f in fragments],author_id=ident)
                    if author<1288:
                        body='\n'.join(f.text for f in fragments)
                        samples.extend(sample_record(f'{author}-{kind}-{j}',body,json.dumps(obs)) for j,obs in enumerate(value['observations']))
                if failure is not None:
                    break
                atomic(folder/'progress.json',dict(authors_completed=position+1,total=1611,last_author=author))
            if position==31:
                elapsed=time.monotonic()-started
                usage=json.loads((study/'usage.json').read_text());spent=usage['phase_spent']['P08'].get('gpu_hours',0)
                limit=next(p['budget']['gpu_hours'] for p in spec['phases'] if p['id']=='P08')
                estimate_remaining=(new_seconds/new_calls*max(0,pending-new_calls)/3600) if new_calls else None
                atomic(folder/'pilot.json',dict(authors=pilot,measured_seconds=elapsed,
                    actual_new_calls=new_calls,initial_pending_calls=pending,estimated_remaining_gpu_hours=estimate_remaining,
                    measured_shared_P08_gpu_hours=spent,original_P08_gpu_hours_limit=limit,
                    labels_used=False,target_metrics_computed=False))
                if estimate_remaining is not None and spent+estimate_remaining>limit:
                    failure=dict(stop='actual_pilot_forecasts_phase_budget_exhaustion',estimated_remaining_gpu_hours=estimate_remaining)
                    break
    finally:
        with budget.measured(device):
            del generator;gc.collect()
            if pending:torch.cuda.empty_cache()
    if failure is not None:
        atomic(folder/'branch_failure.json',dict(failure=failure,fallback='E0',existing_raw_failures_preserved=True))
        generated=dict(complete=True,branch_blocked=True,failure=failure,records={},samples=[])
    else:
        chosen=deterministic_sample(samples,200,'quality-evidence')
        if len(chosen)<200:
            generated=dict(complete=True,branch_blocked=True,failure='insufficient supported outputs for original200pair audit',records=records,samples=chosen)
        else:
            from experiments.research.audits import audit_samples,verify as verify_audit
            quality_dir=output/'quality';quality_dir.mkdir(exist_ok=True)
            from experiments.research.pipeline import write_samples
            write_samples(quality_dir/'samples.csv',chosen)
            if not (quality_dir/'audit.json').exists():audit_samples(chosen,quality_dir,study,'evidence',.9)
            verify_audit(quality_dir,study);quality=json.loads((quality_dir/'audit.json').read_text())
            generated=dict(complete=True,branch_blocked=not quality['quality_passed'],records=records,samples=chosen,
                quality=dict(samples='quality/samples.csv',annotations='quality/annotations.csv',audit='quality/audit.json',audit_sha256=file_hash(quality_dir/'audit.json')),
                quality_summary_sha256=file_hash(quality_dir/'audit.json'))
    generated['input_binding_sha256']=file_hash(folder/'input_binding.json')
    atomic(folder/'complete.json',generated);atomic(folder/'calls.json',calls)
    atomic(output/'evidence_generation.json',dict(complete=True,scope='original_E1_E2_generation_and_support_audit_not_predictive_P08',
        branch_blocked=generated['branch_blocked'],generation_complete_sha256=file_hash(folder/'complete.json'),
        calls_sha256=file_hash(folder/'calls.json'),original_selection_reused=True,
        original_generator_backend='eager',original_generator_batch_size=1,original_prompt_and_retry_unchanged=True,
        existing_questionnaire_responses_or_post_embeddings_regenerated=False,target_labels_read=False,test_labels_available=False,
        prepared_context_manifest_sha256=file_hash(prepared/'manifest.json'),
        original_reference_contexts_prepared_and_matched=preparation['actual_original_reference_contexts_matched'],
        original_support_threshold=.9,source_sha256=file_hash(__file__)))
    return verify(output)


def verify(output,persist=True):
    check_frozen(json.loads((output/'manifest.json').read_text()))
    proof=json.loads((output/'evidence_generation.json').read_text());folder=output/'generation'
    if (not proof['complete'] or proof['target_labels_read'] or proof['test_labels_available']
            or proof['source_sha256']!=file_hash(__file__)
            or file_hash(folder/'complete.json')!=proof['generation_complete_sha256']
            or file_hash(folder/'calls.json')!=proof['calls_sha256']):
        raise ProtocolViolation('Original evidence generation/provenance changed')
    roster,pilot,bag,rows,binding=accepted_selection(output.parent)
    generated=json.loads((folder/'complete.json').read_text())
    if generated['branch_blocked']!=proof['branch_blocked']:
        raise ProtocolViolation('Evidence branch status changed')
    if generated['input_binding_sha256']!=file_hash(folder/'input_binding.json'):
        raise ProtocolViolation('Evidence source binding changed')
    saved_binding=json.loads((folder/'input_binding.json').read_text())
    source=asset_check();expected_binding=preparation_binding(binding,source)
    if any(saved_binding.get(k)!=v for k,v in expected_binding.items()):
        raise ProtocolViolation('Evidence accepted source selection changed')
    prepared=output.parent/'evidence_contexts_v6'
    if file_hash(prepared/'manifest.json')!=proof['prepared_context_manifest_sha256'] or proof['prepared_context_manifest_sha256']!=saved_binding['prepared_context_manifest_sha256']:
        raise ProtocolViolation('Prepared source context manifest changed')
    preparation=json.loads((prepared/'manifest.json').read_text())
    calls=json.loads((folder/'calls.json').read_text());seen=set()
    from bigfive.post_embeddings import PostCorpus
    from experiments.research.inference.inventories import verify_context
    corpus=PostCorpus(ROOT/'data/features_v3/post_embeddings/inputs')
    samples=[]
    try:
      for call in calls:
        key=(call['author'],call['kind'])
        if key in seen:raise ProtocolViolation('Duplicate author/evidence output')
        seen.add(key)
        path=Path(call['path']);context=Path(call['context'])
        prepared_entry=preparation['contexts'][f"{call['author']}-{call['kind']}"]
        if (context.resolve()!=Path(prepared_entry['path']).resolve()
                or call['context_sha256']!=prepared_entry['sha256']
                or path.stem!=prepared_entry['cache_key']):
            raise ProtocolViolation('Evidence call is not bound to the exact original prepared context')
        if file_hash(path)!=call['sha256'] or file_hash(context)!=call['context_sha256']:
            raise ProtocolViolation('Evidence response or packed context changed')
        record=json.loads(context.read_text());saved=json.loads(path.read_text())
        fragments=[Fragment(record['author_id'],f['post_id'],f['body_sha256'],f['fragment_start'],f['fragment_text']) for f in record['fragments']]
        if (saved['signature']!=record['expected_generator_signature']
                or saved['signature']['source']!=source
                or saved['signature']['messages']!=evidence_messages(record['author_id'],fragments,call['kind'])
                or saved['signature']['kind']!=call['kind'] or record['author']!=call['author']
                or record['max_prompt_tokens']>2400 or record['post_token_cap']>2048):
            raise ProtocolViolation('Original evidence prompt, author or context cap changed')
        if record['rows']!=rows[call['author']].tolist():raise ProtocolViolation('Evidence selected rows differ from accepted original R3')
        if (not saved['schema_valid'] or not 1<=len(saved['attempts'])<=2
                or saved['attempts'][-1]['raw']!=saved['raw']
                or any(c['input_tokens']>2400 or c['output_tokens']>1024 for c in saved['attempts'])):
            raise ProtocolViolation('Original evidence schema, context or retry limits changed')
        verify_context(corpus,record,call['author'],roster[call['author']]['username'])
        value=validate_evidence(saved['raw'],record['author_id'],fragments)
        if call['author']<1288:
            body='\n'.join(f.text for f in fragments)
            samples.extend(sample_record(f"{call['author']}-{call['kind']}-{j}",body,json.dumps(obs)) for j,obs in enumerate(value['observations']))
    finally:corpus.close()
    if not generated['branch_blocked'] and seen!={(a,k) for a in range(1611) for k in ('E1','E2')}:
        raise ProtocolViolation('Nonblocked evidence branch lacks original authors')
    if not generated['branch_blocked'] and 'quality' not in generated:
        raise ProtocolViolation('Evidence branch cannot pass without its original support audit')
    if 'quality' in generated:
        from experiments.research.audits import verify as verify_audit
        verify_audit(output/'quality',output.parent)
        audit_path=output/'quality/audit.json';audit=json.loads(audit_path.read_text())
        if (file_hash(audit_path)!=generated['quality_summary_sha256']
                or audit['quality_threshold']!=.9 or audit['samples']!=200
                or generated['branch_blocked']==audit['quality_passed']):
            raise ProtocolViolation('Original evidence support threshold or decision changed')
        chosen=deterministic_sample(samples,200,'quality-evidence')
        if generated['samples']!=chosen or len(chosen)!=200:
            raise ProtocolViolation('Original200 training-only evidence audit pairs changed')
        import csv
        from collections import Counter
        with (output/'quality/samples.csv').open() as stream:actual_samples=list(csv.DictReader(stream))
        if actual_samples!=chosen:raise ProtocolViolation('Auditors received different source observations')
        with (output/'quality/annotations.csv').open() as stream:annotations=list(csv.DictReader(stream))
        sample_map={r['sample_id']:r for r in chosen};confidence={}
        for reviewer in sorted({r['reviewer'] for r in annotations}):
            decisions=[r for r in annotations if r['reviewer']==reviewer]
            cached={file_hash(p):p for p in (output/'quality'/reviewer).glob('*.json')}
            if len(decisions)!=200:raise ProtocolViolation('Original200 actual votes per reviewer required')
            for decision in decisions:
                original=json.loads(cached[decision['response_sha256']].read_text())
                sample=sample_map[decision['sample_id']]
                expected=dict(task='evidence',text=sample['body'],proposal=sample['proposal'])
                if json.loads(original['signature']['messages'][1]['content'])!=expected:
                    raise ProtocolViolation('Evidence auditor did not receive exact original observation/text')
            confidence[reviewer]=dict(actual_votes=len(decisions),confidence_counts=dict(Counter(r['confidence'] for r in decisions)))
        audit_summary=dict(actual_training_samples=200,actual_model_votes=len(annotations),actual_per_reviewer=confidence,
            confidence_is_model_self_report_not_human_validation=True)
    else:audit_summary=None
    failure=generated.get('failure')
    if isinstance(failure,dict) and failure.get('failure_cache'):
        path=Path(failure['failure_cache']);context=Path(failure['context'])
        if file_hash(path)!=failure['failure_cache_sha256'] or file_hash(context)!=failure['context_sha256']:
            raise ProtocolViolation('Original failed evidence attempts changed')
        failed=json.loads(path.read_text());packed=json.loads(context.read_text())
        if failed['signature']!=packed['expected_generator_signature'] or len(failed['attempts'])!=2:
            raise ProtocolViolation('Exactly the two original failed format attempts must be retained')
    before=json.loads((output/'usage_before_evidence.json').read_text());after=json.loads((output.parent/'usage.json').read_text())
    if before['created']!=after['created'] or before['limits']!=after['limits']:
        raise ProtocolViolation('Original evidence cumulative resource ledger reset or limits changed')
    if persist:atomic(output/'usage_after_evidence.json',after)
    proof['actual_verification_summary']=dict(original_authors=1611,actual_successful_calls_verified=len(calls),
        actual_failure_branch=generated['branch_blocked'],original_strict_schema_citations_and_retry_preserved=True,
        actual_support_audit=audit_summary,
        actual_original_selection_owners_and_counts_checked=1611,raw_failure_artifacts_preserved=True,
        no_new_model_training_or_generation_in_verifier=True,test_labels_available=False,
        actual_shared_global_spending=after['spent'],actual_shared_P08_spending=after['phase_spent']['P08'],
        shared_ledger_not_isolated_extraction_cost=True)
    remaining(output.parent)
    if persist:atomic(output/'evidence_generation.json',proof)
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','verify']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value={'prepare':prepare,'run':run,'verify':verify}[args.action](args.output.resolve())
    print(json.dumps(dict(complete=value['complete'],branch_blocked=value.get('branch_blocked'),scope=value.get('scope'))))
