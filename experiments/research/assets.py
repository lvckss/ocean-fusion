"""Pinned generator assets and synthetic inference check; no corpus inference or fits."""
import argparse
import json
from pathlib import Path
import time

from experiments.autonomy.run import atomic
from experiments.research.protocol import ROOT,SPEC,Budget,DependencyBlocked,ProtocolViolation,file_hash

MODEL=ROOT/'data/models/research/qwen3_1_7b'


def download(output):
    from huggingface_hub import snapshot_download
    grids=json.loads(SPEC.read_text())['grids']
    destination=snapshot_download(repo_id=grids['llm_checkpoint'],revision=grids['llm_revision'],local_dir=MODEL,
        allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'],max_workers=2)
    files={str(p.relative_to(MODEL)):file_hash(p) for p in sorted(MODEL.rglob('*'))
           if p.is_file() and '.cache' not in p.parts and p.name!='source.json'}
    if not any(name.endswith('.safetensors') for name in files):raise DependencyBlocked('Generator weights absent')
    source={'repo':grids['llm_checkpoint'],'revision':grids['llm_revision'],'files':files,
            'download_method':'pinned_snapshot_local_directory','bytes':sum((MODEL/name).stat().st_size for name in files)}
    atomic(MODEL/'source.json',source)
    atomic(output/'download.json',{'complete':True,'scope':'pinned_generator_assets_only',
           'model_directory':str(MODEL),'revision':source['revision'],'bytes':source['bytes'],
           'source_sha256':file_hash(MODEL/'source.json'),'post_encoders_executed':False,
           'corpus_inference':False,'research_fits':0})


def smoke(output):
    from experiments.research.generation import FrozenGenerator,Fragment
    from experiments.research.questionnaires import Inventory,parse_response
    registry=ROOT/'experiments/results/research_bigfive_v1/inputs'
    data=json.loads((registry/'bfi2-60.json').read_text())
    inv=Inventory(**data)
    fragment=Fragment.from_body('synthetic-author',1,'I often draw and paint. I prefer spending weekends with a few close friends.')
    budget=Budget(output.parent)
    with budget.measured('cuda'):
        model=FrozenGenerator(MODEL,json.loads(SPEC.read_text())['grids']['llm_revision'],output/'synthetic_generation',budget)
        answer=model.answer(inv,[fragment])
    # Independent verifier probes: even a model-produced, valid JSON must fail
    # after its item IDs or support IDs are corrupted. No output is repaired.
    raw=json.loads(answer['raw'])
    rejected=[]
    for kind in ('item_id','support_id'):
        bad=json.loads(answer['raw'])
        if kind=='item_id':bad['item_ids'][0]=True
        else:bad['responses'][0]=3;bad['support_ids'][0]=[999999999]
        try:parse_response(json.dumps(bad),inv,{1})
        except ProtocolViolation:rejected.append(kind)
    if len(rejected)!=2:raise ProtocolViolation('Strict parser negative controls failed')
    prompt_document=ROOT/'docs/autonomy/research/PROMPTS.md'
    expected=json.loads(SPEC.read_text())['grids']['prompt_source_hashes'][str(prompt_document.relative_to(ROOT))]
    if file_hash(prompt_document)!=expected:raise ProtocolViolation('Literal prompt source changed')
    callback_calls=sum(a.get('structured_callback_calls',0) for a in answer['attempts'])
    if json.loads(SPEC.read_text())['grids'].get('llm_structured_decoder') and callback_calls<=0:
        raise ProtocolViolation('No proof of structured decoding before token selection')
    from experiments.research.verify import remaining
    atomic(output/'smoke.json',{'complete':True,'scope':'synthetic_inference_only','corpus_used':False,
           'synthetic_author':True,'inventory':'bfi2-60','items':60,'schema_valid':answer['schema_valid'],
           'quality_review_complete':False,'scientific_phase_accepted':False,
           'structured_decoder':json.loads(SPEC.read_text())['grids'].get('llm_structured_decoder'),
           'structured_callback_calls':callback_calls,
           'grammar_source_sha256':file_hash(ROOT/'experiments/research/structured.py'),
           'generator_source_sha256':file_hash(ROOT/'experiments/research/generation.py'),
           'parser_source_sha256':file_hash(ROOT/'experiments/research/questionnaires.py'),
           'strict_parser_negative_controls_rejected':rejected,
           'response_cardinality':{k:len(raw[k]) for k in ('item_ids','responses','support_ids')},
           'model_repo':model.source['repo'],'model_revision':model.source['revision'],
           'model_manifest_sha256':file_hash(MODEL/'source.json'),
           'literal_prompt_document_sha256':expected,
           'do_sample':False,'enable_thinking':False,'output_token_limit':1024,
           'global_budget_remaining':remaining(output.parent),
           'generation_cost':[ {k:a[k] for k in ('input_tokens','output_tokens','peak_vram_reserved_bytes')} for a in answer['attempts']],
           'test_labels_used':False,'post_encoders_executed':False,'research_fits':0})


def verify(output,name):
    data=json.loads((output/(name+'.json')).read_text())
    if data['complete'] is not True:raise ProtocolViolation('Incomplete asset evidence')
    if name=='download':
        if data['source_sha256']!=file_hash(MODEL/'source.json'):raise ProtocolViolation('Generator source manifest changed')
        source=json.loads((MODEL/'source.json').read_text())
        for path,sha in source['files'].items():
            if file_hash(MODEL/path)!=sha:raise ProtocolViolation('Generator asset corrupted')
    elif name=='smoke':
        if data['corpus_used'] or data['scientific_phase_accepted'] or not data['schema_valid']:
            raise ProtocolViolation('Synthetic inference cannot certify scientific quality')
        required={'structured_callback_calls','strict_parser_negative_controls_rejected','model_revision',
                  'literal_prompt_document_sha256','global_budget_remaining','response_cardinality'}
        if not required<=set(data):raise ProtocolViolation('Insufficient structured smoke proof')
        if data['structured_callback_calls']<=0 or data['strict_parser_negative_controls_rejected']!=['item_id','support_id']:
            raise ProtocolViolation('Grammar or strict parser proof absent')
        grids=json.loads(SPEC.read_text())['grids']
        if data['model_repo']!=grids['llm_checkpoint'] or data['model_revision']!=grids['llm_revision']:
            raise ProtocolViolation('Model changed')
        if data['do_sample'] or data['enable_thinking'] or data['output_token_limit']!=1024:
            raise ProtocolViolation('Decoding limits changed')
        if any(v!=60 for v in data['response_cardinality'].values()):raise ProtocolViolation('Incomplete response arrays')
        for field,path in [('grammar_source_sha256','experiments/research/structured.py'),
                           ('generator_source_sha256','experiments/research/generation.py'),
                           ('parser_source_sha256','experiments/research/questionnaires.py'),
                           ('literal_prompt_document_sha256','docs/autonomy/research/PROMPTS.md')]:
            if data[field]!=file_hash(ROOT/path):raise ProtocolViolation('Smoke proof refers to different code/prompts')
        if data['model_manifest_sha256']!=file_hash(MODEL/'source.json'):raise ProtocolViolation('Model manifest changed')
        from experiments.research.verify import remaining
        remaining(output.parent)
    print(json.dumps({'verified':name,'scope':data['scope']}))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['download','smoke','verify'])
    p.add_argument('--name',choices=['download','smoke']);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    if args.action=='verify':verify(output,args.name)
    elif args.action=='smoke':smoke(output)
    else:
        with Budget(output.parent).measured('cpu'):download(output)

if __name__=='__main__':main()
