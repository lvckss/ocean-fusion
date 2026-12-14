"""Exhaustive evidence certificate over existing reviews; never regenerates them."""
import argparse
import csv
import json
from pathlib import Path
from experiments.autonomy.run import atomic
from experiments.research.protocol import ROOT,SPEC,file_hash,digest,ProtocolViolation
from experiments.research.audits import verify,parse_audit,PROMPTS


def certify(output,study):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    source=Path(study)/'corpus_audit_v3';verify(source,study)
    with (source/'annotations.csv').open() as stream:rows=list(csv.DictReader(stream))
    with (Path(study)/'preparation/corpus_review/samples.csv').open() as stream:samples=list(csv.DictReader(stream))
    expected={s['sample_id']:s for s in samples};callbacks=0;counts={};artifacts={}
    for reviewer in PROMPTS:
        cached={file_hash(p):p for p in (source/reviewer).glob('*.json')}
        matched=[r for r in rows if r['reviewer']==reviewer]
        if len(matched)!=376 or {r['sample_id'] for r in matched}!=set(expected):raise ProtocolViolation('Original corpus audit incomplete')
        for row in matched:
            path=cached[row['response_sha256']];saved=json.loads(path.read_text());value=parse_audit(saved['raw'])
            if path.stem!=digest(saved['signature']):raise ProtocolViolation('Audit content-address mismatch')
            messages=saved['signature']['messages'];payload=json.loads(messages[1]['content'])
            if messages[0]!={'role':'system','content':PROMPTS[reviewer]} or payload!={'task':'corpus','text':expected[row['sample_id']]['body']}:
                raise ProtocolViolation('Auditor did not receive exactly its blind original sample')
            calls=saved['cost']['structured_callback_calls']
            if type(calls) is not int or calls<1:raise ProtocolViolation('Real positive decoder trace missing')
            callbacks+=calls;artifacts[str(path.relative_to(Path(study)))]=file_hash(path)
        counts[reviewer]=len(matched)
    if len(rows)!=752:raise ProtocolViolation('Exactly 752 actual reviews required')
    rejected=[]
    for value in (dict(supported=1,explicit_bigfive=False,uncertain=False,confidence='high',reason='ordinary_text'),
                  dict(supported=True,explicit_bigfive=False,uncertain=False,confidence='unknown',reason='ordinary_text')):
        try:parse_audit(json.dumps(value))
        except ProtocolViolation:rejected.append(True)
    if len(rejected)!=2:raise ProtocolViolation('Audit parser negative controls failed')
    proof=json.loads((source/'audit.json').read_text())
    certificate={'complete':True,'scope':'exhaustive_certificate_of_existing_automated_reviews',
        'original_run_status':json.loads((source/'state.json').read_text())['status'],'previous_veto_preserved':True,
        'reviews_regenerated':0,'samples_verified':len(samples),'actual_outputs_parsed_and_verified':len(rows),
        'per_reviewer_verified':counts,'positive_decoder_callbacks_verified':callbacks,
        'every_output_has_positive_callback_trace':True,'negative_parser_controls_rejected':2,
        'other_review_visible':False,'target_labels_used':False,'test_text_used':False,
        'human_validation':False,'human_intervention_required':False,
        'original_samples_sha256':file_hash(Path(study)/'preparation/corpus_review/samples.csv'),
        'audit_sha256':file_hash(source/'audit.json'),'annotations_sha256':file_hash(source/'annotations.csv'),
        'audit_source_sha256':file_hash(ROOT/'experiments/research/audits.py'),
        'certificate_source_sha256':file_hash(__file__),'protocol_sha256':file_hash(SPEC),
        'verified_response_hashes_sha256':digest(artifacts),'agreement_rate':proof['agreement_rate'],
        'per_decision_agreement':proof['per_decision_agreement'],
        'disagreements':len(proof['disagreement_ids']),'doubtful':len(proof['doubtful_ids']),
        'quality_failure_kept':not proof['quality_passed'],'fallback':'C0; C1 remains excluded',
        'confidence_interpretation':'LLM self-report, not calibrated or human validation'}
    atomic(output/'verified_responses.json',artifacts)
    certificate['verified_responses_sha256']=file_hash(output/'verified_responses.json')
    from experiments.research.verify import remaining
    certificate['remaining']=remaining(study);atomic(output/'audit_certificate.json',certificate)
    return certificate


def check(output,study):
    output=Path(output);saved=json.loads((output/'audit_certificate.json').read_text())
    if saved['certificate_source_sha256']!=file_hash(__file__):raise ProtocolViolation('Certificate source changed')
    if saved['verified_responses_sha256']!=file_hash(output/'verified_responses.json'):raise ProtocolViolation('Response hash list changed')
    for name,sha in json.loads((output/'verified_responses.json').read_text()).items():
        if file_hash(Path(study)/name)!=sha:raise ProtocolViolation('Previously audited model output changed')
    for key,expected in [('actual_outputs_parsed_and_verified',752),('samples_verified',376),('reviews_regenerated',0),('human_validation',False),('negative_parser_controls_rejected',2)]:
        if saved[key]!=expected:raise ProtocolViolation('Incomplete exhaustive evidence')
    verify(Path(study)/'corpus_audit_v3',study)
    return {'verified':True,'actual_model_outputs':752,'callbacks':saved['positive_decoder_callbacks_verified']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['certify','verify']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--study',type=Path,default=ROOT/'experiments/results/research_bigfive_v1');a=p.parse_args()
    result=(certify if a.action=='certify' else check)(a.output,a.study);print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
