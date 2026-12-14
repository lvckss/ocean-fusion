"""Versioned C1 construction after the preregistered blinded corpus quality gate."""
import csv
import json
from pathlib import Path

from bigfive.corpus import normalize,result_flags
from experiments.autonomy.run import atomic
from experiments.research.protocol import (ProtocolViolation,DependencyBlocked,file_hash,require_review)


def corpus_review_gate(batch,audit=None):
    batch=Path(batch);manifest=json.loads((batch/'manifest.json').read_text())
    if file_hash(batch/'samples.csv')!=manifest['sample_sha256']:
        raise ProtocolViolation('Corpus sample changed after supervisor verification')
    with (batch/'samples.csv').open() as f:samples=list(csv.DictReader(f))
    audit=Path(audit) if audit is not None else batch.parent.parent/'corpus_audit_v3'
    if not (audit/'audit.json').exists():raise DependencyBlocked('Two-model corpus audit not complete')
    from experiments.research.audits import verify
    verify(audit,batch.parent.parent)
    with (audit/'annotations.csv').open() as f:annotations=list(csv.DictReader(f))
    expected={r['sample_id']:r for r in samples};seen={}
    for r in annotations:
        if r['reviewer_kind']!='llm':raise ProtocolViolation('Automatic audit mislabeled as human')
        if r['sample_id'] not in expected or r['body_sha256']!=expected[r['sample_id']]['body_sha256']:
            raise ProtocolViolation('Annotation refers to different text')
        if r['supported'] not in ('yes','no') or r['explicit_bigfive'] not in ('yes','no'):
            raise DependencyBlocked('Corpus annotations are incomplete')
        rows=seen.setdefault(r['reviewer'],{})
        if not r['reviewer'] or r['sample_id'] in rows:raise ProtocolViolation('Missing reviewer identity or duplicate review')
        rows[r['sample_id']]=r
    if len(seen)!=2 or any(set(rows)!=set(expected) for rows in seen.values()):
        raise DependencyBlocked('Exactly two complete independent corpus reviews required')
    for ident in expected:
        decisions={(rows[ident]['supported'],rows[ident]['explicit_bigfive']) for rows in seen.values()}
        # Discrepancies remain in the audit; never wait for human adjudication.
    for ident,row in expected.items():
        decisions=[r[ident] for r in seen.values()]
        if row['group']=='retained' and all(r['explicit_bigfive']=='yes' and r['confidence']=='high' and r['uncertain']=='no' for r in decisions):
            raise ProtocolViolation('Both models flag an unambiguous Big Five disclosure in C0; technical leakage stop')
    proposed=[r for r in samples if r['group'] in ('broad_exclusion','mbti_restorable')]
    proposed_ids={r['sample_id'] for r in proposed}
    quality=require_review(proposed,[r for r in annotations if r['sample_id'] in proposed_ids],.95)
    quality.update(all_sample_size=len(samples),annotations_sha256=file_hash(audit/'annotations.csv'),
                   c1_allowed=quality['quality_passed'],audit_sha256=file_hash(audit/'audit.json'))
    return quality


def build_c1(root,batch,destination):
    root,batch,destination=Path(root),Path(batch),Path(destination)
    quality=corpus_review_gate(batch)
    if not quality['c1_allowed']:raise DependencyBlocked('C1 automated consensus below .95; registered C0 fallback')
    if destination.exists():raise ProtocolViolation('C1 destination must be new; never overwrite a corpus')
    source_hashes={str(p.relative_to(root)):file_hash(p) for p in
        [root/'data/posts_v2.csv',root/'data/processed_v2/excluded_posts.csv',root/'data/processed_v3/posts_clean.csv',
         root/'data/processed_v3/excluded_results.csv']}
    candidates={}
    with (root/'data/processed_v2/excluded_posts.csv').open() as f:
        for r in csv.DictReader(f):
            if r['reason'] in ('trait_mention','big_five_mention','assessment_result_url'):
                candidates[int(r['source_post_id'])]=r['reason']
    with (root/'data/processed_v3/excluded_results.csv').open() as f:
        forbidden={int(r['source_post_id']) for r in csv.DictReader(f)}
    destination.mkdir(parents=True)
    csv.field_size_limit(10**8);restored=0;kept=0;counts={}
    with (root/'data/posts_v2.csv').open(newline='') as raw, \
         (root/'data/processed_v3/posts_clean.csv').open(newline='') as baseline, \
         (destination/'posts_clean.csv').open('w',newline='') as out, \
         (destination/'restored_posts.csv').open('w',newline='') as audit:
        clean=iter(csv.DictReader(baseline));current=next(clean,None)
        writer=csv.DictWriter(out,fieldnames=['source_post_id','username','body']);writer.writeheader()
        review=csv.DictWriter(audit,fieldnames=['source_post_id','username','previous_reason']);review.writeheader()
        for ident,row in enumerate(csv.DictReader(raw),1):
            addition=None
            if current is not None and ident==int(current['source_post_id']):
                addition=current;current=next(clean,None);kept+=1
            elif ident in candidates and ident not in forbidden and not result_flags(row['body']):
                body,_,_=normalize(row['body'])
                if body.strip():
                    addition={'source_post_id':ident,'username':row['username'],'body':body}
                    restored+=1;review.writerow({'source_post_id':ident,'username':row['username'],'previous_reason':candidates[ident]})
            if addition:
                if ident in forbidden:raise ProtocolViolation('Confirmed explicit result restored')
                writer.writerow(addition);counts[row['username']]=counts.get(row['username'],0)+1
        if current is not None:raise ProtocolViolation('Raw and C0 post IDs inconsistent')
    expected=json.loads((root/'data/processed_v3/summary.json').read_text())['clean_posts']
    if kept!=expected:raise ProtocolViolation('C0 posts were lost during C1 construction')
    atomic(destination/'manifest.json',{'complete':True,'version':'C1-restored-v1','source_hashes':source_hashes,
        'quality_gate':quality,'c0_posts_preserved':kept,'restored_posts':restored,
        'body_and_order_of_C0_preserved':True,'label_blind':True,'post_counts':counts,
        'posts_sha256':file_hash(destination/'posts_clean.csv'),'confirmed_results_restored':0})
    return destination
