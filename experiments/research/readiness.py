"""Real preparation jobs and deterministic verifiers for the existing supervisor.

Preparation completion is not scientific completion. Missing automatic audit evidence
remain dependencies; no phase is accepted merely because its sample was built.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.autonomy.run import atomic
from experiments.research.features import prepare_corpus_review
from experiments.research.protocol import (ROOT, SPEC, ProtocolViolation, DependencyBlocked,
                                          Budget, array_hash, file_hash, validate_dataset)


def inventory(output):
    import torch
    from experiments.semantic_mil.engine import load_protocol
    from experiments.semantic_mil.analysis import validate_embeddings
    from experiments.semantic_mil.report import ExistingEnsemble
    output.mkdir(parents=True, exist_ok=True)
    data = validate_dataset()
    if not torch.cuda.is_available():
        raise DependencyBlocked('CUDA unavailable in this execution environment; no silent CPU fallback')
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory < 4*1024**3:
        raise DependencyBlocked('Insufficient GPU for the frozen generator')
    embedding_proof = output/'embedding_integrity.json'
    validate_embeddings(ROOT,ROOT/'data/features_v3/post_embeddings',data['authors'],embedding_proof)
    ensemble = ExistingEnsemble(ROOT,data,load_protocol())
    calibration = []
    for fold in range(5):
        fit,valid=np.flatnonzero(data['folds']!=fold),np.flatnonzero(data['folds']==fold)
        checked=ensemble.calibration(fold,fit,valid)
        calibration.append({'fold':fold,'train':len(fit),'valid':len(valid),
                            'meta_folds':np.bincount(checked['meta_folds']).tolist()})
    prepared_sources={}
    for folder in ('bigfive','experiments/semantic_mil','experiments/joint_fusion','experiments/research'):
        for path in sorted((ROOT/folder).glob('*.py')):
            prepared_sources[str(path.relative_to(ROOT))]=file_hash(path)
    atomic(output/'inventory.json',{'complete':True,'scope':'technical_preparation_only',
        'authors_train':len(data['train']),'authors_test':len(data['test']),
        'observed_labels':int(np.isfinite(data['y']).sum()),
        'folds_sha256':array_hash(data['folds']),'mask_sha256':array_hash(np.isfinite(data['y'])),
        'embedding_integrity_sha256':file_hash(embedding_proof),'calibrations':calibration,
        'gpu':{'name':gpu.name,'total_bytes':gpu.total_memory,
               'allowed_peak_reserved_bytes':min(10*1024**3,int(.85*gpu.total_memory))},
        'source_hashes':prepared_sources,'test_labels_absent':True,'external_scores_released':False,
        'post_encoders_executed':False,'research_fits_executed':0,
        'pending':['Corpus quality: two distinct blinded LLM reviewers','MBTI rule precision review',
                   'LLM evidence and questionnaire double review','Remaining phase bindings before full A',
                   'Q2/Q3 implementation prohibited until Q1 comparison complete']})


def guards(output):
    logs={}
    for pattern in ('test_research.py','test_semantic_mil.py','test_joint_fusion.py','test_autonomy.py'):
        log=output/(pattern+'.log')
        with log.open('w') as stream:
            result=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p',pattern,'-v'],
                                  cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=300)
        if result.returncode:
            raise ProtocolViolation(f'Isolation/checkpoint/supervisor tests failed: {pattern}')
        logs[pattern]=file_hash(log)
    atomic(output/'guards.json',{'complete':True,'scope':'synthetic_scientific_guards',
        'logs':logs,'real_data_used_by_tests':False,'outer_score_selection':False,
        'post_encoders_executed':False,'remaining_phase_verifiers_implemented':False})


def review(output):
    manifest=prepare_corpus_review(ROOT,output/'corpus_review')
    atomic(output/'review_batch.json',{'complete':True,'scope':'blinded_training_review_batch_only',
        'samples':manifest['sample_size'],'manifest_sha256':file_hash(output/'corpus_review/manifest.json'),
        'human_review_complete':False,'scientific_phase_P01_accepted':False,
        'full_contract_A_ready':False,'test_text_in_batch':False,'labels_in_batch':False,
        'next_required_action':'Run the preregistered double LLM audit over the unchanged original samples.csv; human review is optional',
        'external_scores_released':False})


def verify(output,name):
    data=validate_dataset()
    file={'inventory':'inventory.json','guards':'guards.json','review':'review_batch.json'}[name]
    proof=json.loads((output/file).read_text())
    if proof.get('complete') is not True:
        raise ProtocolViolation('Incomplete technical-preparation evidence')
    if name=='inventory':
        if proof['folds_sha256']!=array_hash(data['folds']) or proof['mask_sha256']!=array_hash(np.isfinite(data['y'])):
            raise ProtocolViolation('Folds or masks changed')
        if proof['embedding_integrity_sha256']!=file_hash(output/'embedding_integrity.json'):
            raise ProtocolViolation('Embedding-integrity receipt changed')
        for source,digest in proof['source_hashes'].items():
            if file_hash(ROOT/source)!=digest:raise ProtocolViolation('Source changed')
    elif name=='guards':
        for filename,digest in proof['logs'].items():
            if file_hash(output/(filename+'.log'))!=digest:raise ProtocolViolation('Test log changed')
    elif name=='review':
        manifest=json.loads((output/'corpus_review/manifest.json').read_text())
        if file_hash(output/'corpus_review/samples.csv')!=manifest['sample_sha256']:
            raise ProtocolViolation('Blinded review batch changed')
        if proof['scientific_phase_P01_accepted'] or proof['full_contract_A_ready']:
            raise ProtocolViolation('Preparing a review batch cannot complete the scientific phase')
        if manifest['sample_size']!=proof['samples'] or not manifest['train_only'] or manifest['labels_used']:
            raise ProtocolViolation('Invalid or unblinded corpus sample')
        with (output/'corpus_review/samples.csv').open() as stream:
            samples=list(csv.DictReader(stream))
        if len(samples)!=proof['samples'] or len({r['sample_id'] for r in samples})!=len(samples):
            raise ProtocolViolation('Invalid sample coverage')
    print(json.dumps({'verified':name,'scope':proof['scope']},ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['inventory','guards','review','verify'])
    p.add_argument('--name',choices=['inventory','guards','review'])
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    budget=Budget(output.parent)
    if args.action=='verify':
        verify(output,args.name)
    else:
        with budget.measured('cpu'):
            {'inventory':inventory,'guards':guards,'review':review}[args.action](output)

if __name__=='__main__':main()
