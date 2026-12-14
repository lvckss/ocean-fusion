"""Scientific result gates; readiness batches never count as completed experiments."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.autonomy.run import check_frozen
from experiments.research.protocol import (ROOT,SPEC,ProtocolViolation,DependencyBlocked,
                                         file_hash,array_hash,validate_dataset)
from experiments.research.corpus_variant import corpus_review_gate


def remaining(study):
    study=Path(study);spec=json.loads(SPEC.read_text())['budget']
    usage=json.loads((study/'usage.json').read_text())
    if usage['limits']!=spec:raise ProtocolViolation('Cross-contract global limits changed')
    seconds=spec['elapsed_seconds_max']-(time.time()-usage['created'])
    calls=0
    for path in study.glob('*/state.json'):
        calls+=json.loads(path.read_text()).get('codex_calls',0)
    if seconds<=0 or calls>spec['codex_calls_max']:raise DependencyBlocked('Cross-contract time/Codex budget exhausted')
    byte_count=sum(p.stat().st_size for p in study.rglob('*') if p.is_file() and not p.is_symlink())
    for generator in (ROOT/'data/models/research').glob('*/source.json'):
        byte_count+=json.loads(generator.read_text())['bytes']
    if byte_count>spec['new_disk_gib_max']*1024**3:raise DependencyBlocked('Study new disk budget exhausted')
    return {'seconds':int(seconds),'codex_calls':spec['codex_calls_max']-calls,
            'gpu_hours':spec['gpu_hours_max']-usage['spent'].get('gpu_hours',0),
            'cpu_job_hours':spec['cpu_job_hours_max']-usage['spent'].get('cpu_job_hours',0),
            'fits_recorded':usage['spent'].get('fits',0),'disk_bytes':byte_count,
            'input_tokens':spec['llm_input_tokens_max']-usage['spent'].get('input_tokens',0),
            'output_tokens':spec['llm_output_tokens_max']-usage['spent'].get('output_tokens',0)}


def verify_predictions(predictions,receipts,y,folds):
    if predictions.shape!=y.shape or not np.isfinite(predictions).all() or np.any((predictions<0)|(predictions>100)):
        raise ProtocolViolation('Invalid or missing author-by-five prediction')
    if receipts['outer_scores_released'] is not False or len(receipts['folds'])!=5:
        raise ProtocolViolation('Outer scores were released before final evaluation or folds missing')
    if receipts['folds_sha256']!=array_hash(folds) or receipts['mask_sha256']!=array_hash(np.isfinite(y)):
        raise ProtocolViolation('Original folds/masks not preserved')
    seen=set()
    for receipt in receipts['folds']:
        fold=receipt['outer_fold'];fit=np.flatnonzero(folds!=fold);valid=np.flatnonzero(folds==fold)
        if fold in seen:raise ProtocolViolation('Duplicate outer fold')
        seen.add(fold)
        if receipt['train_ids']!=fit.tolist() or receipt['valid_ids']!=valid.tolist():
            raise ProtocolViolation('Outer fit/prediction identity mismatch')
        audit=receipt['fit_audit']
        if audit['fit_ids']!=fit.tolist() or audit['fit_target_sha256']!=array_hash(y[fit]) or audit['fit_mask_sha256']!=array_hash(np.isfinite(y[fit])):
            raise ProtocolViolation('Fit labels/masks do not belong exclusively to outer train')
    return True


def scientific_phase(run,phase):
    """Fail closed on absent methods, results, review gates, or complementarity."""
    run=Path(run);data=validate_dataset();remaining(run.parent)
    manifest=json.loads((run/'manifest.json').read_text());check_frozen(manifest)
    path=run/'phases'/phase/'receipt.json'
    if not path.exists():raise DependencyBlocked('Scientific phase receipt absent')
    receipt=json.loads(path.read_text())
    specification=json.loads(SPEC.read_text())
    if not set(specification['evidence_required_keys'])<=set(receipt):
        raise ProtocolViolation('Required scientific receipt fields missing')
    if receipt['protocol_hash']!=file_hash(SPEC):
        raise ProtocolViolation('Scientific receipt refers to another protocol')
    if receipt['folds_sha256']!=array_hash(data['folds']) or receipt['mask_sha256']!=array_hash(np.isfinite(data['y'])):
        raise ProtocolViolation('Scientific receipt folds or masks changed')
    for test in ('outer_label_mutation','heldout_text_fit_isolation'):
        evidence=receipt['leakage_tests'].get(test)
        if not isinstance(evidence,dict) or evidence.get('passed') is not True:
            raise ProtocolViolation('Missing executable leakage-test evidence: '+test)
        log=run/evidence['log']
        if file_hash(log)!=evidence['log_sha256']:
            raise ProtocolViolation('Leakage-test log changed')
        required_name={'outer_label_mutation':'test_outer_label_mutation_cannot_change_selection_or_predictions',
                       'heldout_text_fit_isolation':'test_heldout_text_does_not_fit_transform_or_rbf_median'}[test]
        if not any(required_name in line and line.rstrip().endswith('... ok') for line in log.read_text().splitlines()):
            raise ProtocolViolation('Required mutation test not actually executed successfully')
        if not evidence.get('source_hashes') or any(file_hash(ROOT/name)!=sha for name,sha in evidence['source_hashes'].items()):
            raise ProtocolViolation('Leakage tests do not bind current code')
    if not receipt['dependency_receipts']:
        raise DependencyBlocked('No accepted prerequisite receipt')
    for dependency in receipt['dependency_receipts'].values():
        dep_run=Path(dependency['run']);dep_state=json.loads((dep_run/'state.json').read_text())
        accepted=dep_state.get('done',{}).get(dependency['task'])
        if accepted is None or accepted['evidence_sha256']!=file_hash(dep_run/dependency['evidence']):
            raise DependencyBlocked('Prerequisite not accepted by its supervisor')
    # Quality annotations are mandatory evidence, not a boolean from a trainer.
    if phase in ('P02','P04','P08','P09a'):
        from experiments.research.protocol import require_review
        quality=receipt.get('quality_review')
        if not isinstance(quality,dict):
            failure=receipt.get('quality_gate_failure_artifact')
            if not receipt.get('quality_branch_blocked') or not isinstance(failure,dict):
                raise DependencyBlocked('Phase automatic quality-review records absent')
            failure_path=run/failure['file']
            if file_hash(failure_path)!=failure['sha256'] or not json.loads(failure_path.read_text())['branch_blocked']:
                raise ProtocolViolation('Unverified quality branch stop')
        else:
            from experiments.research.audits import verify as verify_audit
            if quality.get('audit_sha256')!=file_hash(run/quality['audit']):raise ProtocolViolation('Quality audit receipt changed')
            verify_audit((run/quality['audit']).parent,run.parent)
            import csv
            with (run/quality['samples']).open() as stream:samples=list(csv.DictReader(stream))
            with (run/quality['annotations']).open() as stream:annotations=list(csv.DictReader(stream))
            minimum={'P02':200,'P04':150,'P08':200,'P09a':200}[phase]
            if len(samples)<minimum:raise DependencyBlocked('Phase quality sample incomplete')
            quality_summary=require_review(samples,annotations,0. if phase=='P04' else .9,reviewers=2)
            if not quality_summary['quality_passed'] and not receipt.get('quality_branch_blocked',False):
                raise ProtocolViolation('Automatic quality threshold failed without a recorded branch stop')
    if receipt.get('complete') is not True or receipt.get('phase')!=phase:
        raise ProtocolViolation('Incomplete or wrong scientific phase')
    for name in ('individual_complete','complementarity_complete','negative_results_retained'):
        if receipt.get(name) is not True:raise ProtocolViolation('Required scientific comparison/evidence missing: '+name)
    if receipt.get('violations') or receipt.get('selection_scope')!='training_context_only':
        raise ProtocolViolation('Scientific protocol violation')
    if phase!='P10' and receipt.get('external_scores_released') is not False:
        if (specification['selection']['external_scores_release_phase']=='P10'
                or not receipt.get('descriptive_reports_only') or receipt.get('external_scores_used_for_selection') is not False):
            raise ProtocolViolation('External reports used for selection or released without preregistered reporting amendment')
    if phase=='P01':corpus_review_gate(run.parent/'preparation/corpus_review')
    if not receipt.get('experiments'):raise ProtocolViolation('No scientific experiments in receipt')
    for name,record in receipt['experiments'].items():
        directory=run/record['directory']
        if record['predictions_sha256']!=file_hash(directory/'sealed_predictions.npy') or record['fit_receipts_sha256']!=file_hash(directory/'fit_receipts.json'):
            raise ProtocolViolation('Sealed prediction/provenance corrupted')
        prediction=np.load(directory/'sealed_predictions.npy',allow_pickle=False)
        proof=json.loads((directory/'fit_receipts.json').read_text())
        verify_predictions(prediction,proof,data['y'],data['folds'])
    return {'phase':phase,'verified':True,'experiments':len(receipt['experiments'])}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['remaining','corpus-review','phase'])
    p.add_argument('--study',type=Path,default=ROOT/'experiments/results/research_bigfive_v1')
    p.add_argument('--run',type=Path);p.add_argument('--phase');args=p.parse_args()
    if args.action=='remaining':result=remaining(args.study)
    elif args.action=='corpus-review':result=corpus_review_gate(args.study/'preparation/corpus_review')
    else:result=scientific_phase(args.run,args.phase)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
