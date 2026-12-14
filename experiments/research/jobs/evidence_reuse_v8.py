"""Discover genuine accepted evidence runs without altering historical readers.

Only provenance discovery changes. The existing producer and canonical reader
retain every original source/body/quality check and all negative outcomes.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from experiments.autonomy.run import atomic
from experiments.research.jobs.evidence_reuse import verify_producer
from experiments.research.protocol import DependencyBlocked,ProtocolViolation,file_hash


def load_accepted_evidence(study):
    candidates=[]
    for state_path in sorted(study.study.glob('*/state.json')):
        state=json.loads(state_path.read_text())
        accepted=state.get('done',{}).get('evidence-generation')
        if accepted is None:
            continue
        origin=state_path.parent;path=origin/'evidence_generation.json'
        if accepted['evidence_sha256']!=file_hash(path):
            raise ProtocolViolation('Native-accepted evidence receipt changed')
        proof=json.loads(path.read_text())
        if not proof['complete']:
            raise ProtocolViolation('Native-accepted evidence producer incomplete')
        # A controlled resource-only restart may change its run directory.
        # Never choose between different generations based on support or RMSE.
        candidates.append((origin,path,proof))
    if not candidates:
        raise DependencyBlocked('Original E1/E2 producer not native accepted')
    if len({proof['generation_complete_sha256'] for _,_,proof in candidates})!=1:
        raise ProtocolViolation('Conflicting accepted E1/E2 generations; no quality-based source selection')
    origin,path,_=candidates[0]
    # Read-only verification preserves the old evidence and its native receipt.
    proof=verify_producer(origin,persist=False)
    generated=json.loads((origin/'generation/complete.json').read_text())
    if generated['branch_blocked']!=proof['branch_blocked']:
        raise ProtocolViolation('Original evidence branch eligibility changed')
    dependency=dict(run=str(origin),task='evidence-generation',evidence='evidence_generation.json',
                    evidence_sha256=file_hash(path))
    return origin,generated,dependency


def execute(output,phase,action):
    from experiments.research import pipeline
    from experiments.research.jobs.baseline_grid_reuse import GridReuseOriginal
    if phase=='P05':
        from experiments.research.jobs.hybrid_all_architectures import execute as original_execute
    else:
        from experiments.research.jobs.retrieval_cached_study import execute as original_execute
    path=output/'phases'/phase/'receipt.json'
    if action=='verify':
        proof=json.loads(path.read_text())
        if proof['evidence_producer_discovery']['source_sha256']!=file_hash(__file__):
            raise ProtocolViolation('Evidence producer discovery source changed')
        if proof['evidence_producer_discovery']['baseline_grid_adapter_sha256']!=file_hash(Path(__file__).with_name('baseline_grid_reuse.py')):
            raise ProtocolViolation('Baseline selected-grid adapter changed')
    # Existing finite jobs are single-process. Restore the original reader on
    # exit, as the existing pipeline adapters already do for their extensions.
    with patch('experiments.research.jobs.evidence_reuse.load_accepted_evidence',load_accepted_evidence), \
            patch.object(pipeline,'OriginalEnsemble',GridReuseOriginal):
        result=original_execute(output,phase,action)
    if action=='run':
        result['evidence_producer_discovery']=dict(source_sha256=file_hash(__file__),
            original_reader_source_unchanged=True,source_chosen_by_native_acceptance_only=True,
            generation_or_quality_rules_changed=False,
            original_baseline_grids_reused_without_model_or_identity_changes=True,
            baseline_grid_adapter_sha256=file_hash(Path(__file__).with_name('baseline_grid_reuse.py')))
        atomic(path,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','verify'])
    parser.add_argument('--phase',choices=('P05','P06','P07','P08','P09a','P09b','P10'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=execute(args.output.resolve(),args.phase,args.action)
    print(json.dumps(dict(phase=args.phase,action=args.action,complete=value.get('complete',value.get('verified')))))
