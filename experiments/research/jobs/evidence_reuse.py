"""Read exact native-accepted E1/E2 artifacts in the existing formal pipeline.

No generation, source-threshold change or alternative supervisor. Successful,
unsupported and failed branches keep the original P08 eligibility decisions.
"""
import json
from pathlib import Path
import shutil

from experiments.autonomy.run import atomic
from experiments.research.inference.evidence import verify as verify_producer
from experiments.research.jobs.questionnaire_reuse import ReusedQuestionnaireStudy
from experiments.research.protocol import DependencyBlocked,ProtocolViolation,file_hash


def load_accepted_evidence(study):
    origin=study.study/'evidence_generation_v6'
    state_path=origin/'state.json'
    if not state_path.exists():
        raise DependencyBlocked('Original E1/E2 producer has not completed; do not generate again in the hybrid')
    state=json.loads(state_path.read_text());accepted=state.get('done',{}).get('evidence-generation')
    path=origin/'evidence_generation.json'
    if accepted is None or accepted['evidence_sha256']!=file_hash(path):
        raise DependencyBlocked('Original E1/E2 producer not native accepted')
    # Read-only verification preserves the old evidence and its native receipt.
    proof=verify_producer(origin,persist=False)
    generated=json.loads((origin/'generation/complete.json').read_text())
    if generated['branch_blocked']!=proof['branch_blocked']:
        raise ProtocolViolation('Original evidence branch eligibility changed')
    dependency=dict(run=str(origin),task='evidence-generation',evidence='evidence_generation.json',
                    evidence_sha256=file_hash(path))
    return origin,generated,dependency


def canonical_evidence(study):
    if '_native_accepted_evidence' in study.memo:
        return study.memo['_native_accepted_evidence']
    origin,generated,dependency=load_accepted_evidence(study)
    folder=study.directory('P08')/'generation';folder.mkdir(exist_ok=True)
    binding=dict(source_dependency=dependency,
        source_generation_sha256=file_hash(origin/'generation/complete.json'),
        adapter_source_sha256=file_hash(__file__))
    binding_path=folder/'accepted_evidence_binding.json';complete=folder/'complete.json'
    # Keep both the raw source eligibility decision and all valid observations.
    # The canonical interface only changes relative artifact paths.
    result=dict(generated)
    if 'quality' in generated:
        source=origin/'quality';target=study.directory('P08')/'quality';target.mkdir(exist_ok=True)
        for item in source.rglob('*'):
            if not item.is_file():continue
            copied=target/item.relative_to(source);copied.parent.mkdir(parents=True,exist_ok=True)
            if copied.exists():
                if file_hash(copied)!=file_hash(item):
                    raise ProtocolViolation('Existing canonical evidence audit differs from original votes')
            else:shutil.copy2(item,copied)
        result['quality']=dict(samples=str((target/'samples.csv').relative_to(study.run)),
            annotations=str((target/'annotations.csv').relative_to(study.run)),
            audit=str((target/'audit.json').relative_to(study.run)),audit_sha256=file_hash(target/'audit.json'))
        if result['quality']['audit_sha256']!=generated['quality_summary_sha256']:
            raise ProtocolViolation('Canonical evidence audit changed')
    result['source_dependency']=dependency
    result['teacher_responses_regenerated']=0
    if complete.exists():
        if (not binding_path.exists() or json.loads(binding_path.read_text())!=binding
                or json.loads(complete.read_text())!=result):
            raise ProtocolViolation('Existing formal evidence is not the same accepted source; no alias')
    else:
        atomic(binding_path,binding);atomic(complete,result)
    # Let the original phase writer read complete.json for BOTH outcomes. In
    # particular, a failed support audit must retain branch_blocked=True in the
    # receipt; it cannot be accidentally converted into a positive source gate.
    study.memo['_native_accepted_evidence']=result
    return result


class ReusedEvidenceStudy(ReusedQuestionnaireStudy):
    def extraction(self,mode):
        if mode=='evidence':return canonical_evidence(self)
        return super().extraction(mode)
