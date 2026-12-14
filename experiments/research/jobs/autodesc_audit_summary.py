"""Expose the actual P04 vote/confidence counts omitted from its native summary.

No additional review, model, scheduler, threshold or scientific requirement.
All 300 original responses and the previous native veto remain unchanged.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.audits import verify as verify_audit, PROMPTS
from experiments.research.protocol import Budget, ProtocolViolation, file_hash, digest


def actual_summary(study):
    source = Path(study) / 'autodescription_audit_v6'
    check_frozen(json.loads((source / 'manifest.json').read_text()))
    verify_audit(source, study)
    proof = json.loads((source / 'audit.json').read_text())
    with (source / 'samples.csv').open() as stream:
        samples = {r['sample_id']:r for r in csv.DictReader(stream)}
    with (source / 'annotations.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(samples) != 150 or len(rows) != 300 or proof['quality_threshold'] != 0.:
        raise ProtocolViolation('Original P04 samples, votes or threshold changed')
    reviewers = {}; response_hashes = {}
    for reviewer in PROMPTS:
        votes = [r for r in rows if r['reviewer'] == reviewer]
        if len(votes) != 150 or {r['sample_id'] for r in votes} != set(samples):
            raise ProtocolViolation('Actual reviewer/sample coverage incomplete or duplicated')
        files = {file_hash(p):p for p in (source / reviewer).glob('*.json')}
        for row in votes:
            p = files[row['response_sha256']]; saved = json.loads(p.read_text())
            payload = dict(task='autodescription', text=samples[row['sample_id']]['body'])
            if samples[row['sample_id']].get('proposal'):
                payload['proposal'] = samples[row['sample_id']]['proposal']
            if (json.loads(saved['signature']['messages'][1]['content']) != payload
                    or saved['signature']['messages'][0] != dict(role='system', content=PROMPTS[reviewer])
                    or p.stem != digest(saved['signature'])):
                raise ProtocolViolation('Original exact sample/proposal/prompt/content-address differs')
            response_hashes[str(p.relative_to(study))] = file_hash(p)
        reviewers[reviewer] = dict(actual_votes_verified=len(votes),
            confidence_counts=dict(Counter(r['confidence'] for r in votes)),
            supported_counts=dict(Counter(r['supported'] for r in votes)),
            uncertain_counts=dict(Counter(r['uncertain'] for r in votes)))
    return dict(complete=True, scope='actual_P04_vote_and_confidence_summary_not_psychological_validation',
        source_run=str(source), source_audit_sha256=file_hash(source / 'audit.json'),
        source_annotations_sha256=file_hash(source / 'annotations.csv'),
        source_samples_sha256=file_hash(source / 'samples.csv'),
        samples_verified=len(samples), actual_model_votes_verified=len(rows), actual_per_reviewer=reviewers,
        actual_response_hashes=response_hashes,
        actual_agreements=150-len(proof['disagreement_ids']), actual_disagreements=len(proof['disagreement_ids']),
        actual_doubtful=len(proof['doubtful_ids']), actual_favorable_consensus=len(proof['accepted_ids']),
        agreement_rate=proof['agreement_rate'], favorable_consensus=proof['precision'],
        per_decision_agreement=proof['per_decision_agreement'], original_quality_threshold=0.,
        threshold_is_not_psychological_support_certification=True,
        confidence_interpretation='model self-report, not calibrated confidence or human validation',
        original_native_veto_preserved=True, source_native_status=json.loads((source / 'state.json').read_text())['status'],
        reviews_regenerated=0, new_LLM_inference=False, regressors_trained=0, human_validation=False,
        human_intervention_required=False, target_labels_used=False, test_text_used=False,
        summary_source_sha256=file_hash(__file__))


def run(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    with Budget(output.parent, phase='P08').measured('cpu'):
        proof = actual_summary(output.parent)
    atomic(output / 'audit_summary.json', proof)
    return proof


def verify(output):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    saved = json.loads((output / 'audit_summary.json').read_text())
    with Budget(output.parent, phase='P08').measured('cpu'):
        actual = actual_summary(output.parent)
    if saved != actual:
        raise ProtocolViolation('Actual P04 summary no longer matches original votes')
    return actual


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run','verify']); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); value = (run if args.action == 'run' else verify)(args.output.resolve())
    print(json.dumps({k:v for k,v in value.items() if k != 'actual_response_hashes'}))
