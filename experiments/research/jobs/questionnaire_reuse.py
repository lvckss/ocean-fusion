"""Reuse actual accepted teacher outputs in the existing formal P09 pipeline.

No generation or scheduling implementation. This Study extension supplies the
same extraction interface and the existing double-LLM support audit. Future
full-hybrid contracts must explicitly freeze this adapter before using it.
"""
import hashlib
import json

import numpy as np

from experiments.autonomy.run import atomic
from experiments.research.features import deterministic_sample
from experiments.research.inference.teacher import effective_records
from experiments.research.jobs.cached_core import CachedStudy
from experiments.research.jobs.q1_all import accepted_inventory
from experiments.research.jobs.q1_bfi2 import teacher_blocks
from experiments.research.protocol import DependencyBlocked, ProtocolViolation, file_hash
from experiments.research.questionnaires import parse_response


NAMES = ('rome-mbti60', 'ipip50', 'bfi2-60')
AUDIT_COUNTS = dict(zip(NAMES, (67, 67, 66)))


def balanced_support_samples(by_inventory):
    """Fixed 67/67/66 train-only pairs; no coverage/OOF-based reallocation."""
    result = []
    for name, count in AUDIT_COUNTS.items():
        rows = by_inventory[name]
        if len(rows) < count:
            raise DependencyBlocked('Too few non-null training pairs for original balanced200 audit: ' + name)
        selected = deterministic_sample(rows, count, 'quality-questionnaire-balanced-' + name)
        if len(selected) != count:
            raise ProtocolViolation('Duplicate questionnaire audit sample IDs')
        result.extend(selected)
    if len({r['sample_id'] for r in result}) != 200:
        raise ProtocolViolation('Balanced questionnaire audit has duplicate pairs')
    return result


def accepted_roster(study):
    """Full author features for final prediction, without any test target API."""
    bfi, _, bfi_proof = teacher_blocks(study.study, require_test=True)
    paths, ignored = effective_records(study.study / 'teacher_bfi2_v5')
    if set(paths) != set(range(1611)):
        raise ProtocolViolation('Original complete BFI2 author paths changed')
    for row in bfi_proof['response_files']:
        if file_hash(paths[row['author']]) != row['sha256']:
            raise ProtocolViolation('Certified BFI2 author response changed')
    values = {'bfi2-60': bfi}; files = {'bfi2-60': paths}
    proofs = {'bfi2-60': bfi_proof}
    for name in ('rome-mbti60','ipip50'):
        arrays = []; mapping = {}; receipts = []
        for scope in ('train','test'):
            answers, inv, proof = accepted_inventory(study.study, name, scope)
            arrays.append(answers); receipts.append(proof)
            # The loader already checks the exact native accepted manifest and
            # replays body/owner/offset/prompt/model/output hashes. Read paths
            # from that same immutable accepted artifact, without another scan.
            from pathlib import Path
            for binding in proof['receipts']:
                manifest = json.loads((Path(binding['run']) / 'response_manifest.json').read_text())
                for call in manifest['calls']:
                    path = Path(call['cache'])
                    if file_hash(path) != call['sha256']:
                        raise ProtocolViolation('Accepted response changed during canonical reuse')
                    if call['author'] in mapping and mapping[call['author']] != path:
                        raise ProtocolViolation('Two accepted paths for the same inventory/author')
                    mapping[call['author']] = path
        if set(mapping) != set(range(1611)):
            raise ProtocolViolation('Full canonical inventory roster incomplete')
        values[name] = np.concatenate(arrays); files[name] = mapping; proofs[name] = receipts
    return values, files, proofs


def reuse_extraction(study):
    """Canonical original records, followed by the existing support audit >= .9."""
    if '_reused_questionnaire_generation' in study.memo:
        return study.memo['_reused_questionnaire_generation']
    folder = study.directory('P09a') / 'generation'; folder.mkdir(exist_ok=True)
    complete = folder / 'complete.json'
    with study.budget.measured('cpu'):
        values, paths, receipts = accepted_roster(study)
    binding = dict(accepted_producer_receipts=receipts, adapter_source_sha256=file_hash(__file__),
                   shared_context_binding_sha256=file_hash(study.study / 'teacher_bfi2_v5/binding.json'))
    binding_path = folder / 'accepted_generation_binding.json'
    result = None
    if complete.exists():
        result = json.loads(complete.read_text())
        if (not binding_path.exists() or json.loads(binding_path.read_text()) != binding
                or result.get('accepted_generation_binding_sha256') != file_hash(binding_path)):
            raise ProtocolViolation('Existing canonical generation is not the same accepted producer; no alias or regeneration')
    else:
        atomic(binding_path, binding)
    inventories = {i.name:i for i in study.inventories()}
    records = {}; samples = {name:[] for name in NAMES}
    for author in range(1611):
        context = json.loads((study.study / 'teacher_bfi2_v5/contexts' / (str(author) + '.json')).read_text())
        fragments = [dict(post_id=f['post_id'], text=f['fragment_text'], author_id=context['author_id'],
                          body_sha256=f['body_sha256'], source_offset=f['fragment_start']) for f in context['fragments']]
        body = '\n'.join(f['text'] for f in fragments)
        body_sha256 = hashlib.sha256(body.encode()).hexdigest()
        records[str(author)] = {}
        for name in NAMES:
            saved = json.loads(paths[name][author].read_text()); inv = inventories[name]
            answers = parse_response(saved['raw'], inv, {f['post_id'] for f in fragments})
            if not np.array_equal(answers, values[name][author], equal_nan=True):
                raise ProtocolViolation('Canonical feature values differ from accepted original teacher output')
            records[str(author)][name] = dict(raw=saved['raw'], fragments=fragments, author_id=context['author_id'])
            # Test texts/answers never become audit samples, tuning targets or
            # examples in another author's prompt; there is no label reader.
            if result is None and author < 1288:
                for j in np.flatnonzero(np.isfinite(answers)):
                    proposal = json.dumps(dict(item=inv.items[j], response=int(answers[j]),
                                               anchors=dict(lower=inv.lower, upper=inv.upper)))
                    samples[name].append(dict(sample_id=f'{author}-{name}-{j}', body=body,
                        body_sha256=body_sha256, proposal=proposal))
                # The same global smallest hashes survive each bounded merge.
                # This changes neither pair selection nor the audit budget.
                if len(samples[name]) > 2000:
                    samples[name] = deterministic_sample(samples[name], AUDIT_COUNTS[name],
                        'quality-questionnaire-balanced-' + name)
    if result is not None:
        if result['records'] != records:
            raise ProtocolViolation('Canonical raw responses/fragments differ from the actual accepted producers')
        if 'quality' in result:
            from experiments.research.audits import verify
            audit_path = study.run / result['quality']['audit']
            if file_hash(audit_path) != result['quality_summary_sha256']:
                raise ProtocolViolation('Original support audit changed')
            verify(audit_path.parent, study.study)
        study.memo['_reused_questionnaire_generation'] = result
        return result
    try:
        chosen = balanced_support_samples(samples)
    except DependencyBlocked as error:
        result = dict(complete=True, branch_blocked=True, records=records, samples=[],
            failure=str(error), accepted_generation_binding_sha256=file_hash(binding_path),
            teacher_responses_regenerated=0, post_embeddings_regenerated=0)
    else:
        quality = study.audit('P09a', chosen, 'questionnaire', .9)
        result = dict(complete=True, branch_blocked=not quality['quality_passed'], records=records,
            samples=chosen, quality=study.quality['P09a'],
            quality_summary_sha256=file_hash(study.run / study.quality['P09a']['audit']),
            accepted_generation_binding_sha256=file_hash(binding_path),
            teacher_responses_regenerated=0, post_embeddings_regenerated=0,
            labels_used=False, psychological_validity_claimed=False)
    atomic(complete, result); study.memo['_reused_questionnaire_generation'] = result
    return result


class ReusedQuestionnaireStudy(CachedStudy):
    def tabular(self, blocks, candidates, name, empty=None):
        if name == 'P08/E0':
            from experiments.research.jobs.q1_bfi2 import SharedPointTabular
            from experiments.research.native import source_identity
            private = self.study / 'numerical_evidence_volume_v6'
            result = SharedPointTabular(blocks, candidates, self.cache / name, private / 'point',
                budget=self.budget, empty=empty, source=source_identity())
            result.numeric_cache = private / 'kernels'
            return result
        return super().tabular(blocks, candidates, name, empty)

    def extraction(self, mode):
        if mode == 'questionnaire':
            return reuse_extraction(self)
        return super().extraction(mode)
