import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.autonomy.run import atomic
from experiments.research.jobs.evidence_reuse import canonical_evidence,load_accepted_evidence
from experiments.research.protocol import DependencyBlocked,ProtocolViolation,file_hash


class EvidenceReuseTests(unittest.TestCase):
    def test_native_acceptance_cannot_be_substituted_by_empty_or_partial_producer(self):
        with tempfile.TemporaryDirectory() as folder:
            study=SimpleNamespace(study=Path(folder))
            with self.assertRaises(DependencyBlocked):load_accepted_evidence(study)

    def test_original_negative_gate_and_all_votes_are_preserved_without_regeneration(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source';(source/'generation').mkdir(parents=True)
            (source/'quality/qwen3-a').mkdir(parents=True)
            for name in ['audit.json','samples.csv','annotations.csv','doubtful_cases.json']:
                (source/'quality'/name).write_text('synthetic '+name)
            (source/'quality/qwen3-a/response.json').write_text('synthetic raw vote')
            generated=dict(complete=True,branch_blocked=True,records={'0':{'E1':'synthetic'}},samples=[],
                quality=dict(audit='quality/audit.json'),quality_summary_sha256=file_hash(source/'quality/audit.json'))
            atomic(source/'generation/complete.json',generated)
            study=SimpleNamespace(study=root,run=root/'child',memo={},quality={})
            def directory(phase):
                p=study.run/'phases'/phase;p.mkdir(parents=True,exist_ok=True);return p
            study.directory=directory
            dep=dict(run=str(source),task='evidence-generation',evidence='evidence_generation.json',evidence_sha256='synthetic')
            with patch('experiments.research.jobs.evidence_reuse.load_accepted_evidence',return_value=(source,generated,dep)):
                first=canonical_evidence(study)
                self.assertTrue(first['branch_blocked'])
                self.assertEqual(study.quality,{})
                self.assertEqual(first['teacher_responses_regenerated'],0)
                target=study.run/first['quality']['audit']
                self.assertEqual(file_hash(target),file_hash(source/'quality/audit.json'))
                study.memo.clear();self.assertEqual(first,canonical_evidence(study))
                study.memo.clear();target.write_text('corrupt')
                with self.assertRaises(ProtocolViolation):canonical_evidence(study)


if __name__=='__main__':unittest.main()
