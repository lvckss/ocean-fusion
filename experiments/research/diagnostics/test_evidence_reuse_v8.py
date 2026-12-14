import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.autonomy.run import atomic
from experiments.research.jobs.evidence_reuse_v8 import load_accepted_evidence,execute
from experiments.research.protocol import ProtocolViolation,file_hash


class EvidenceDiscoveryTests(unittest.TestCase):
    def test_full_P05_delegation_and_process_local_extensions_are_restored(self):
        from experiments.research import pipeline
        from experiments.research.jobs import evidence_reuse
        from experiments.research.jobs.baseline_grid_reuse import GridReuseOriginal
        original_factory=pipeline.OriginalEnsemble;original_reader=evidence_reuse.load_accepted_evidence
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            def production(output,phase,action):
                self.assertIs(pipeline.OriginalEnsemble,GridReuseOriginal)
                self.assertIs(evidence_reuse.load_accepted_evidence,load_accepted_evidence)
                self.assertEqual((phase,action),('P05','run'))
                (output/'phases/P05').mkdir(parents=True)
                return dict(complete=True,original_full_architecture_suite=True)
            with patch('experiments.research.jobs.hybrid_all_architectures.execute',side_effect=production) as called:
                result=execute(out,'P05','run')
                called.assert_called_once_with(out,'P05','run')
                self.assertTrue(result['original_full_architecture_suite'])
            self.assertIs(pipeline.OriginalEnsemble,original_factory)
            self.assertIs(evidence_reuse.load_accepted_evidence,original_reader)
            with patch('experiments.research.jobs.hybrid_all_architectures.execute',side_effect=RuntimeError('synthetic failure')):
                with self.assertRaises(RuntimeError):execute(out,'P05','run')
            self.assertIs(pipeline.OriginalEnsemble,original_factory)
            self.assertIs(evidence_reuse.load_accepted_evidence,original_reader)

    def test_controlled_stop_is_ignored_and_actual_new_native_source_is_used(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);old=root/'evidence_generation_v6';old.mkdir()
            atomic(old/'state.json',dict(status='stopped',done={}))
            source=root/'evidence_generation_v8';(source/'generation').mkdir(parents=True)
            generated=dict(complete=True,branch_blocked=True,records={},samples=[])
            atomic(source/'generation/complete.json',generated)
            proof=dict(complete=True,branch_blocked=True,generation_complete_sha256=file_hash(source/'generation/complete.json'))
            atomic(source/'evidence_generation.json',proof)
            atomic(source/'state.json',dict(status='complete',done={'evidence-generation':{
                'evidence_sha256':file_hash(source/'evidence_generation.json')}}))
            study=SimpleNamespace(study=root)
            with patch('experiments.research.jobs.evidence_reuse_v8.verify_producer',return_value=proof) as verify:
                origin,actual,dep=load_accepted_evidence(study)
                self.assertEqual(origin,source);self.assertEqual(actual,generated)
                self.assertEqual(dep['run'],str(source));verify.assert_called_once_with(source,persist=False)
            atomic(source/'evidence_generation.json',dict(proof,branch_blocked=False))
            with self.assertRaises(ProtocolViolation):load_accepted_evidence(study)

    def test_conflicting_native_generations_are_not_selected_by_quality(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for i,blocked in enumerate((True,False)):
                source=root/('evidence_generation_'+str(i));source.mkdir()
                atomic(source/'evidence_generation.json',dict(complete=True,branch_blocked=blocked,
                    generation_complete_sha256='different-generation-'+str(i)))
                atomic(source/'state.json',dict(done={'evidence-generation':{
                    'evidence_sha256':file_hash(source/'evidence_generation.json')}}))
            with self.assertRaises(ProtocolViolation):load_accepted_evidence(SimpleNamespace(study=root))


if __name__=='__main__':unittest.main()
