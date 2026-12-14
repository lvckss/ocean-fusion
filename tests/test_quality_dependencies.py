"""An excluded source must not return through an auxiliary training target."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from experiments.research.methods import auxiliary_mbti_methods
from experiments.research.pipeline import accepted_phase_quality,verify_input_quality
from experiments.research.protocol import file_hash,ProtocolViolation,DependencyBlocked


class QualityDependencyTests(unittest.TestCase):
    def fixture(self,root,allowed):
        folder=root/'phases/P02';folder.mkdir(parents=True)
        audit=folder/'quality.json';audit.write_text(json.dumps({'complete':True,'quality_passed':allowed,
            'reviewer_kind':'llm','human_validation':False,'labels_used':False,'test_text_used':False}))
        record={'phase':'P02','complete':True,'quality_branch_blocked':not allowed,
                'quality_review':{'audit':'phases/P02/quality.json','audit_sha256':file_hash(audit)}}
        receipt=folder/'receipt.json';receipt.write_text(json.dumps(record))
        (root/'state.json').write_text(json.dumps({'done':{'p02':{'evidence_sha256':file_hash(receipt)}}}))
        return receipt,audit

    def test_quality_exclusion_prevents_even_auxiliary_target_construction(self):
        with tempfile.TemporaryDirectory() as d,patch('experiments.research.auxiliary.AuxiliaryMBTI',side_effect=AssertionError('excluded source accessed')):
            self.assertEqual(auxiliary_mbti_methods({},d,np.zeros(10,bool),source_quality_allowed=False),{})
        with self.assertRaises(ProtocolViolation):
            auxiliary_mbti_methods({},'.',None,source_quality_allowed=None)

    def test_admissible_source_retains_all_three_individual_candidate_families(self):
        counts=np.zeros((20,16));counts[:10,0]=1
        blocks={'self_type_counts':counts,'words':np.ones((20,4)),'M4':np.zeros((20,32))}
        with tempfile.TemporaryDirectory() as d:
            budget=object()
            methods=auxiliary_mbti_methods(blocks,d,np.zeros(20,bool),budget=budget,source_quality_allowed=True)
            self.assertEqual(set(methods),{'aux-predicted','aux-explicit','aux-both'})
            self.assertTrue(all(len(p.candidates)==7 for p in methods.values()))
            self.assertTrue(all(p.blocks['aux'].budget is budget for p in methods.values()))

    def test_prior_receipt_and_audit_must_match_native_acceptance_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);receipt,audit=self.fixture(root,False)
            allowed,binding=accepted_phase_quality(root,'P02')
            self.assertFalse(allowed);self.assertEqual(binding['receipt_sha256'],file_hash(receipt))
            audit.write_text('{}')
            with self.assertRaises(ProtocolViolation):accepted_phase_quality(root,'P02')

    def test_excluded_source_cannot_pass_verifier_via_auxiliary_or_explicit_model(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,False);_,binding=accepted_phase_quality(root,'P02')
            proof={'input_quality_decisions':{'P02':binding},'experiments':{'base':{}}}
            self.assertTrue(verify_input_quality(root,'P04',proof))
            proof['experiments']['aux-both']={}
            with self.assertRaises(ProtocolViolation):verify_input_quality(root,'P04',proof)

    def test_admissible_source_cannot_be_omitted_from_required_complementarity_cases(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,True);_,binding=accepted_phase_quality(root,'P02')
            proof={'input_quality_decisions':{'P02':binding},'experiments':{'aux-predicted':{}}}
            with self.assertRaises(ProtocolViolation):verify_input_quality(root,'P04',proof)
            proof['experiments']={prefix+'aux-'+form:{} for prefix in ('','base+') for form in ('predicted','explicit','both')}
            self.assertTrue(verify_input_quality(root,'P04',proof))

    def test_unaccepted_source_decision_is_not_a_valid_dependency(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,True);(root/'state.json').write_text('{"done":{}}')
            with self.assertRaises(DependencyBlocked):accepted_phase_quality(root,'P02')

if __name__=='__main__':unittest.main()
