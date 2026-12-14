import json
import unittest
from experiments.research.protocol import require_review,ProtocolViolation,DependencyBlocked
from experiments.research.audits import parse_audit

class AutomaticAuditTests(unittest.TestCase):
    def rows(self):
        return [dict(reviewer=r,reviewer_kind='llm',model_identity=r,prompt_sha256=r,response_sha256=r,
                     sample_id='one',body_sha256='body',supported='yes',explicit_bigfive='no',
                     uncertain='no',confidence='high') for r in ('model-a','model-b')]
    def test_disagreement_is_preserved_and_excluded_without_human_adjudication(self):
        samples=[dict(sample_id='one',body_sha256='body')];rows=self.rows();rows[1]['supported']='no'
        result=require_review(samples,rows,.95)
        self.assertFalse(result['quality_passed']);self.assertEqual(result['disagreement_ids'],['one'])
        self.assertEqual(result['accepted_ids'],[]);self.assertFalse(result['human_validation'])
    def test_model_identity_and_complete_coverage_are_required(self):
        samples=[dict(sample_id='one',body_sha256='body')];rows=self.rows();rows[1]['model_identity']=rows[0]['model_identity']
        with self.assertRaises(ProtocolViolation):require_review(samples,rows,.95)
        with self.assertRaises(DependencyBlocked):require_review(samples,self.rows()[:1],.95)
    def test_low_confidence_is_not_calibrated_support(self):
        samples=[dict(sample_id='one',body_sha256='body')];rows=self.rows();rows[1]['confidence']='low'
        result=require_review(samples,rows,.9)
        self.assertEqual(result['agreement_rate'],1);self.assertEqual(result['doubtful_ids'],['one'])
        self.assertEqual(result['precision'],0)
    def test_strict_actual_model_decision_schema(self):
        value=dict(supported=True,explicit_bigfive=False,uncertain=False,confidence='medium',reason='ordinary_text')
        self.assertEqual(parse_audit(json.dumps(value)),value)
        value['supported']=1
        with self.assertRaises(ProtocolViolation):parse_audit(json.dumps(value))

if __name__=='__main__':unittest.main()
