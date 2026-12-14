"""Scientific isolation tests; entirely synthetic, no encoders or real objectives."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from experiments.research.features import mbti_counts, mbti_axes, statistical_pooling
from experiments.research.protocol import Targets, ProtocolViolation, DependencyBlocked, require_review, Budget
from experiments.research.tabular import Candidate, LocalTransform, TabularProcedure, StackProcedure, local_kernels


class ResearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = rng.normal(size=(42,5))
        self.y = np.clip(50+self.X@rng.normal(size=(5,5))*5,0,100)
        self.y[0,0] = 0; self.y[1,2] = np.nan
        self.fit = np.arange(30); self.valid = np.arange(30,42)

    def procedure(self, cache=None, data=None):
        return TabularProcedure({'X':self.X if data is None else data},
                 [Candidate('a',('X',),alpha=.1), Candidate('b',('X',),alpha=10)], cache=cache)

    def test_scoped_targets_reject_excluded_labels(self):
        scope = Targets(self.fit,self.y[self.fit])
        with self.assertRaises(ProtocolViolation):scope.subset(self.valid)
        with self.assertRaises(ProtocolViolation):scope.assert_predict([0])
        self.assertEqual(scope.values[0,0],0)
        self.assertFalse(np.isfinite(scope.values[1,2]))
        with self.assertRaises(ValueError):scope.values[0,0] = 10

    def test_outer_label_mutation_cannot_change_selection_or_predictions(self):
        scope = Targets(self.fit,self.y[self.fit])
        result = self.procedure().predict(scope,self.valid,123)
        y = self.y.copy(); y[self.valid] = 0
        other = self.procedure().predict(Targets(self.fit,y[self.fit]),self.valid,123)
        self.assertEqual(result['selected'],other['selected'])
        np.testing.assert_array_equal(result['predictions'],other['predictions'])
        np.testing.assert_array_equal(result['fixed_candidate_calibration'],other['fixed_candidate_calibration'])
        for proof in result['calibration_provenance']:
            self.assertTrue(set(proof['fit_ids'])<=set(self.fit))

    def test_heldout_text_does_not_fit_transform_or_rbf_median(self):
        X = self.X.copy();X[self.valid] = 10000
        t = LocalTransform().fit(self.X[self.fit],quantile=True)
        other = LocalTransform().fit(X[self.fit],quantile=True)
        np.testing.assert_array_equal(t.scaler.mean_,other.scaler.mean_)
        c=Candidate('rbf',('style',),algorithm='kernel',style_rbf_gamma=2)
        K,V,a = local_kernels({'style':self.X},self.fit,self.valid,c,123)
        K2,V2,b = local_kernels({'style':X},self.fit,self.valid,c,123)
        np.testing.assert_array_equal(K,K2)
        self.assertEqual(a,b);self.assertFalse(np.array_equal(V,V2))

    def test_linear_kernel_equals_primal_ridge_with_missing_targets(self):
        c=Candidate('k',('X',),alpha=.3)
        K,V,a = local_kernels({'X':self.X},self.fit,self.valid,c,123)
        from bigfive.models import ridge_grid
        prediction,_=ridge_grid(K,V,self.y[self.fit],np.zeros(len(self.valid),bool),[.3])
        t=LocalTransform().fit(self.X[self.fit]);A=t.transform(self.X[self.fit]);B=t.transform(self.X[self.valid])
        scale=a['X']['training_trace_scale']
        for j in range(5):
            observed=np.isfinite(self.y[self.fit,j])
            p=Ridge(alpha=.3).fit(A[observed]/np.sqrt(scale),self.y[self.fit,j][observed]).predict(B/np.sqrt(scale))
            np.testing.assert_allclose(prediction[:,j,0],np.clip(p,0,100),atol=1e-8)

    def test_mbti_observation_distinguishes_absence_balance_and_negation(self):
        a=mbti_counts("I'm an INFP. INFP and ENFJ are different. I'm not an INTJ.")
        self.assertEqual(a['self'].sum(),1)
        counts=np.zeros((2,16));counts[1,0]=1;counts[1,8]=1
        axes=mbti_axes(counts)
        self.assertEqual(axes['axes'][0,0],axes['axes'][1,0])
        self.assertFalse(axes['observed'][0,0]);self.assertTrue(axes['balanced'][1,0])
        self.assertEqual(mbti_counts('My friend said "I am an INTJ"')['self'].sum(),0)
        self.assertEqual(mbti_counts('> I am an INTJ')['self'].sum(),0)

    def test_pooling_reuses_moments_and_preserves_empty_and_single_post(self):
        bags=[np.empty((0,5)),self.X[:1],self.X[1:12]]
        m=np.asarray([x.mean(0) if len(x) else np.zeros(5) for x in bags])
        s=np.asarray([(x*x).mean(0) if len(x) else np.zeros(5) for x in bags])
        out=statistical_pooling(m,s,np.asarray([len(x) for x in bags]))
        np.testing.assert_allclose(out['S1'][2],bags[2].std(0),atol=1e-12)
        self.assertFalse(out['S1'][:2].any());self.assertFalse(out['S0'][0].any())

    def test_review_cannot_accept_partial_or_synthetic_votes(self):
        samples=[{'sample_id':'a','body_sha256':'hash'}]
        with self.assertRaises(DependencyBlocked):require_review(samples,[],.95)
        row={'reviewer':'a','reviewer_kind':'model','sample_id':'a','body_sha256':'hash','supported':'yes','explicit_bigfive':'no'}
        with self.assertRaises(ProtocolViolation):require_review(samples,[row],.95)
        row.update(reviewer_kind='llm',uncertain='no',confidence='high',model_identity='model-a',prompt_sha256='prompt-a',response_sha256='answer-a')
        self.assertTrue(require_review(samples,[row,{**row,'reviewer':'b','model_identity':'model-b','prompt_sha256':'prompt-b'}],.95)['precision']==1)

    def test_budget_reservation_does_not_reset_or_exceed_cap(self):
        import json
        from experiments.research.protocol import SPEC
        spec=json.loads(SPEC.read_text())['budget'];spec['cpu_job_hours_max']=1
        with tempfile.TemporaryDirectory() as d:
            Budget(d,spec).charge(cpu_job_hours=1)
            with self.assertRaises(DependencyBlocked):Budget(d,spec).charge(cpu_job_hours=1)
            self.assertEqual(json.loads((Path(d)/'usage.json').read_text())['spent']['cpu_job_hours'],1)

    def test_resume_matches_uncached_predictions_and_checks_context(self):
        scope=Targets(self.fit,self.y[self.fit])
        with tempfile.TemporaryDirectory() as d:
            a=self.procedure(d).predict(scope,self.valid,123)
            b=self.procedure(d).predict(scope,self.valid,123)
            np.testing.assert_array_equal(a['predictions'],b['predictions'])
            altered=self.y[self.fit].copy();altered[:,0]=100-altered[:,0]
            c=self.procedure(d).predict(Targets(self.fit,altered),self.valid,123)
            self.assertFalse(np.array_equal(a['predictions'],c['predictions']))

    def test_cache_identity_preserves_empty_author_policy(self):
        scope=Targets(self.fit,self.y[self.fit]);empty=np.zeros(len(self.X),bool)
        with tempfile.TemporaryDirectory() as d:
            first=TabularProcedure({'X':self.X},[Candidate('a',('X',),alpha=1)],cache=d,empty=empty)
            before=first.predict(scope,self.valid,123)
            changed=empty.copy();changed[self.valid[0]]=True
            second=TabularProcedure({'X':self.X},[Candidate('a',('X',),alpha=1)],cache=d,empty=changed)
            after=second.predict(scope,self.valid,123)
            self.assertNotEqual(first.identity,second.identity)
            np.testing.assert_allclose(after['predictions'][0],np.nanmean(scope.values,0))
            self.assertFalse(np.array_equal(before['predictions'][0],after['predictions'][0]))

    def test_complete_stack_invariance_and_meta_exclusion(self):
        one=TabularProcedure({'X':self.X},[Candidate('a',('X',),alpha=1)])
        two=TabularProcedure({'Z':self.X[:, :2]},[Candidate('z',('Z',),alpha=10)])
        scope=Targets(self.fit,self.y[self.fit])
        with tempfile.TemporaryDirectory() as d:
            stack=StackProcedure(one,two,cache=d)
            a=stack.predict(scope,self.valid,7)
            changed=self.y.copy();changed[self.valid]=0
            b=stack.predict(Targets(self.fit,changed[self.fit]),self.valid,7)
            np.testing.assert_array_equal(a['predictions'],b['predictions'])
            record=stack._fit(scope,self.valid,7,'trait')
            for part in record['calibration_scopes']:
                self.assertFalse(set(part['meta_train'])&set(part['meta_valid']))
                self.assertTrue(set(part['meta_train'])<=set(self.fit))

if __name__=='__main__':unittest.main()
