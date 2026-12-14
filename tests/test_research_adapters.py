"""Synthetic guards for the new auxiliary, retrieval and native-evaluator adapters."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from experiments.research.auxiliary import AuxiliaryMBTI
from experiments.research.features import mbti_counts
from experiments.research.native import FeatureBags,SemanticProcedure,ArchitectureSelector
from experiments.research.protocol import Targets,ProtocolViolation,Budget,DependencyBlocked
from experiments.research.selection import round_robin,selected_moments


class AdapterTests(unittest.TestCase):
 def test_auxiliary_charges_only_observed_axes_before_each_fit(self):
  rng=np.random.default_rng(42);X=rng.normal(size=(12,3));axes=rng.uniform(-1,1,(12,4));observed=np.ones_like(axes,dtype=bool)
  observed[:,0]=False
  with tempfile.TemporaryDirectory() as d:
   import json
   budget=Budget(d,specification={'elapsed_seconds_max':3600})
   auxiliary=AuxiliaryMBTI(X,axes,observed,budget=budget)
   auxiliary._predict_fixed(np.arange(8),np.arange(8,12),1.)
   self.assertEqual(json.loads(budget.path.read_text())['spent']['fits'],3)
   usage=json.loads(budget.path.read_text());usage['created']-=3601;budget.path.write_text(json.dumps(usage))
   with patch('experiments.research.auxiliary.Ridge') as ridge:
    with self.assertRaises(DependencyBlocked):auxiliary._predict_fixed(np.arange(8),np.arange(8,12),1.)
    ridge.assert_not_called()
    self.evidence={'elapsed_seconds_cap':3600,'fits_charged_before_rejection':3,
                   'estimator_constructions_after_budget_exhaustion':ridge.call_count,
                   'fits_charged_after_rejection':json.loads(budget.path.read_text())['spent']['fits']}

 def test_auxiliary_full_crossfit_charges_all_nested_fits(self):
  rng=np.random.default_rng(3);X=rng.normal(size=(24,3));axes=rng.uniform(-1,1,(24,4));observed=np.ones_like(axes,dtype=bool)
  class Counter:
   fits=0
   def charge(self,*,fits):self.fits+=fits
  budget=Counter()
  AuxiliaryMBTI(X,axes,observed,budget=budget).fold_features(np.arange(18),np.arange(18,24))
  # Three heldout auxiliary branches plus final; 3 inner folds x 3 alphas + refit, four axes.
  self.assertEqual(budget.fits,4*(3*3+1)*4)
  self.evidence={'observed_axis_fits':budget.fits,'expected_axis_fits':160,
                 'all_auxiliary_axis_masks_observed':bool(observed.all())}

 def test_auxiliary_excluded_labels_cannot_change_training_or_heldout_features(self):
  rng=np.random.default_rng(42);X=rng.normal(size=(36,8));axes=rng.uniform(-1,1,(36,4));observed=np.ones_like(axes,dtype=bool)
  fit=np.arange(24);valid=np.arange(24,36)
  A,B,proof=AuxiliaryMBTI(X,axes,observed).fold_features(fit,valid)
  changed=axes.copy();changed[valid]*=-1
  C,D,other=AuxiliaryMBTI(X,changed,observed).fold_features(fit,valid)
  np.testing.assert_array_equal(A.toarray(),C.toarray());np.testing.assert_array_equal(B.toarray(),D.toarray())
  for item in proof['auxiliary_crossfit']:
   self.assertTrue(set(item['auxiliary_train_ids'])<=set(fit))
  observed[:,0]=False
  A,B,_=AuxiliaryMBTI(X,axes,observed).fold_features(fit,valid)
  self.assertTrue(np.isfinite(A.toarray()).all());self.assertTrue(np.isfinite(B.toarray()).all())

 def test_native_semantic_trainer_receives_no_labels_outside_its_training_scope(self):
  rng=np.random.default_rng(9);data=FeatureBags(rng.normal(size=(42,5)),np.zeros(42,bool),'toy')
  scope=Targets(np.arange(30),rng.uniform(0,100,(30,5)))
  class FakeTrainer:
   def __init__(self,data,y,output,protocol,device):
    self.y=y;self.data=data
  def fake_fold(trainer,kind,fit,valid,seed,directory,anchors):
   np.testing.assert_array_equal(trainer.y[fit],scope.values)
   self.assertTrue(np.isnan(trainer.y[np.arange(30,1288)]).all())
   return {'predictions':np.ones((len(valid),5))*50,'selected_candidate':0,'search_scores':np.ones((1,5)),
           'fixed_candidate_calibration':np.ones((len(fit),1,5))*50,'meta_folds':np.arange(len(fit))%3,'model_path':'synthetic'}
  with tempfile.TemporaryDirectory() as d,patch('experiments.semantic_mil.engine.Trainer',FakeTrainer),patch('experiments.semantic_mil.engine.semantic_fold',fake_fold):
   procedure=SemanticProcedure(data,'synthetic','mean_mlp',d)
   result=procedure.predict(scope,np.arange(30,42),123)
   self.assertEqual(result['predictions'].shape,(12,5))

 def test_round_robin_and_selected_moments_do_not_duplicate_or_mix_authors(self):
  rows=round_robin([np.array([0,1,2]),np.array([0,2,1])],3)
  self.assertEqual(set(rows),{0,1,2});self.assertEqual(len(rows),3)
  class Bags:pass
  bags=Bags();bags.dimension=2;bags.X=np.array([[1.,0.],[0.,1.],[2.,2.]])
  bags.index=np.zeros(3,dtype=[('author_index','i4')]);bags.index['author_index']=[0,0,1]
  means,seconds,counts=selected_moments(bags,[np.array([0,1]),np.array([2])])
  np.testing.assert_allclose(means,[[.5,.5],[2.,2.]])
  np.testing.assert_array_equal(counts,[2,1])
  with self.assertRaises(ProtocolViolation):selected_moments(bags,[[0,2],[1]])

 def test_architecture_selection_is_inner_only_and_cached_by_fit_targets(self):
  class Mean:
   def __init__(self,delta):self.identity=str(delta);self.delta=delta
   def predict(self,scope,rows,seed):
    scope.assert_predict(rows)
    return {'predictions':np.broadcast_to(np.nanmean(scope.values,0)+self.delta,(len(rows),5)).copy()}
  rng=np.random.default_rng(7);scope=Targets(np.arange(30),rng.uniform(10,90,(30,5)))
  with tempfile.TemporaryDirectory() as d:
   procedure=ArchitectureSelector([Mean(0),Mean(10)],d)
   first=procedure.predict(scope,np.arange(30,36),123)
   second=procedure.predict(scope,np.arange(30,36),123)
   np.testing.assert_array_equal(first['predictions'],second['predictions'])
   self.assertIn(first['architecture_selected'],(0,1))

if __name__=='__main__':unittest.main()
