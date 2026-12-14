"""Numerical optimization must preserve the original training procedure."""
import runpy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from experiments.research.protocol import ROOT,Targets
from experiments.research.tabular import Candidate,TabularProcedure

class OptimizationTests(unittest.TestCase):
 def test_batched_alphas_match_the_original_masked_nested_procedure(self):
  old=runpy.run_path(str(ROOT/'docs/autonomy/research/revisions/20261210_compute_budget_v4/before/experiments/research/tabular.py'))
  rng=np.random.default_rng(42);X=rng.normal(size=(42,7));X[0,0]=np.nan;y=rng.uniform(0,100,(42,5));y[2,1]=np.nan;y[1,3]=0
  scope=Targets(np.arange(30),y[:30]);valid=np.arange(30,42);alphas=(.01,1.,100.)
  candidates=[Candidate(str(a),('X',),alpha=a) for a in alphas]
  reference=old['TabularProcedure']({'X':X},[old['Candidate'](**c.as_dict()) for c in candidates]).predict(scope,valid,123)
  with tempfile.TemporaryDirectory() as d:
   new=TabularProcedure({'X':X},candidates,cache=d)
   from experiments.research.tabular import ridge_grid
   with patch('experiments.research.tabular.ridge_grid',wraps=ridge_grid) as solve:
    actual=new.predict(scope,valid,123)
    self.assertEqual(solve.call_count,4) # Three calibration contexts plus selected refit, not twelve.
   np.testing.assert_allclose(actual['predictions'],reference['predictions'],atol=1e-8,rtol=0)
   np.testing.assert_allclose(actual['fixed_candidate_calibration'],reference['fixed_candidate_calibration'],atol=1e-8,rtol=0)
   self.assertEqual(actual['selected'],reference['selected'])

if __name__=='__main__':unittest.main()
