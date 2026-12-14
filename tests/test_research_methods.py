import json,tempfile,unittest
from pathlib import Path
import numpy as np
from experiments.research.protocol import ProtocolViolation,Targets,array_hash,DependencyBlocked
from experiments.research.methods import kernel_methods,mbti_methods,pooling_methods
from experiments.research.verify import verify_predictions

class MethodTests(unittest.TestCase):
 def test_preregistered_grids_have_all_marginal_families(self):
  blocks={name:np.zeros((20,4)) for name in ('words','chars','style','mbti')}
  with tempfile.TemporaryDirectory() as d:
   kernel=kernel_methods(blocks,d,np.zeros(20,bool))
   self.assertEqual(len(kernel['F1'].candidates),36);self.assertEqual(len(kernel['F2'].candidates),72)
   mbti=mbti_methods({f'M{i}':np.zeros((20,4)) for i in range(1,7)},d,np.zeros(20,bool))
   self.assertEqual(len(mbti),6)
   pooling=pooling_methods({f'S{i}':np.zeros((20,4)) for i in range(4)},d,np.zeros(20,bool))
   self.assertEqual(len(pooling),8)
 def test_verifier_rejects_replaced_folds_or_masks_and_premature_scores(self):
  rng=np.random.default_rng(42);y=rng.uniform(0,100,(20,5));y[0,0]=0;y[1,2]=np.nan;folds=np.arange(20)%5
  receipt={'outer_scores_released':False,'folds_sha256':array_hash(folds),'mask_sha256':array_hash(np.isfinite(y)),'folds':[]}
  for fold in range(5):
   fit=np.flatnonzero(folds!=fold);valid=np.flatnonzero(folds==fold)
   receipt['folds'].append({'outer_fold':fold,'train_ids':fit.tolist(),'valid_ids':valid.tolist(),'fit_audit':Targets(fit,y[fit]).audit()})
  self.assertTrue(verify_predictions(np.full_like(y,50),receipt,y,folds))
  receipt['folds'][0]['train_ids'].append(0)
  with self.assertRaises(ProtocolViolation):verify_predictions(np.full_like(y,50),receipt,y,folds)
  receipt['folds'][0]['train_ids'].pop();receipt['outer_scores_released']=True
  with self.assertRaises(ProtocolViolation):verify_predictions(np.full_like(y,50),receipt,y,folds)

if __name__=='__main__':unittest.main()
