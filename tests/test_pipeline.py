"""Synthetic end-to-end phase dispatch, signatures, masks and resumable output."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from experiments.research.pipeline import Study,run_phase
from experiments.research.protocol import Budget,file_hash,Targets
from experiments.research.tabular import Candidate,TabularProcedure,StackProcedure
from experiments.research.verify import verify_predictions
from test_composition import Branch


class PipelineTests(unittest.TestCase):
    def test_many_phase_forward_composition_does_not_accumulate_nested_selectors(self):
        rng=np.random.default_rng(42);X=rng.normal(size=(36,2));y=np.repeat((50+4*X[:,0]+X[:,1])[:,None],5,1)
        with tempfile.TemporaryDirectory() as d:
            study=Study.__new__(Study);study.run=Path(d)/'run';study.cache=Path(d)/'cache'
            study.forward={};study.branches={};anchor=Branch(X,[0]);study.original=lambda:anchor
            previous=anchor
            for phase in ('P01','P02','P03','P04','P05','P06','P07'):
                suite,selected=study.finish_build(phase,previous,{'signal':Branch(X,[1])})
                self.assertNotIn(previous,list(suite['joint'].branches.values())[1:])
                self.assertIs(suite['joint'].branches['anchor'],anchor)
                previous=selected
            prediction=previous.predict(Targets(np.arange(27),y[:27]),np.arange(27,36),111)['predictions']
            self.assertEqual(prediction.shape,(9,5));self.assertTrue(np.isfinite(prediction).all())
            self.assertEqual(len(study.forward['P07']),7)

    def test_scientific_dispatch_seals_all_five_folds_without_releasing_outer_scores(self):
        rng=np.random.default_rng(42);X=rng.normal(size=(30,4));y=50+X@rng.normal(size=(4,5))*3
        y[0,0]=0;y[1,2]=np.nan;folds=np.arange(30)%5
        data={'y':y,'folds':folds,'authors':[{'username':str(i)} for i in range(30)]}
        class SyntheticStudy(Study):
            def __init__(self,output):
                self.run=Path(output);self.study=self.run.parent;self.data=data;self.names=list(map(str,range(30)))
                self.quality={};self.current='P00'
                self.left=TabularProcedure({'X':X[:,:2]},[Candidate('a',('X',),alpha=.1)],self.study/'left')
                self.right=TabularProcedure({'X':X[:,2:]},[Candidate('b',('X',),alpha=1)],self.study/'right')
            def build(self,phase):
                together=StackProcedure(self.left,self.right,self.study/'fusion')
                return {'base':self.left,'weak':self.right,'base+weak':together},together
        with tempfile.TemporaryDirectory() as d:
            study=Path(d);run=study/'run';(run/'phases/P00').mkdir(parents=True)
            Budget(study).charge()
            dep=run/'phases/P00/receipt.json';dep.write_text('{}')
            (run/'state.json').write_text(json.dumps({'done':{'p00':{'evidence_sha256':file_hash(dep)}}}))
            (run/'manifest.json').write_text(json.dumps({'protected':{}}))
            with patch('experiments.research.pipeline.Study',SyntheticStudy),patch('experiments.research.pipeline.guards',return_value={'synthetic_test':True}),patch('experiments.research.corpus_variant.corpus_review_gate',return_value={'c1_allowed':False}):
                result=run_phase(run,'P01')
                self.assertTrue(result['complete']);self.assertTrue(result['external_scores_released']);self.assertFalse(result['external_scores_used_for_selection'])
                self.assertTrue(result['quality_branch_blocked']);self.assertEqual(result['fallback'],'C0')
                self.assertEqual(len(result['experiments']),3)
                for record in result['experiments'].values():
                    folder=run/record['directory'];predictions=np.load(folder/'sealed_predictions.npy')
                    receipts=json.loads((folder/'fit_receipts.json').read_text())
                    self.assertTrue(verify_predictions(predictions,receipts,y,folds))
                second=run_phase(run,'P01')
                self.assertEqual(result['experiments'],second['experiments'])

if __name__=='__main__':unittest.main()
