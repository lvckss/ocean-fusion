import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.autonomy.run import atomic
from experiments.research.jobs.retrieval_cached_study import CachedRetrievalStudy
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.methods import ridge_candidates,tabular
from experiments.research.protocol import Targets,ProtocolViolation,DependencyBlocked,file_hash
from experiments.research.jobs.native_semantic import NativeSemantic
from tests.test_semantic_mil import ToyBags


class CachedRetrievalStudyTests(unittest.TestCase):
    def test_descendant_borrows_accepted_questionnaire_without_new_generation_or_votes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source';child=root/'child'
            generation=source/'phases/P09a/generation/complete.json';generation.parent.mkdir(parents=True)
            audit=source/'phases/P09a/quality/audit.json';audit.parent.mkdir()
            atomic(audit,dict(scope='synthetic_already_accepted_audit'))
            generated=dict(complete=True,branch_blocked=False,records={'0':{'bfi2-60':{'raw':'synthetic'}}},
                quality=dict(samples='phases/P09a/quality/samples.csv',annotations='phases/P09a/quality/annotations.csv',
                    audit='phases/P09a/quality/audit.json',audit_sha256=file_hash(audit)),
                quality_summary_sha256=file_hash(audit))
            atomic(generation,generated)
            receipt=dict(quality_branch_blocked=False,neural_rome_implementation_allowed=True,
                quality_review=dict(audit_sha256=file_hash(audit)))
            study=CachedRetrievalStudy.__new__(CachedRetrievalStudy)
            study.run=child;study.study=root;study.current='P09b';study.memo={};study.quality={}
            with patch('experiments.research.jobs.retrieval_cached_study.accepted_record',
                    return_value=(source,source/'receipt.json',{'evidence_sha256':'synthetic-acceptance'},receipt)), \
                 patch('experiments.research.jobs.questionnaire_reuse.ReusedQuestionnaireStudy',return_value=SimpleNamespace()), \
                 patch('experiments.research.jobs.questionnaire_reuse.reuse_extraction',return_value=generated) as reuse, \
                 patch('experiments.research.jobs.evidence_reuse.ReusedEvidenceStudy.extraction',
                    side_effect=AssertionError('Descendant must not call fresh generation/audit')):
                actual=study.extraction('questionnaire')
                self.assertEqual(actual['records'],generated['records'])
                self.assertEqual(actual['quality']['audit'],str(audit.resolve()))
                self.assertEqual(actual['borrowed_from_accepted_phase']['new_audit_votes'],0)
                self.assertEqual(json.loads(generation.read_text()),generated)
                study.extraction('questionnaire');reuse.assert_called_once()
                del study.memo['_borrowed_questionnaire_generation']
                generation.unlink()
                with self.assertRaises(DependencyBlocked):study.extraction('questionnaire')
            study.current='P09a';study.quality={'P09a':generated['quality']}
            with patch('experiments.research.jobs.evidence_reuse.ReusedEvidenceStudy.extraction',return_value=generated):
                self.assertIs(study.extraction('questionnaire'),generated)
            self.assertNotIn('P09a',study.quality)

    def test_all_original_pooling_controls_and_primitives_stay_in_full_graph(self):
        with tempfile.TemporaryDirectory() as folder:
            study=CachedRetrievalStudy.__new__(CachedRetrievalStudy)
            study.run=Path(folder)/'run';study.study=Path(folder);study.cache=Path(folder)/'cache';study.current='P06'
            anchor=SimpleNamespace(identity='synthetic-original-ensemble')
            previous=SimpleNamespace(identity='synthetic-P05-selector')
            prior={f'P05/encoder{i}-architecture{j}':SimpleNamespace(identity=f'primitive-{i}-{j}')
                for i in range(4) for j in range(4)}
            study.forward={'P05':prior};study.branches={'P05':({'phase-selector':previous},previous)}
            study.original=lambda:anchor
            bag=ToyBags();study.bag=lambda _:bag
            suite,selected=study.build('P06')
            self.assertEqual(len(suite),27)
            self.assertEqual(len(study.forward['P06']),24)
            self.assertTrue(set(prior)<=set(study.forward['P06']))
            for form in ('S0','S1','S2','S3'):
                for kind in ('ridge','mlp'):
                    name=form+'-'+kind
                    self.assertIn(name,suite);self.assertIn('base+'+name,suite)
                    self.assertIn('without-P06--'+name,suite)
                    self.assertIn('P06/'+name,study.forward['P06'])
                self.assertIsInstance(suite[form+'-mlp'],NativeSemantic)
                self.assertEqual(suite[form+'-mlp'].device,'cuda')
            self.assertEqual(len(study.native_pooling_components),4)
            self.assertIs(suite['phase-selector'],selected)
            self.assertFalse(torch.cuda.is_initialized())

    def test_ancestor_prediction_paths_resolve_without_rewriting_receipts_or_states(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);parent=root/'parent';child=root/'child'
            child.mkdir()
            target=parent/'phases/P03/experiments/base';target.mkdir(parents=True)
            np.save(target/'sealed_predictions.npy',np.ones((2,5)))
            atomic(target/'fit_receipts.json',dict(scope='synthetic_integrity_fixture'))
            evidence=parent/'phases/P03/receipt.json'
            atomic(evidence,dict(phase='P03',complete=True,experiments={'base':dict(
                directory='phases/P03/experiments/base',
                predictions_sha256=file_hash(target/'sealed_predictions.npy'),
                fit_receipts_sha256=file_hash(target/'fit_receipts.json'))}))
            atomic(parent/'manifest.json',dict(scope='synthetic_parent_fixture'))
            atomic(parent/'state.json',dict(done={'p03':dict(evidence_sha256=file_hash(evidence))}))
            atomic(child/'state.json',dict(done={}))
            atomic(child/'parent_contract.json',dict(run=str(parent),manifest_sha256=file_hash(parent/'manifest.json')))
            study=CachedRetrievalStudy.__new__(CachedRetrievalStudy);study.run=child
            before=file_hash(evidence);result=study.record('P03')
            self.assertEqual(result['experiments']['base']['directory'],str(target.resolve()))
            self.assertEqual(file_hash(evidence),before)
            self.assertEqual(json.loads((child/'state.json').read_text())['done'],{})
            self.assertFalse((child/'phases/P03/experiments/base').exists())
            np.save(target/'sealed_predictions.npy',np.zeros((2,5)))
            with self.assertRaises(ProtocolViolation):study.record('P03')

    def test_exact_original_fixed_prediction_reused_and_changed_inputs_rejected(self):
        rng=np.random.default_rng(42);blocks={'S2':rng.normal(size=(24,8))}
        empty=np.zeros(24,bool);candidates=ridge_candidates('R3-32',['S2'],[1.])
        values=rng.uniform(0,100,(18,5));values[0,0]=0;values[1,2]=np.nan
        targets=Targets(np.arange(18),values);valid=np.arange(18,24)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            original=tabular(blocks,candidates,root/'numerical_retrieval_independent_v5/components/R3-32-luar',empty)
            expected=original.fixed(targets,valid,candidates[0],123)
            study=CachedRetrievalStudy.__new__(CachedRetrievalStudy)
            study.study=root;study.cache=root/'new-cache';study.current='P07'
            reused=study._retrieval_component(blocks,candidates,'R3-32-luar',empty,expected=original.identity)
            reused.budget=NoNewFits()
            actual=reused.fixed(targets,valid,candidates[0],123)
            np.testing.assert_array_equal(expected['predictions'],actual['predictions'])
            self.assertTrue(any(p.is_symlink() for p in reused.cache.glob('*.joblib')))
            altered={'S2':blocks['S2'].copy()};altered['S2'][0,0]+=1
            with self.assertRaises(ProtocolViolation):
                study._retrieval_component(altered,candidates,'R3-32-luar',empty,expected=original.identity)


if __name__=='__main__':unittest.main()
