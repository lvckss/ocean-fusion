from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import torch
from sklearn.model_selection import KFold

from tests.test_semantic_mil import ToyBags, quick_protocol
from experiments.semantic_mil.engine import Trainer, semantic_fold
from experiments.research.jobs.encoder_joint import JointEncoderSearch
from experiments.research.jobs.fixed_fusion import FixedFusion
from experiments.research.jobs.hybrid_semantics import HybridMeanRidge, audit_joint_searches
from experiments.research.jobs.native_semantic import NativeSemantic
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.protocol import Targets, ProtocolViolation, file_hash
from bigfive.fusion import fit_convex_fusion, predict_convex_fusion


class HybridSemanticTests(unittest.TestCase):
    def test_exact_native_ridge_archive_read_only_with_gpu_initialization_flag(self):
        data = ToyBags(); cfg = quick_protocol(); targets = Targets(np.arange(18), data.y[:18])
        valid = np.arange(18,24); full = np.full((1288,5), np.nan); full[:18] = targets.values
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ridge = HybridMeanRidge(data, 'synthetic', root/'new', NoNewFits(), protocol=cfg,
                legacy_directory=root/'old', legacy_identity='synthetic_native_legacy_identity')
            legacy = ridge.context(targets, valid, 123, legacy=True)
            original = semantic_fold(Trainer(data,full,root/'old',cfg,'cpu'),
                'mean_ridge',targets.ids,valid,123,legacy,anchors=())
            before = file_hash(legacy/'result.pt')
            # A local CPU ridge context must remain usable after other branches
            # initialize CUDA. This flag patch allocates no GPU or CUDA context.
            with patch('torch.cuda.is_initialized', return_value=True):
                actual = ridge.predict(targets,valid,123)
            np.testing.assert_array_equal(original['predictions'],actual['predictions'])
            self.assertTrue(actual['legacy_context_reused_read_only'])
            self.assertEqual(before,file_hash(legacy/'result.pt'))
            self.assertFalse((ridge.context(targets,valid,123)/'result.pt').exists())
            model_path = Path(original['model_path']); model = torch.load(model_path,weights_only=False)
            model['normalizer']['center'][0] += 1
            torch.save(model,model_path)
            with self.assertRaises(AssertionError):ridge.predict(targets,valid,123)

    def test_native_inner_selection_is_repeated_inside_complete_fusion_crossfit(self):
        data = ToyBags(); cfg = quick_protocol(); targets = Targets(np.arange(18),data.y[:18])
        valid = np.arange(18,24); seed = 20261126
        full = np.full((1288,5),np.nan); full[:24] = data.y
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ridge = HybridMeanRidge(data,'synthetic',root/'ridge',protocol=cfg)
            neural = NativeSemantic(data,'synthetic','mean_mlp',root/'neural',device='cpu',protocol=cfg)
            selector = JointEncoderSearch([ridge,neural],root/'architecture')
            fusion = FixedFusion(ridge,selector,root/'fusion','global')
            result = fusion.predict(targets,valid,seed)
            ridge.budget = neural.budget = NoNewFits()
            design = np.empty((len(targets.ids),2,5))
            for meta,(fit,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(targets.ids)):
                scope = targets.subset(targets.ids[fit]); rows = targets.ids[heldout]
                for j,branch in enumerate((ridge,selector)):
                    record = branch.predict(scope,rows,seed+1000+meta+1)
                    self.assertEqual(record['fit_audit'],scope.audit())
                    design[heldout,j] = record['predictions']
            weights = fit_convex_fusion(targets.values,design,'global')
            prediction = predict_convex_fusion(weights,np.stack([
                p.predict(targets,valid,seed)['predictions'] for p in (ridge,selector)],1))
            np.testing.assert_array_equal(result['predictions'],prediction)
            audit = audit_joint_searches({'synthetic':selector},full)
            self.assertEqual(audit['actual_architecture_contexts_verified'],4)
            self.assertEqual(audit['actual_branch_calibrations_verified'],8)
            self.assertEqual(audit['new_fits_in_this_audit'],0)
            path = next((root/'architecture').glob('*.joblib')); cached = joblib.load(path)
            cached['result']['architecture_inner_scores'][0] += 1; joblib.dump(cached,path)
            with self.assertRaises(ProtocolViolation):audit_joint_searches({'synthetic':selector},full)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':unittest.main()
