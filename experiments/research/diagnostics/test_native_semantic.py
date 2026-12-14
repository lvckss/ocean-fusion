from contextlib import nullcontext
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from tests.test_semantic_mil import ToyBags
from experiments.semantic_mil.engine import Trainer, load_protocol
from experiments.research.jobs.native_semantic import NativeSemantic
from experiments.research.jobs.verify_native_semantic import audit_components
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.protocol import Targets, ProtocolViolation


class Counter:
    def __init__(self):
        self.fits = 0

    def charge(self, **increments):
        self.fits += increments.get('fits', 0)

    def measured(self, device):
        assert device == 'cpu'
        return nullcontext()


class NativeSemanticTests(unittest.TestCase):
    def test_exact_native_models_reused_scope_masks_normalization_and_nested_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); data = ToyBags()
            cfg = load_protocol(); cfg.update(max_epochs=1,patience=1,post_padding_budget=64)
            fit = np.arange(18); stop = np.arange(18,21); valid = np.arange(24,28)
            scope = Targets(np.arange(24), data.y)
            full = np.full((1288,5),np.nan); full[:24] = data.y
            native = Trainer(data, full, root, cfg, 'cpu')
            old = native.fit('htsa', cfg['candidates'][0], fit, 42, stop=stop)
            procedure = NativeSemantic(data,'synthetic','htsa',root,NoNewFits(),device='cpu',protocol=cfg)
            reused = procedure.trainer(scope).fit('htsa', cfg['candidates'][0], fit, 42, stop=stop)
            self.assertEqual(old['signature'], reused['signature'])
            self.assertEqual(old['path'], reused['path'])
            count = Counter(); procedure.budget = count
            result = procedure.predict(scope, valid, 123)
            self.assertEqual(count.fits,14)
            procedure.budget = NoNewFits()
            again = procedure.predict(scope, valid, 123)
            np.testing.assert_array_equal(result['predictions'], again['predictions'])
            actual = audit_components({'synthetic-htsa':procedure}, full)
            self.assertEqual(actual['actual_contexts_verified'],1)
            self.assertEqual(actual['actual_unique_checkpoints_verified'],14)
            self.assertEqual(actual['new_training_or_inference_in_this_audit'],0)
            trainer = procedure.trainer(scope)
            with self.assertRaises(ProtocolViolation):
                trainer.fit('htsa',cfg['candidates'][0],np.r_[fit,24],42,epochs=1)
            with self.assertRaises(ProtocolViolation):
                trainer.fit('htsa',cfg['candidates'][0],fit,42,stop=np.r_[stop,24])
            with self.assertRaises(ProtocolViolation):
                trainer.fit('shared',cfg['candidates'][0],fit,42,epochs=1)
            # Corrupt an actual mask and ensure it cannot pass a cached replay.
            path = Path(actual['models'][0]['path'])
            damaged = torch.load(path,weights_only=False)
            damaged['training_label_mask'] = ~damaged['training_label_mask']
            torch.save(damaged,path)
            with self.assertRaises(AssertionError):
                audit_components({'synthetic-htsa':procedure},full)

    def test_device_namespaces_and_missing_weights_are_not_cache_aliases(self):
        data = ToyBags(); cfg=load_protocol()
        with tempfile.TemporaryDirectory() as folder:
            cpu=NativeSemantic(data,'synthetic','shared',folder,NoNewFits(),'cpu',cfg)
            cuda=NativeSemantic(data,'synthetic','shared',folder,NoNewFits(),'cuda',cfg)
            self.assertNotEqual(cpu.identity,cuda.identity)
            targets=Targets(np.arange(12),data.y[:12])
            self.assertNotEqual(cpu.context(targets,[24],42),cuda.context(targets,[24],42))
            with self.assertRaises(ProtocolViolation):
                cpu.trainer(targets).fit('shared',cfg['candidates'][0],targets.ids,42,epochs=1)
            self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
