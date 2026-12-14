from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from tests.test_semantic_mil import ToyBags
from experiments.research.jobs.hybrid_all_architectures import AllArchitectureStudy


class FullArchitecturePoolTests(unittest.TestCase):
    def test_all_architectures_survive_individual_selectors_and_group_ablations(self):
        # Build the actual production graph without prediction or training.
        # The native constructors may discover existing weights but are never
        # permitted to infer, fit, access targets or initialize CUDA here.
        with tempfile.TemporaryDirectory() as folder:
            study=AllArchitectureStudy.__new__(AllArchitectureStudy)
            study.run=Path(folder)/'run'; study.study=Path(folder)
            study.cache=Path(folder)/'cache'; study.current='P05'
            anchor=SimpleNamespace(identity='synthetic-original-ensemble')
            previous=SimpleNamespace(identity='synthetic-P04-selector')
            primitive=SimpleNamespace(identity='synthetic-previous-primitive')
            study.branches={'P04':({'phase-selector':previous},previous)}
            study.forward={'P04':{'P04/earlier':primitive}}
            study.original=lambda:anchor
            bag=ToyBags(); study.bag=lambda _:bag
            suite,selected=study.build('P05')
            self.assertEqual(len(suite),67)
            names=set(study.forward['P05'])
            self.assertEqual(len(names),17)
            self.assertIn('P04/earlier',names)
            for encoder in ('big5_mpnet','mpnet','luar','qwen3'):
                group={'P05/'+encoder+'-'+kind for kind in ('mean_ridge','mean_mlp','shared','htsa')}
                self.assertTrue(group<=names)
                self.assertNotIn('P05/'+encoder,names)
                # Both the direct MLP complement and the architecture-selection
                # diagnostic remain; neither gates the MLP's joint eligibility.
                self.assertIn('base+'+encoder+'-mean_mlp',suite)
                self.assertIn('base+'+encoder,suite)
                reduced=set(suite['without-P05--'+encoder].branches)
                self.assertFalse(group&reduced)
                self.assertEqual(reduced,set(suite['joint'].branches)-group)
                ablated=suite['without-P05--'+encoder+'-mean_mlp']
                self.assertIn('P05/'+encoder+'-mean_ridge',ablated.branches)
                self.assertNotIn('P05/'+encoder+'-mean_mlp',ablated.branches)
            self.assertEqual(set(suite['joint'].branches),{'anchor'}|names)
            self.assertIs(suite['H2'],suite['joint'])
            self.assertIs(suite['phase-selector'],selected)
            self.assertIs(study.build('P05')[1],selected)
            self.assertIs(study.build('P04')[1],previous)
            self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
