"""Real synthetic CPU fits exercise ROME masks, scope, caching and nested selection."""
from contextlib import nullcontext
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.native import FeatureBags
from experiments.research.protocol import Targets, ProtocolViolation
from experiments.research.questionnaires import Inventory
from experiments.research.rome.cv import RomeProcedure
from experiments.research.rome.model import configurations, masked_author_loss, item_priors, RomeRegressor
from experiments.research.rome.training import AuxiliaryTargets, RomeTrainer
from experiments.research.tabular import nested_outer
from experiments.research.verify import verify_predictions


class Counter:
    def __init__(self):
        self.fits = 0

    def charge(self, **increments):
        self.fits += increments.get('fits', 0)

    def measured(self, device):
        assert device == 'cpu'
        return nullcontext()


class ForbiddenTeacher:
    def subset(self, ids):
        raise AssertionError('No-aux control read synthetic responses')


def examples():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(48, 5))
    empty = np.zeros(48, bool); empty[47] = True
    y = rng.uniform(0, 100, size=(42, 5)); y[0, 0] = 0; y[1, 1] = np.nan
    answers = rng.integers(1, 6, size=(42, 60)).astype(float)
    answers[2] = np.nan; answers[3, ::2] = np.nan
    inventory = Inventory('bfi2-60', tuple('synthetic item ' + str(i) for i in range(60)), 1, 5,
        domains=tuple(i // 12 for i in range(60)), facets=tuple(i // 4 for i in range(60)),
        reverse=tuple(i % 2 == 0 for i in range(60)))
    return (FeatureBags(X, empty, {'synthetic_rome': True}),
        rng.normal(size=(60, 768)).astype(np.float32), inventory,
        Targets(np.arange(42), y), AuxiliaryTargets(np.arange(42), answers))


class RomeTests(unittest.TestCase):
    def test_masked_author_loss_zero_labels_and_missing_gradients(self):
        prediction = torch.tensor([[10., 50., 3.], [7., 8., 9.]], requires_grad=True)
        target = torch.tensor([[0., float('nan'), 3.], [float('nan')] * 3])
        loss = masked_author_loss(prediction, target)
        self.assertEqual(loss.item(), 50.)
        loss.backward()
        np.testing.assert_array_equal(prediction.grad.numpy(), [[10., 0., 0.], [0., 0., 0.]])
        prediction.grad.zero_()
        masked_author_loss(prediction, torch.full_like(target, float('nan')), smooth=True).backward()
        self.assertTrue(torch.equal(prediction.grad, torch.zeros_like(prediction)))

    def test_grid_dense_experts_priors_and_teacher_free_inference(self):
        grid = configurations()
        self.assertEqual([sum(c.family == f for c in grid) for f in ('Q0','Q2','Q3','Q3-P','Q3-noaux')], [2,4,8,8,4])
        data, q, inv, target, aux = examples()
        weights = item_priors(aux.normalized(target.ids), target.values, inv.domains, True)
        for d in range(5):
            self.assertAlmostEqual(float(weights[np.asarray(inv.domains) == d].sum()), 12., places=5)
        uniform = item_priors(np.full((30, 60), np.nan), target.values[:30], inv.domains, True)
        np.testing.assert_array_equal(uniform, np.ones(60))
        model = RomeRegressor(5, q, inv.domains, inv.reverse, grid[6], [50]*5, np.ones(60), weights)
        output, answer = model(torch.randn(4, 5), torch.ones(4, dtype=torch.bool))
        self.assertEqual(output.shape, (4, 5)); self.assertEqual(answer.shape, (4, 60))
        output.sum().backward()
        self.assertEqual(len(model.answer.experts), 2)
        for expert in model.answer.experts:
            self.assertGreater(float(expert[0].weight.grad.abs().sum()), 0.)
        self.assertGreater(float(model.answer.router[0].weight.grad.abs().sum()), 0.)
        # An inference API accepting synthetic author responses is forbidden.
        with self.assertRaises(TypeError):
            model(torch.randn(4, 5), torch.ones(4, dtype=torch.bool), answers=answer)

    def test_actual_fit_scope_noaux_reader_and_auxiliary_exclusion(self):
        data, q, inv, target, aux = examples(); grid = configurations()
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            trainer = RomeTrainer(data, q, inv, target, aux, directory, 'cpu', settings={'max_epochs': 2})
            fit, stop = np.arange(24), np.arange(24, 30)
            first = trainer.fit(grid[14], fit, 42, stop=stop)
            self.assertEqual(first['training_label_mask'][0, 0], True)
            self.assertEqual(first['training_label_mask'][1, 1], False)
            self.assertEqual(first['auxiliary_mask'][2].sum(), 0)
            changed = aux.values.copy(); changed[30:] = 1.
            other = RomeTrainer(data, q, inv, target, AuxiliaryTargets(aux.ids, changed), directory, 'cpu', NoNewFits(), {'max_epochs': 2})
            reused = other.fit(grid[14], fit, 42, stop=stop)
            self.assertEqual(first['signature'], reused['signature'])
            self.assertEqual(first['path'], reused['path'])
            # Inference works even if any teacher access now raises.
            trainer.auxiliary = ForbiddenTeacher()
            prediction = trainer.predict(first, np.asarray([40, 47]))
            np.testing.assert_array_equal(prediction[1], first['prior'])
            for c in (grid[0], grid[22]):
                noaux = trainer.fit(c, fit, 44, epochs=[0, 1])
                self.assertEqual(noaux['selected_epochs'], [0, 1])
                self.assertNotIn('fit_aux', noaux['signature'])
            with self.assertRaises(ProtocolViolation):
                trainer.fit(grid[0], fit, 42, stop=fit)
            with self.assertRaises(ProtocolViolation):
                trainer.fit(grid[0], [42], 42, epochs=[0, 1])
            with self.assertRaises(ProtocolViolation):
                trainer.predict(first, fit[:1])
            damaged = copy.deepcopy(first); damaged['training_label_mask'][0, 0] = False
            torch.save(damaged, first['path'])
            with self.assertRaises(AssertionError):
                other.fit(grid[14], fit, 42, stop=stop)

    def test_real_three_inner_folds_refit_replica_complete_cached_replay(self):
        data, q, inv, target, aux = examples(); count = Counter()
        with tempfile.TemporaryDirectory() as folder:
            choices = (configurations()[0], configurations()[2])
            procedure = RomeProcedure(data, q, inv, aux, choices, Path(folder), 'cpu', count, {'max_epochs': 2})
            scope = target.subset(np.arange(36)); valid = np.arange(42, 48)
            first = procedure.predict(scope, valid, 123)
            self.assertEqual(first['fixed_candidate_calibration'].shape, (36, 2, 5))
            self.assertEqual(set(first['meta_folds']), {0, 1, 2})
            self.assertEqual(count.fits, 14)
            for config_index in (0, 1):
                self.assertTrue(np.all(first['inner_epochs'][config_index, :, 1] >= 1))
            procedure.budget = NoNewFits()
            replay = procedure.verify_context(scope, valid, 123)
            self.assertEqual(replay['actual_checkpoint_checks'], 14)
            np.testing.assert_array_equal(first['predictions'], procedure.predict(scope, valid, 123)['predictions'])
            changed_aux = aux.values.copy(); changed_aux[36:] = 1
            altered = RomeProcedure(data, q, inv, AuxiliaryTargets(aux.ids, changed_aux), choices,
                                    Path(folder), 'cpu', NoNewFits(), {'max_epochs': 2})
            np.testing.assert_array_equal(first['predictions'], altered.predict(scope, valid, 123)['predictions'])
            altered.verify_context(scope, valid, 123)
            with self.assertRaises(ProtocolViolation):
                procedure.predict(scope, [1, 42], 123)

    def test_real_five_outer_three_inner_and_outer_label_mutation(self):
        data, q, inv, target, aux = examples()
        with tempfile.TemporaryDirectory() as folder:
            import json
            directory = Path(folder)
            folds = np.arange(len(target.ids)) % 5
            procedure = RomeProcedure(data, q, inv, aux, (configurations()[2],),
                directory / 'models', 'cpu', settings={'max_epochs': 1})
            prediction = nested_outer(procedure, target.values, folds, directory / 'outer')
            receipts = json.loads((directory / 'outer/fit_receipts.json').read_text())
            self.assertTrue(verify_predictions(prediction, receipts, target.values, folds))
            procedure.budget = NoNewFits()
            # Mutate every outer-heldout label, including finite/missing/zero;
            # the learner can obtain only the unaffected train rows.
            altered = target.values.copy(); altered[folds == 0] = 100
            fit, valid = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0)
            scope = Targets(fit, altered[fit])
            np.testing.assert_array_equal(procedure.predict(scope, valid, 20261126)['predictions'], prediction[valid])
            procedure.verify_context(scope, valid, 20261126)
            # Changed heldout features do not enter normalizers, priors or weights.
            trainer = procedure.trainer(scope)
            # Use the actually selected full-outer refit, without a new fit.
            context = procedure.predict(scope, valid, 20261126)
            record = torch.load(context['model_path'], weights_only=False)
            before = copy.deepcopy(record['state'])
            data.means[valid] = 1e5; data.seconds[valid] = 1e10
            trainer._validate_record(record, record['signature'])
            for name in before:
                self.assertTrue(torch.equal(before[name], record['state'][name]))


if __name__ == '__main__':
    unittest.main()
