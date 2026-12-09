from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import Ridge

from baselines.mil import (LinearTraitMIL, TRAINING, fit_grid, masked_objective,
                           predict_mil, refit_fixed_epochs, _initialized_model)
from baselines.mil_experiment import outer_fit


class LinearMILTest(unittest.TestCase):
    @staticmethod
    def fixture(tmp):
        rng = np.random.default_rng(42)
        bags = torch.tensor(rng.normal(size=(18, 4, 6)), dtype=torch.float32)
        mask = torch.ones((18, 4), dtype=torch.bool)
        mask[0] = False
        bags[0] = 0
        mask[1, 2:] = False
        bags[1, 2:] = 0
        with torch.no_grad():
            pooled, _ = LinearTraitMIL(6).pool(bags, mask)
        y = rng.uniform(0, 100, size=(18, 5))
        y[1, 2] = np.nan
        return {'bags': bags, 'mask': mask, 'features': pooled[:, 0, 0].numpy(),
                'device': 'cpu', 'cache_dir': Path(tmp), 'signature': {'fixture': 42}}, y

    def test_zero_queries_equal_uniform_pooling_padding_and_empty_bags_are_safe(self):
        torch.manual_seed(42)
        bags = torch.randn(3, 4, 6)
        mask = torch.tensor([[True, True, False, False], [True]*4, [False]*4])
        bags[~mask] = 900
        model = LinearTraitMIL(6, attention=True)
        pooled, weights = model.pool(bags, mask)
        expected = F.normalize((bags * mask[:, :, None]).sum(1) / mask.sum(1).clamp_min(1)[:, None], dim=-1)
        torch.testing.assert_close(pooled[:, 0], expected[:, None].expand(3, 5, 6))
        torch.testing.assert_close(weights.sum(-1)[:, 0], mask.any(1).float()[:, None].expand(3, 5))
        self.assertTrue(torch.isfinite(pooled).all())
        self.assertEqual(float(weights[2].sum().detach()), 0)

    def test_attention_is_permutation_invariant_and_independent_per_trait(self):
        torch.manual_seed(12)
        bags = torch.randn(3, 4, 6)
        mask = torch.ones((3, 4), dtype=torch.bool)
        model = LinearTraitMIL(6, attention=True)
        with torch.no_grad():
            model.head.normal_()
            model.queries.normal_()
        before = model(bags, mask)
        permutation = torch.tensor([2, 0, 3, 1])
        torch.testing.assert_close(before, model(bags[:, permutation], mask[:, permutation]), atol=1e-4, rtol=1e-5)
        with torch.no_grad():
            model.queries[0, 2] += torch.arange(6)
        after = model(bags, mask)
        torch.testing.assert_close(before[:, :, [0, 1, 3, 4]], after[:, :, [0, 1, 3, 4]])
        self.assertFalse(torch.allclose(before[:, :, 2], after[:, :, 2]))
        model(bags, mask).square().sum().backward()
        self.assertIsNone(bags.grad)
        self.assertIsNotNone(model.queries.grad)

    def test_loss_ignores_missing_targets_and_keeps_zero_as_an_observed_label(self):
        model = LinearTraitMIL(3, attention=False)
        with torch.no_grad():
            model.prior.fill_(50)
        bags = torch.ones((4, 2, 3))
        mask = torch.ones((4, 2), dtype=torch.bool)
        y = torch.zeros((4, 5)); y[0, 2] = torch.nan
        objective, mse = masked_objective(model, bags, mask, y, torch.zeros((1, 5)), torch.zeros((1, 5)))
        torch.testing.assert_close(mse, torch.full((1, 5), 0.25))
        objective.sum().backward()
        self.assertIsNone(model.queries.grad)
        self.assertTrue(torch.isfinite(model.head.grad).all())

    def test_mean_head_warm_start_reproduces_ridge_and_empty_prior(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, y = self.fixture(tmp)
            fit = np.arange(12)
            alpha = np.array([0.1, 1., 0.1, 1., 0.1])
            model, _ = refit_fixed_epochs(data, y, fit, False, alpha, np.zeros(5), np.zeros(5, int),
                                          alphas=np.array([0.1, 1.]))
            predictions, weights = predict_mil(model, data, np.arange(18))
            for r in range(5):
                observed = np.isfinite(y[fit, r])
                reference = Ridge(alpha=alpha[r], solver='cholesky').fit(
                    data['features'][fit][observed].astype(float), y[fit, r][observed]).predict(data['features'].astype(float))
                reference[0] = np.nanmean(y[fit, r])
                np.testing.assert_allclose(predictions[:, r], np.clip(reference, 0, 100), atol=1e-3, rtol=0)
            np.testing.assert_array_equal(predictions[0], np.nanmean(y[fit], axis=0))
            np.testing.assert_array_equal(model['state']['queries'], np.zeros((5, 6)))
            np.testing.assert_allclose(weights[2:, :, :], 0.25, atol=1e-7)

    def test_vectorized_grid_matches_independent_candidate_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, y = self.fixture(tmp)
            settings = {**TRAINING, 'max_epochs': 3, 'patience': 2}
            candidates = [(0.1, 0.01), (1., 0.01)]
            combined = fit_grid(data, y, np.arange(12), np.arange(12, 18), True, candidates,
                                 settings, alphas=np.array([0.1, 1.]))
            for c, candidate in enumerate(candidates):
                single = fit_grid(data, y, np.arange(12), np.arange(12, 18), True, [candidate],
                                   settings, alphas=np.array([0.1, 1.]))
                np.testing.assert_allclose(combined['predictions'][c], single['predictions'][0], atol=1e-3, rtol=0)
                np.testing.assert_array_equal(combined['best_epochs'][c], single['best_epochs'][0])

    def test_external_labels_cannot_affect_stopping_selection_or_refit(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, y = self.fixture(tmp)
            fit, valid = np.arange(12), np.arange(12, 18)
            settings = {**TRAINING, 'max_epochs': 3, 'patience': 2}
            arguments = {'settings': settings, 'alphas': np.array([0.1, 1.]), 'query_l2': (0.01,)}
            before = outer_fit(data, y, fit, valid, True, fold=0, **arguments)
            changed = y.copy(); changed[valid] = 100 - changed[valid]
            after = outer_fit(data, changed, fit, valid, True, fold=0, **arguments)
            np.testing.assert_array_equal(before['predictions'], after['predictions'])
            np.testing.assert_array_equal(before['model']['epochs'], after['model']['epochs'])
            np.testing.assert_array_equal(before['model']['alpha'], after['model']['alpha'])
            np.testing.assert_array_equal(before['model']['query_l2'], after['model']['query_l2'])
            for partition in before['selection']['partitions']:
                self.assertTrue(set(partition['train_author_rows']).issubset(set(fit)))
                self.assertTrue(set(partition['validation_author_rows']).issubset(set(fit)))
                self.assertTrue(set(partition['train_author_rows']).isdisjoint(partition['validation_author_rows']))


if __name__ == '__main__':
    unittest.main()
