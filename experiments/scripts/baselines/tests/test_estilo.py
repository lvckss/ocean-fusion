import tempfile
import csv
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from baselines import estilo_experiment as experiment
from baselines.common import SEMILLA
from features import estilo
from features.estilo_dataset import COLUMNS, GROUPS, ORIGINAL_SHA256, contract_audit, risk_flags
from features.tfidf import fingerprint
from features.estilo_marker_control import prepare_control
from features.estilo_leak_audit import direct_flags


class EstiloTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        random = np.random.default_rng(42)
        self.X = random.normal(size=(42, 85))
        self.X[:, 0] = 7
        self.X[0] = 0
        self.y = random.uniform(0, 100, size=(36, 5))
        self.y[1, 0] = 0
        self.y[2, 1] = np.nan
        self.ctx = {'X': self.X, 'empty': np.arange(42) == 0,
                    'cache': Path(self.tmp.name), 'signature': {'test': 'style'}, 'feature_source': {'test': 'source'}}

    def test_original_fingerprint_groups_normalization_and_empty_contract(self):
        self.assertEqual(fingerprint(Path(estilo.__file__))['sha256'], ORIGINAL_SHA256)
        self.assertEqual([len(GROUPS[g]) for g in ('writing19', 'lexical66', 'all85', 'volume2', 'writing17', 'lexical57_no_mbti')], [19, 66, 85, 2, 17, 57])
        self.assertEqual(set(GROUPS['writing19']) | set(GROUPS['lexical66']), set(COLUMNS))
        audit = contract_audit()
        self.assertEqual(audit['original_empty_nonzero'], {'pl_short': 1.0})
        self.assertTrue(audit['lexical_frequencies_invariant_to_exact_text_repetition'])
        self.assertEqual(audit['preprocessing_probe']['changed_features']['url'], [1.0, 0.0])

    def test_ridge_matches_explicit_masked_sklearn_with_train_only_scaling(self):
        fit, valid = np.arange(25), np.array([0, 26, 27, 28])
        name = 'estilo_all85_ridge'
        choices = np.array([0, 1, 3, 5, 6])
        predictions, record = experiment.fit_predict(self.ctx, name, self.y, fit, valid, choices, True)
        scaler = StandardScaler().fit(self.X[fit])
        for j in range(5):
            observed = np.isfinite(self.y[fit, j])
            model = Ridge(alpha=experiment.ALPHAS[choices[j]], solver='svd').fit(scaler.transform(self.X[fit[observed]]), self.y[fit[observed], j])
            expected = model.predict(scaler.transform(self.X[valid]))
            expected[0] = np.nanmean(self.y[fit, j])
            np.testing.assert_allclose(predictions[:, j], np.clip(expected, 0, 100), atol=1e-8)
        np.testing.assert_array_equal(record['scaler'].mean_, self.X[fit].mean(0))
        np.testing.assert_allclose(experiment.predict_saved(self.ctx, record, valid), predictions, atol=1e-8)

    def test_hybrid_scale_equals_explicit_concatenation_and_zero_weight_baseline(self):
        fit, valid = np.arange(25), np.arange(25, 30)
        random = np.random.default_rng(99)
        lexical = random.normal(size=(42, 10))
        lexical /= np.linalg.norm(lexical, axis=1, keepdims=True)
        K, V = lexical[fit] @ lexical[fit].T, lexical[valid] @ lexical[fit].T
        name = 'tfidf_estilo_writing19_ridge'
        configs = experiment.configurations(experiment.SPECS[name])
        selected = np.array([next(i for i, c in enumerate(configs) if c['style_weight'] == w and c['alpha'] == a)
                             for w, a in zip([0., .01, .1, .5, .9], [1., 10., 100., .1, 1000.])])
        with patch.object(experiment, 'lexical_grams', return_value=(K, V)):
            predictions, _ = experiment.fit_predict(self.ctx, name, self.y, fit, valid, selected)
        A, B, _, dimension = experiment.scaled_group(self.ctx, experiment.SPECS[name], fit, valid)
        for j, index in enumerate(selected):
            c = configs[index]; w = c['style_weight']
            explicit_A = np.c_[np.sqrt(1-w)*lexical[fit], np.sqrt(w)*A/np.sqrt(dimension)]
            explicit_B = np.c_[np.sqrt(1-w)*lexical[valid], np.sqrt(w)*B/np.sqrt(dimension)]
            observed = np.isfinite(self.y[fit, j])
            model = Ridge(alpha=c['alpha'], solver='svd').fit(explicit_A[observed], self.y[fit[observed], j])
            np.testing.assert_allclose(predictions[:, j], np.clip(model.predict(explicit_B), 0, 100), atol=1e-9)

    def test_external_labels_cannot_affect_family_selection_or_prediction(self):
        fit, valid = np.arange(27), np.arange(27, 36)
        changed = self.y.copy(); changed[valid] = 100-self.y[valid]
        with patch.object(experiment, 'FAMILIES', ['estilo_writing19_ridge', 'estilo_lexical66_ridge']):
            a = experiment.select_family(self.ctx, self.y, fit, SEMILLA)
            b = experiment.select_family(self.ctx, changed, fit, SEMILLA)
        self.assertEqual(a[0], b[0]); np.testing.assert_array_equal(a[1], b[1])
        pa, _ = experiment.fit_predict(self.ctx, a[0], self.y, fit, valid, a[1])
        pb, _ = experiment.fit_predict(self.ctx, b[0], changed, fit, valid, b[1])
        np.testing.assert_array_equal(pa, pb)

    def test_meta_holdout_label_cannot_affect_own_predictions_or_family_choice(self):
        indices = np.arange(30)
        seed = SEMILLA
        folds = list(experiment.KFold(3, shuffle=True, random_state=seed).split(indices))
        heldout = folds[0][1]
        changed = self.y.copy(); changed[heldout] = 100-self.y[heldout]
        K = self.X[:36] @ self.X[:36].T
        base = {'kind': 'roberta', 'encoder': {'K_train': K, 'empty_train': self.ctx['empty'][:36], 'manifest_source': {'test': True}},
                'cv_cache': Path(self.tmp.name) / 'tfidf_test'}
        with patch.object(experiment, 'lexical_base', return_value=base), patch.object(experiment, 'FAMILIES', ['estilo_writing19_ridge', 'estilo_lexical66_ridge']):
            a = experiment.calibration(self.ctx, self.y, indices, seed)
            b = experiment.calibration(self.ctx, changed, indices, seed)
        np.testing.assert_array_equal(a[0][heldout], b[0][heldout])
        self.assertEqual([r for r in a[2] if r['meta_fold'] == 0], [r for r in b[2] if r['meta_fold'] == 0])

    def test_risk_flags_distinguish_direct_and_correlated_self_report(self):
        self.assertIn('explicit_bigfive_current_rules', risk_flags('My openness is 83'))
        self.assertIn('multi_letter_numeric_scores', risk_flags('O: 30 C=80 E: 42 A:50 N:90'))
        self.assertNotIn('multi_letter_numeric_scores', risk_flags('C: 30'))
        self.assertIn('mbti_self_report', risk_flags("I'm an INTP"))
        self.assertNotIn('explicit_bigfive_current_rules', risk_flags("I'm an INTP"))

    def test_direct_disclosure_review_requires_all_five_letters_or_ocean_result(self):
        self.assertIn('complete_five_letter_score_list', direct_flags('O: 0.8 C: 0.667 E: 0.094 A: 0.583 N: 0.406'))
        self.assertFalse(direct_flags('E=16 Gameboy E=3 z80 E=1 8080'))
        self.assertFalse(direct_flags('A: 40 C: 30 E: 20'))
        self.assertFalse(direct_flags('The ocean is a test of endurance.'))
        self.assertIn('ocean_percentage_result', direct_flags('I took the OCEAN test and scored a 100% into neurotic.'))

    def test_catboost_and_svr_preserve_masks_empty_policy_and_serialized_inference(self):
        fit, valid = np.arange(25), np.array([0, 26, 27, 28])
        original_configurations = experiment.configurations
        for name in ('estilo_all85_catboost', 'estilo_all85_svr_rbf'):
            config = original_configurations(experiment.SPECS[name])[0]
            if 'iterations' in config:
                config = {**config, 'iterations': 4}
            with patch.object(experiment, 'configurations', return_value=[config]):
                values, record = experiment.fit_predict(self.ctx, name, self.y, fit, valid, np.zeros(5, int), True)
            self.assertTrue(np.isfinite(values).all())
            np.testing.assert_array_equal(values[0], np.nanmean(self.y[fit], axis=0))
            np.testing.assert_allclose(experiment.predict_saved(self.ctx, record, valid), values, atol=1e-10)

    def test_marker_control_changes_only_three_columns_and_recovers_link_frequency(self):
        import pandas as pd
        root = Path(self.tmp.name)
        original = root / 'data/features_v2/estilo_original'
        original.mkdir(parents=True)
        processed = root / 'data/processed_v2'
        processed.mkdir(parents=True)
        posts = ['I LOVE <URL>!', 'Why <USER>? \n Literal post separator']
        doc = ' \n '.join(posts)
        values = estilo.features(doc, 2)
        X = np.array([[values[c] for c in COLUMNS]])
        np.save(original / 'X_train.npy', X)
        np.save(original / 'X_test.npy', np.zeros((1, 85)))
        pd.DataFrame([{'username': 'a', 'clean_posts': 2}]).to_csv(original / 'rows_train.csv', index=False)
        pd.DataFrame([{'username': 'empty', 'clean_posts': 0}]).to_csv(original / 'rows_test.csv', index=False)
        (original / 'manifest.json').write_text(json.dumps({'n_train': 1, 'n_test': 1}))
        with (processed / 'posts_clean.csv').open('w', newline='') as f:
            writer = csv.writer(f); writer.writerow(['source_post_id', 'username', 'body'])
            writer.writerows([[i, 'a', p] for i, p in enumerate(posts, 1)])
        prepare_control(root)
        fixed = np.load(root / 'data/features_v2/estilo_marker_control/X_train.npy')
        other = [i for i, c in enumerate(COLUMNS) if c not in ('url', 'caps', 'allcaps')]
        np.testing.assert_array_equal(fixed[:, other], X[:, other])
        self.assertAlmostEqual(fixed[0, COLUMNS.index('url')], 1/len(doc.split(' \n ')))
        lowered = estilo.features(doc.replace('<URL>', '<url>').replace('<USER>', '<user>'), 2)
        self.assertAlmostEqual(fixed[0, COLUMNS.index('caps')], lowered['caps'])
        self.assertAlmostEqual(fixed[0, COLUMNS.index('allcaps')], lowered['allcaps'])
        self.assertFalse(np.load(root / 'data/features_v2/estilo_marker_control/X_test.npy').any())


if __name__ == '__main__':
    unittest.main()
