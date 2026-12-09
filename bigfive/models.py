"""Masked Ridge, CatBoost heads, metrics and per-trait convex fusion.

All hyperparameters and fusion weights must be selected on training/inner OOF
rows by the experiment. No external labels are used here.
"""

import numpy as np
from scipy import linalg, sparse

from bigfive.corpus import TRAITS, SEED

RASGOS = TRAITS

def trait_means(y):
    y = np.asarray(y, dtype=np.float64)
    if not np.isfinite(y).any(axis=0).all():
        raise ValueError('Each trait needs an observed training label')
    return np.nanmean(y, axis=0)


def rmse_by_trait(y, predictions):
    y, predictions = np.asarray(y), np.asarray(predictions)
    if y.shape != predictions.shape or y.ndim != 2 or y.shape[1] != len(RASGOS):
        raise ValueError('Expected aligned author-by-five arrays')
    if not np.isfinite(predictions).all():
        raise ValueError('All authors need five finite predictions')
    scores = []
    for j in range(len(RASGOS)):
        observed = np.isfinite(y[:, j])
        scores.append(float(np.sqrt(np.mean((y[observed, j] - predictions[observed, j]) ** 2)))
                      if observed.any() else float('nan'))
    return np.asarray(scores)

def gram_matrices(X_train, X_validation):
    X_train = X_train.astype(np.float64, copy=False)
    X_validation = X_validation.astype(np.float64, copy=False)
    return (X_train @ X_train.T).toarray(), (X_validation @ X_train.T).toarray()


def ridge_grid(K_train, K_validation, y_train, empty_validation, alphas,
               return_solutions=False):
    """Ridge with intercept, independent missing-label masks, and zero-text prior.

    One centered-kernel eigendecomposition per trait solves every alpha.
    Centering is recomputed using only that trait's observed training authors.
    """
    y_train = np.asarray(y_train, dtype=np.float64)
    alphas = np.asarray(alphas, dtype=np.float64)
    if np.any(alphas <= 0):
        raise ValueError('Ridge alphas must be positive')
    predictions = np.empty((len(K_validation), len(RASGOS), len(alphas)))
    solutions = []
    for j in range(len(RASGOS)):
        observed = np.flatnonzero(np.isfinite(y_train[:, j]))
        if not len(observed):
            raise ValueError(f'No training labels for {RASGOS[j]}')
        y = y_train[observed, j]
        prior = float(y.mean())
        K = K_train[np.ix_(observed, observed)]
        column_mean = K.mean(axis=0)
        grand_mean = float(column_mean.mean())
        centered = K - column_mean[None, :] - column_mean[:, None] + grand_mean
        values, vectors = linalg.eigh(centered, check_finite=False)
        values = np.maximum(values, 0)
        dual = vectors @ ((vectors.T @ (y - prior))[:, None] / (values[:, None] + alphas))
        V = K_validation[:, observed]
        V = V - V.mean(axis=1)[:, None] - column_mean[None, :] + grand_mean
        predictions[:, j, :] = V @ dual + prior
        predictions[np.asarray(empty_validation, dtype=bool), j, :] = prior
        if return_solutions:
            solutions.append({'observed': observed, 'prior': prior,
                              'column_mean': column_mean, 'dual': dual})
    return np.clip(predictions, 0, 100), solutions


def fit_final_ridge(X_train, X_test, y, selected_alphas, gram=None):
    unique_alphas = np.unique(selected_alphas)
    K, V = gram_matrices(X_train, X_test) if gram is None else gram
    predictions, solutions = ridge_grid(K, V, y, X_test.getnnz(axis=1) == 0,
                                         unique_alphas, return_solutions=True)
    coefficients = np.empty((X_train.shape[1], len(RASGOS)), dtype=np.float64)
    intercepts, priors = [], []
    X_train64 = X_train.astype(np.float64, copy=False)
    for j, solution in enumerate(solutions):
        a = int(np.flatnonzero(unique_alphas == selected_alphas[j])[0])
        dual = solution['dual'][:, a]
        coefficients[:, j] = X_train64[solution['observed']].T @ dual
        intercepts.append(solution['prior'] - solution['column_mean'] @ dual)
        priors.append(solution['prior'])
    model = {'coef': coefficients, 'intercept': np.asarray(intercepts),
             'prior': np.asarray(priors), 'alphas': np.asarray(selected_alphas),
             'traits': RASGOS, 'empty_policy': 'training_target_mean'}
    pred_test = predict_ridge(model, X_test)
    reference = np.column_stack([
        predictions[:, j, int(np.flatnonzero(unique_alphas == selected_alphas[j])[0])]
        for j in range(len(RASGOS))])
    np.testing.assert_allclose(pred_test, reference, atol=1e-7)
    return model, pred_test


def predict_ridge(model, X):
    predictions = X.astype(np.float64, copy=False) @ model['coef'] + model['intercept']
    predictions[X.getnnz(axis=1) == 0] = model['prior']
    return np.clip(predictions, 0, 100)

def convex_weights(y, lexical, neural):
    """One constrained least-squares coefficient per trait; ignore missing labels."""
    y, lexical, neural = map(np.asarray, (y, lexical, neural))
    if y.shape != lexical.shape or y.shape != neural.shape or y.shape[1] != len(RASGOS):
        raise ValueError('Expected aligned author-by-five arrays')
    if not np.isfinite(lexical).all() or not np.isfinite(neural).all():
        raise ValueError('Fusion needs finite base predictions for every author')
    weights = []
    for j in range(len(RASGOS)):
        mask = np.isfinite(y[:, j])
        if not mask.any():
            raise ValueError('Each trait needs an observed calibration label')
        difference = neural[mask, j] - lexical[mask, j]
        denominator = difference @ difference
        weight = (difference @ (y[mask, j] - lexical[mask, j])) / denominator if denominator > 0 else 0.0
        weights.append(np.clip(weight, 0, 1))
    return np.asarray(weights)


def fuse_predictions(lexical, neural, weights):
    weights = np.asarray(weights)
    if weights.shape != (len(RASGOS),) or np.any((weights < 0) | (weights > 1)):
        raise ValueError('Expected five weights in [0, 1]')
    return np.clip((1 - weights) * lexical + weights * neural, 0, 100)


def metrics(y, predictions):
    per_trait = rmse_by_trait(y, predictions)
    observed = np.isfinite(y)
    return {'RMSE_global': float(np.sqrt(np.mean((np.asarray(y)[observed] - np.asarray(predictions)[observed]) ** 2))),
            'RMSE_medio': float(np.nanmean(per_trait)),
            'por_rasgo': dict(zip(TRAITS, per_trait.tolist()))}


def fit_catboost(X, y, configs, *, thread_count=2):
    """Fit five heads using per-trait configurations selected inside validation."""
    from catboost import CatBoostRegressor
    X, y = np.asarray(X), np.asarray(y, dtype=np.float64)
    if y.shape != (len(X), 5) or len(configs) != 5:
        raise ValueError('Expected author-by-five labels and five configurations')
    prior = trait_means(y)
    heads = {}
    for j, config in enumerate(configs):
        estimator = CatBoostRegressor(**config, loss_function='RMSE', random_seed=SEED+j,
                                      task_type='CPU', thread_count=thread_count, verbose=False,
                                      allow_writing_files=False, bootstrap_type='No')
        observed = np.isfinite(y[:, j])
        estimator.fit(X[observed], y[observed, j])
        heads[j] = {'estimator': estimator, 'config': dict(config)}
    return {'heads': heads, 'prior': prior}


def predict_catboost(model, X, empty):
    X = np.asarray(X)
    predictions = np.column_stack([model['heads'][j]['estimator'].predict(X) for j in range(5)])
    predictions[np.asarray(empty, dtype=bool)] = model['prior']
    return np.clip(predictions, 0, 100)
