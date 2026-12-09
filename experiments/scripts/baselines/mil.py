"""Frozen-block MIL: uniform control and independent linear trait attention."""

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from baselines.common import N_FOLDS, RASGOS, SEMILLA, result_tables, rmse_by_trait
from baselines.late_fusion import ALPHAS
from baselines.lexical import ridge_grid
from features.roberta import atomic_json
from features.tfidf import fingerprint


QUERY_L2 = (0.1, 0.01, 0.001)  # Stronger query regularization wins exact ties.
TRAINING = {'learning_rate': 0.003, 'adam_epsilon': 1e-7, 'max_epochs': 200,
            'patience': 20, 'min_delta_rmse': 0.001, 'target_scale': 100.0}


def configure_device(device):
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; this experiment must not silently switch to CPU')
    torch.manual_seed(SEMILLA)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class LinearTraitMIL(nn.Module):
    """Independent candidates/traits; the control fixes every query to zero.

    The candidate axis only vectorizes independent fits. There are no shared
    trainable projections, nonlinear heads, dropout or encoder parameters.
    """

    def __init__(self, hidden_size, n_candidates=1, attention=False, target_scale=100.0):
        super().__init__()
        shape = (n_candidates, len(RASGOS), hidden_size)
        self.queries = nn.Parameter(torch.zeros(shape), requires_grad=attention)
        self.head = nn.Parameter(torch.zeros(shape))
        self.bias = nn.Parameter(torch.zeros(n_candidates, len(RASGOS)))
        self.register_buffer('prior', torch.zeros(len(RASGOS)))
        self.target_scale = target_scale
        self.attention = attention

    def pool(self, bags, mask):
        batch, blocks, hidden = bags.shape
        candidates, traits, _ = self.queries.shape
        logits = (bags.reshape(batch * blocks, hidden) @ self.queries.reshape(candidates * traits, hidden).T)
        logits = logits.reshape(batch, blocks, candidates, traits).permute(0, 2, 3, 1)
        valid = mask[:, None, None, :]
        logits = logits.masked_fill(~valid, -torch.finfo(logits.dtype).max)
        weights = torch.softmax(logits, dim=-1) * valid
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1)
        pooled = torch.bmm(weights.reshape(batch, candidates * traits, blocks), bags)
        pooled = F.normalize(pooled, p=2, dim=-1, eps=1e-12).reshape(batch, candidates, traits, hidden)
        return pooled, weights

    def residual(self, bags, mask):
        pooled, weights = self.pool(bags, mask)
        residual = (pooled * self.head[None]).sum(dim=-1) + self.bias[None]
        return residual.permute(1, 0, 2), weights

    def forward(self, bags, mask, empty_prior=True, return_weights=False):
        residual, weights = self.residual(bags, mask)
        predictions = self.prior[None, None] + self.target_scale * residual
        if empty_prior:
            predictions = torch.where(mask.any(dim=1)[None, :, None], predictions, self.prior[None, None])
        return (predictions, weights) if return_weights else predictions


def masked_objective(model, bags, mask, targets, alpha, query_l2):
    observed = torch.isfinite(targets)
    counts = observed.sum(dim=0)
    if not bool((counts > 0).all()):
        raise ValueError('Each training trait needs an observed label')
    target = torch.where(observed, (targets - model.prior) / model.target_scale, 0)
    residual, _ = model.residual(bags, mask)
    mse = (((residual - target[None]) ** 2) * observed[None]).sum(dim=1) / counts[None]
    regularization = alpha / counts[None] * model.head.square().sum(dim=-1)
    regularization = regularization + query_l2 * model.queries.square().sum(dim=-1)
    # Empty training rows have zero features and participate in the intercept,
    # exactly as in the Ridge warm start. Inference uses the shared prior rule.
    return mse + regularization, mse


def _atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as f:
        temporary = Path(f.name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_mil_bags(datos, device='cuda'):
    configure_device(device)
    source = datos['root'] / 'data/features_v2/roberta_frozen_blocks'
    manifest = json.loads((source / 'manifest.json').read_text())
    if not manifest.get('complete') or manifest['signature']['max_blocks'] != 64:
        raise ValueError('Complete cached 64-block embeddings are required')
    if manifest['signature']['data_sources'] != json.loads((datos['features_dir'] / 'manifest.json').read_text())['sources']:
        raise ValueError('Block embeddings and author dataset have different sources')
    for name, digest in manifest['block_embeddings']['hashes'].items():
        assert fingerprint(source / name)['sha256'] == digest
    import csv
    rows_authors = []
    for split in ('train', 'test'):
        with (source / f'rows_{split}.csv').open(newline='') as f:
            rows_authors.extend(csv.DictReader(f))
    authors = datos['train'] + datos['test']
    assert [a['username'] for a in authors] == [a['username'] for a in rows_authors]
    vectors = np.load(source / 'E_blocks.npy', mmap_mode='r')
    author_rows = np.load(source / 'author_rows.npy')
    counts = np.bincount(author_rows, minlength=len(authors))
    assert counts.max() <= 64 and np.isfinite(vectors).all()
    np.testing.assert_array_equal(author_rows, np.repeat(np.arange(len(authors)), counts))
    np.testing.assert_array_equal(counts[:len(datos['train'])] == 0, datos['posts_train'] == 0)
    np.testing.assert_array_equal(counts[len(datos['train']):] == 0, datos['posts_test'] == 0)
    padded = np.zeros((len(authors), 64, vectors.shape[1]), dtype=np.float32)
    block_indices = np.full((len(authors), 64), -1, dtype=np.int32)
    offset = 0
    for row, count in enumerate(counts):
        padded[row, :count] = vectors[offset:offset+count]
        block_indices[row, :count] = np.arange(offset, offset+count)
        offset += count
    mask_np = block_indices >= 0
    bags = torch.as_tensor(padded, device=device)
    mask = torch.as_tensor(mask_np, device=device)
    with torch.no_grad():
        control = LinearTraitMIL(vectors.shape[1]).to(device)
        pooled, _ = control.pool(bags, mask)
        features = pooled[:, 0, 0].cpu().numpy()
        assert torch.allclose(pooled[:, 0], pooled[:, 0, :1].expand_as(pooled[:, 0]), atol=1e-6, rtol=0)
    original = np.concatenate([np.load(source / f'E_{split}.npy') for split in ('train', 'test')])
    difference = float(np.abs(features - original).max())
    assert difference < 2e-6, difference
    signature = {'parent_block_embeddings': fingerprint(source / 'manifest.json'),
                 'device': device, 'gpu': torch.cuda.get_device_name() if device == 'cuda' else None,
                 'dtype': 'float32', 'tf32': False, 'deterministic_algorithms': True,
                 'block_count': 64, 'pooling': 'weighted mean of raw blocks followed by author L2',
                 'versions': {p: version(p) for p in ('torch', 'numpy', 'scipy')}, 'version': 1}
    directory = datos['root'] / 'data/features_v2/mil_64'
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'manifest.json').exists():
        existing = json.loads((directory / 'manifest.json').read_text())
        if existing['signature'] != signature:
            raise ValueError('MIL cache has a different device, precision or source')
        np.testing.assert_array_equal(features, np.load(directory / 'uniform_features.npy'))
        np.testing.assert_array_equal(block_indices, np.load(directory / 'bag_block_indices.npy'))
    else:
        np.save(directory / 'uniform_features.npy', features)
        np.save(directory / 'bag_block_indices.npy', block_indices)
        np.save(directory / 'mask.npy', mask_np)
        atomic_json(directory / 'manifest.json', {
            'signature': signature, 'n_train': len(datos['train']), 'n_test': len(datos['test']),
            'block_vectors_shape': list(vectors.shape), 'bag_shape': list(padded.shape),
            'encoder_inference_performed': False, 'max_uniform_difference_vs_previous': difference,
            'hashes': {name: fingerprint(directory / name)['sha256'] for name in
                       ('uniform_features.npy', 'bag_block_indices.npy', 'mask.npy')}})
    del padded, pooled, control
    return {'bags': bags, 'mask': mask, 'features': features, 'counts': counts,
            'block_indices': block_indices, 'device': device, 'cache_dir': directory / 'training_cache',
            'signature': fingerprint(directory / 'manifest.json')}


def ridge_initializations(data, y, indices, alphas=ALPHAS):
    indices = np.asarray(indices)
    signature = {'source': data['signature'], 'indices': indices.tolist(),
                 'labels': hashlib.sha256(np.asarray(y[indices], dtype=np.float64).tobytes()).hexdigest(),
                 'alphas': np.asarray(alphas).tolist(), 'kind': 'ridge_initialization', 'version': 1}
    serialized = json.dumps(signature, sort_keys=True)
    path = Path(data['cache_dir']) / ('init_' + hashlib.sha256(serialized.encode()).hexdigest() + '.npz')
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            assert saved['signature'].item() == serialized
            return {key: saved[key] for key in ('head', 'intercept', 'prior')}
    X = data['features'][indices].astype(np.float64)
    K = X @ X.T
    with threadpool_limits(limits=4):
        _, solutions = ridge_grid(K, K[:1], y[indices], np.zeros(1, bool), alphas, return_solutions=True)
        head = np.empty((len(alphas), len(RASGOS), X.shape[1]))
        intercept = np.empty((len(alphas), len(RASGOS)))
        prior = np.empty(len(RASGOS))
        for r, solution in enumerate(solutions):
            head[:, r] = (X[solution['observed']].T @ solution['dual']).T
            intercept[:, r] = solution['prior'] - solution['column_mean'] @ solution['dual']
            prior[r] = solution['prior']
    _atomic_npz(path, signature=np.asarray(serialized), head=head, intercept=intercept, prior=prior)
    return {'head': head, 'intercept': intercept, 'prior': prior}


def candidates_for(attention, alphas=ALPHAS, query_l2=QUERY_L2):
    return [(float(alpha), float(q)) for alpha in alphas for q in (query_l2 if attention else (0.0,))]


def _initialized_model(data, y, indices, alpha, attention, settings, alphas=ALPHAS):
    # alpha is candidate x trait, allowing independent final choices per trait.
    initial = ridge_initializations(data, y, indices, alphas)
    C, R = alpha.shape
    head = np.empty((C, R, data['features'].shape[1]))
    bias = np.empty((C, R))
    for c in range(C):
        for r in range(R):
            a = int(np.flatnonzero(np.asarray(alphas) == alpha[c, r])[0])
            head[c, r] = initial['head'][a, r] / settings['target_scale']
            bias[c, r] = (initial['intercept'][a, r] - initial['prior'][r]) / settings['target_scale']
    model = LinearTraitMIL(data['features'].shape[1], C, attention, settings['target_scale']).to(data['device'])
    with torch.no_grad():
        model.head.copy_(torch.as_tensor(head, device=data['device']))
        model.bias.copy_(torch.as_tensor(bias, device=data['device']))
        model.prior.copy_(torch.as_tensor(initial['prior'], device=data['device']))
    return model


def _snapshot(model):
    return {name: getattr(model, name).detach().clone() for name in ('head', 'bias', 'queries')}


def fit_grid(data, y, train_indices, validation_indices, attention, candidates=None, settings=None,
             seed=SEMILLA, alphas=ALPHAS):
    """Inner validation selects epochs only; all indices belong to outer train."""
    settings = dict(TRAINING if settings is None else settings)
    candidates = candidates_for(attention, alphas) if candidates is None else candidates
    fit, valid = np.asarray(train_indices), np.asarray(validation_indices)
    if set(fit) & set(valid):
        raise ValueError('Training and early-stopping validation must be disjoint')
    signature = {'data': data['signature'], 'train': fit.tolist(), 'validation': valid.tolist(),
                 'labels': hashlib.sha256(np.asarray(y[np.r_[fit, valid]], dtype=np.float64).tobytes()).hexdigest(),
                 'attention': attention, 'candidates': candidates, 'settings': settings, 'seed': int(seed),
                 'engine_sha256': fingerprint(Path(__file__))['sha256'], 'version': 1}
    serialized = json.dumps(signature, sort_keys=True)
    path = Path(data['cache_dir']) / ('grid_' + hashlib.sha256(serialized.encode()).hexdigest() + '.npz')
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            assert saved['signature'].item() == serialized
            return {key: saved[key] for key in saved.files if key != 'signature'}
    torch.manual_seed(seed)
    started = time.perf_counter()
    device = data['device']
    alpha_np = np.repeat(np.asarray(candidates)[:, :1], len(RASGOS), axis=1)
    query_np = np.repeat(np.asarray(candidates)[:, 1:2], len(RASGOS), axis=1)
    model = _initialized_model(data, y, fit, alpha_np, attention, settings, alphas)
    alpha = torch.as_tensor(alpha_np, dtype=torch.float32, device=device)
    qreg = torch.as_tensor(query_np, dtype=torch.float32, device=device)
    train_bags, train_mask = data['bags'][fit], data['mask'][fit]
    val_bags, val_mask = data['bags'][valid], data['mask'][valid]
    targets = torch.as_tensor(y[fit], dtype=torch.float32, device=device)
    observed = torch.as_tensor(np.isfinite(y[valid]), device=device)
    val_targets = torch.as_tensor(np.nan_to_num(y[valid]), dtype=torch.float32, device=device)
    counts = observed.sum(dim=0)
    if not bool((counts > 0).all()):
        raise ValueError('Each early-stopping trait needs a validation label')
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=settings['learning_rate'], eps=settings['adam_epsilon'])
    shape = (len(candidates), len(RASGOS))
    best_scores, best_epochs = np.full(shape, np.inf), np.zeros(shape, dtype=int)
    wait, alive = np.zeros(shape, dtype=int), np.ones(shape, bool)
    stop_epochs = np.full(shape, settings['max_epochs'], dtype=int)
    best_state = _snapshot(model)
    best_predictions = torch.zeros((len(candidates), len(valid), len(RASGOS)), device=device)
    train_history, val_history = [], []
    for epoch in range(settings['max_epochs'] + 1):
        objective, mse = masked_objective(model, train_bags, train_mask, targets, alpha, qreg)
        with torch.no_grad():
            predictions = model(val_bags, val_mask).clamp(0, 100)
            errors = ((predictions - val_targets[None]) ** 2) * observed[None]
            scores = torch.sqrt(errors.sum(dim=1) / counts[None]).cpu().numpy()
            train_history.append(mse.detach().cpu().numpy())
            val_history.append(scores)
            improved = alive & (scores < best_scores - settings['min_delta_rmse'])
            best_scores[improved] = scores[improved]
            best_epochs[improved] = epoch
            wait[improved] = 0
            wait[alive & ~improved] += 1
            changed = torch.as_tensor(improved, device=device)
            for name in best_state:
                gate = changed if name == 'bias' else changed[:, :, None]
                best_state[name] = torch.where(gate, getattr(model, name), best_state[name])
            best_predictions = torch.where(changed[:, None], predictions, best_predictions)
            stopped = alive & (wait >= settings['patience'])
            stop_epochs[stopped] = epoch
            alive[stopped] = False
        if epoch == settings['max_epochs'] or not alive.any():
            break
        optimizer.zero_grad(set_to_none=True)
        objective.sum().backward()
        optimizer.step()
    result = {'predictions': best_predictions.cpu().numpy(), 'best_epochs': best_epochs,
              'stop_epochs': stop_epochs, 'train_history': np.asarray(train_history),
              'val_history': np.asarray(val_history), 'seconds': np.asarray(time.perf_counter() - started),
              **{name: value.cpu().numpy() for name, value in best_state.items()},
              'prior': model.prior.detach().cpu().numpy()}
    _atomic_npz(path, signature=np.asarray(serialized), **result)
    return result


def refit_fixed_epochs(data, y, indices, attention, selected_alpha, selected_query_l2, epochs,
                       settings=None, alphas=ALPHAS):
    """Refit without any validation labels; each trait uses its selected epoch count."""
    settings = dict(TRAINING if settings is None else settings)
    indices = np.asarray(indices)
    epochs = np.asarray(epochs, dtype=int)
    if epochs.shape != (len(RASGOS),) or np.any(epochs < 0):
        raise ValueError('Expected five nonnegative fixed epoch counts')
    device = data['device']
    model = _initialized_model(data, y, indices, np.asarray(selected_alpha)[None], attention, settings, alphas)
    alpha = torch.as_tensor(np.asarray(selected_alpha)[None], dtype=torch.float32, device=device)
    qreg = torch.as_tensor(np.asarray(selected_query_l2)[None], dtype=torch.float32, device=device)
    bags, mask = data['bags'][indices], data['mask'][indices]
    targets = torch.as_tensor(y[indices], dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=settings['learning_rate'], eps=settings['adam_epsilon'])
    selected_state = _snapshot(model)
    history = []
    for epoch in range(int(epochs.max()) + 1):
        objective, mse = masked_objective(model, bags, mask, targets, alpha, qreg)
        history.append(mse.detach().cpu().numpy()[0])
        with torch.no_grad():
            changed = torch.as_tensor((epochs == epoch)[None], device=device)
            for name in selected_state:
                gate = changed if name == 'bias' else changed[:, :, None]
                selected_state[name] = torch.where(gate, getattr(model, name), selected_state[name])
        if epoch == int(epochs.max()):
            break
        optimizer.zero_grad(set_to_none=True)
        objective.sum().backward()
        optimizer.step()
    state = {name: value.detach().cpu().numpy()[0] for name, value in selected_state.items()}
    state['prior'] = model.prior.detach().cpu().numpy()
    return {'kind': 'mil_trait_attention_linear' if attention else 'mil_mean_linear',
            'attention': attention, 'state': state, 'target_scale': settings['target_scale'],
            'prior_precise': np.nanmean(y[indices], axis=0),
            'alpha': np.asarray(selected_alpha), 'query_l2': np.asarray(selected_query_l2),
            'epochs': epochs, 'traits': RASGOS}, np.asarray(history)


def predict_mil(model_record, data, indices, batch_size=256):
    state = model_record['state']
    model = LinearTraitMIL(state['head'].shape[-1], attention=model_record['attention'],
                           target_scale=model_record['target_scale']).to(data['device'])
    with torch.no_grad():
        for name in ('head', 'bias', 'queries'):
            getattr(model, name).copy_(torch.as_tensor(state[name][None], device=data['device']))
        model.prior.copy_(torch.as_tensor(state['prior'], device=data['device']))
        predictions, attention = [], []
        indices = np.asarray(indices)
        for start in range(0, len(indices), batch_size):
            rows = indices[start:start+batch_size]
            values, weights = model(data['bags'][rows], data['mask'][rows], return_weights=True)
            predictions.append(values[0].clamp(0, 100).cpu().numpy())
            attention.append(weights[:, 0].permute(0, 2, 1).cpu().numpy())
    values = np.concatenate(predictions).astype(np.float64)
    empty = ~data['mask'][indices].any(dim=1).cpu().numpy()
    values[empty] = model_record.get('prior_precise', state['prior'])
    return values, np.concatenate(attention)
