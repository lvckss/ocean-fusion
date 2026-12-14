"""Nested author evaluation with honest fixed-candidate calibration predictions.

Outer evaluation labels never select a scaler, epoch, candidate or fusion weight.
Each inner calibration author is also excluded from early stopping: epochs are
chosen on a separate split of inner TRAIN and then refitted on inner TRAIN.
"""

import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import KFold, train_test_split
from threadpoolctl import threadpool_limits
import torch

from bigfive.corpus import TRAITS, assign_folds, read_authors
from bigfive.models import fit_final_ridge, ridge_grid, rmse_by_trait
from bigfive.mil import (BagStore, SemanticMIL, atomic_numpy, atomic_torch, author_mse,
                         digest, fit_normalizer, mean_features, memory_meter, microbatches)
from bigfive.post_embeddings import atomic_json, fingerprint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_protocol():
    return json.loads((HERE / 'protocol.json').read_text())


def code_signature():
    paths = [ROOT / f'bigfive/{name}.py' for name in ['mil','models','corpus','post_embeddings']]
    paths += [*sorted(HERE.glob('*.py')), HERE / 'protocol.json']
    return {str(p.relative_to(ROOT)): fingerprint(p)['sha256'] for p in paths}


def configure(device, seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    if str(device).startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; the suite never silently switches to CPU')
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def dataset(root=ROOT):
    root = Path(root)
    train = read_authors(root / 'data/authors_train.csv', 'train')
    test = read_authors(root / 'data/authors_test.csv', 'test')
    y = np.asarray([a['labels'] for a in train], dtype=np.float64)
    folds = assign_folds(len(train))
    reference = pd.read_csv(root / 'data/features_v3/tfidf_full/folds.csv')
    if reference.username.tolist() != [a['username'] for a in train]:
        raise ValueError('TF-IDF and semantic author order differ')
    np.testing.assert_array_equal(folds, reference.fold)
    np.testing.assert_array_equal(y, np.load(root / 'data/features_v3/tfidf_full/targets_train.npy'))
    np.testing.assert_array_equal(np.isfinite(y), np.load(root / 'data/features_v3/tfidf_full/target_mask_train.npy'))
    return {'train': train, 'test': test, 'authors': train+test, 'y': y, 'folds': folds}


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}


def _rng():
    return {'cpu': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def _restore_rng(state):
    torch.set_rng_state(state['cpu'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


class Trainer:
    def __init__(self, data, y, output, protocol, device='cuda', progress=None):
        self.data, self.y, self.output = data, np.asarray(y, dtype=np.float64), Path(output)
        self.protocol, self.device, self.progress = protocol, device, progress
        self.code = digest(code_signature())

    def status(self, **fields):
        if self.progress:
            self.progress(**fields)

    def build(self, record):
        model = SemanticMIL(self.data.dimension, record['kind'], record['normalizer'],
                            record['prior'], self.protocol['hidden'], self.protocol['dropout']).to(self.device)
        model.load_state_dict(record['state'])
        return model

    def predict(self, record, authors, on_attention=None, model=None):
        authors = np.asarray(authors, dtype=np.int64)
        own_model = model is None
        model = self.build(record) if own_model else model
        model.eval(); started = time.perf_counter()
        positions = {int(a): i for i,a in enumerate(authors)}
        output = np.empty((len(authors), 5), dtype=np.float64)
        cuda = str(self.device).startswith('cuda')
        features = mean_features(self.data, record['normalizer'], authors) if record['kind']=='mean_mlp' else None
        with torch.inference_mode():
            for rows in microbatches(authors, self.data.counts, self.protocol['post_padding_budget']):
                local = [positions[int(a)] for a in rows]
                with torch.autocast(device_type='cuda' if cuda else 'cpu', dtype=torch.bfloat16, enabled=cuda):
                    if record['kind'] == 'mean_mlp':
                        X = torch.as_tensor(features[local], device=self.device)
                        prediction = model.forward_means(X, torch.as_tensor(self.data.counts[rows]>0, device=self.device))
                        weights = None
                    else:
                        X, mask = self.data.padded(rows, self.device)
                        prediction, weights = model(X, mask, return_attention=True)
                output[local] = prediction.float().clamp(0,100).cpu().numpy()
                if on_attention and weights is not None:
                    weights = weights.float().cpu().numpy()
                    for j, author in enumerate(rows):
                        n = self.data.counts[author]
                        on_attention(int(author), self.data.rows(author), weights[j, :, :n].T)
        output[self.data.counts[authors]==0] = record['prior']
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter()-started
        if own_model:
            del model
        return output, elapsed

    def fit(self, kind, candidate, fit, seed, *, stop=None, epochs=None):
        fit = np.asarray(fit, dtype=np.int64)
        stop = None if stop is None else np.asarray(stop, dtype=np.int64)
        if stop is not None and np.intersect1d(fit, stop).size:
            raise ValueError('Early stopping authors overlap training')
        if stop is None and epochs is None:
            raise ValueError('Fixed refits need an internally selected epoch count')
        if not np.isfinite(self.y[fit]).any(0).all():
            raise ValueError('Every trait needs observed training labels')
        signature = {'source': self.data.source, 'code': self.code, 'kind': kind,
                     'candidate': candidate, 'protocol': self.protocol, 'fit': fit.tolist(),
                     'stop': None if stop is None else stop.tolist(), 'epochs': epochs,
                     'seed': int(seed), 'device': self.device,
                     'training_labels_sha256': hashlib.sha256(self.y[fit].tobytes()).hexdigest(),
                     'stopping_labels_sha256': None if stop is None else hashlib.sha256(self.y[stop].tobytes()).hexdigest()}
        key = digest(signature)
        directory = self.output / 'fits' / key
        directory.mkdir(parents=True, exist_ok=True)
        completed, checkpoint = directory / 'complete.pt', directory / 'checkpoint.pt'
        if completed.exists():
            record = torch.load(completed, map_location='cpu', weights_only=False)
            if record['signature'] != signature or not record['complete']:
                raise ValueError('Fit cache signature mismatch')
            return record
        configure(self.device, seed)
        normalizer = fit_normalizer(self.data, fit)
        prior = np.nanmean(self.y[fit], axis=0)
        model = SemanticMIL(self.data.dimension, kind, normalizer, prior,
                            self.protocol['hidden'], self.protocol['dropout']).to(self.device)
        head = [p for name,p in model.named_parameters() if name != 'queries']
        groups = [{'params': head, 'weight_decay': candidate['weight_decay']}]
        if model.queries is not None:
            groups.append({'params': [model.queries], 'weight_decay': self.protocol['attention_query_weight_decay']})
        optimizer = torch.optim.AdamW(groups, lr=candidate['learning_rate'])
        cuda = str(self.device).startswith('cuda')
        maximum = self.protocol['max_epochs'] if stop is not None else int(epochs)
        record = {'signature': signature, 'kind': kind, 'normalizer': normalizer, 'prior': prior,
                  'candidate': candidate, 'seed': seed,
                  'trainable_parameters': sum(p.numel() for p in model.parameters()),
                  'fit_indices': fit, 'training_label_mask': np.isfinite(self.y[fit]),
                  'path': str(completed), 'complete': False}
        epoch, best_epoch, wait = 0, 0, 0
        best_score, best_state, history, previous_seconds = float('inf'), None, [], 0.
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            if saved['signature'] != signature:
                raise ValueError('Checkpoint belongs to another fit')
            model.load_state_dict(saved['state']); optimizer.load_state_dict(saved['optimizer'])
            epoch, best_epoch, wait = saved['epoch'], saved['best_epoch'], saved['wait']
            best_score, best_state, history = saved['best_score'], saved['best_state'], saved['history']
            previous_seconds = saved['seconds']; _restore_rng(saved['rng'])
        features = mean_features(self.data, normalizer, fit) if kind=='mean_mlp' else None
        local_position = {int(a): i for i,a in enumerate(fit)}
        started = time.perf_counter()
        with memory_meter(self.device) as memory:
            while epoch < maximum and not (stop is not None and wait >= self.protocol['patience']):
                model.train()
                permutation = np.random.default_rng(seed+epoch).permutation(fit)
                total_loss, total_authors = 0., 0
                for start in range(0, len(fit), self.protocol['logical_batch_authors']):
                    logical = permutation[start:start+self.protocol['logical_batch_authors']]
                    denominator = int(np.isfinite(self.y[logical]).any(1).sum())
                    optimizer.zero_grad(set_to_none=True)
                    for rows in microbatches(logical, self.data.counts, self.protocol['post_padding_budget']):
                        targets = torch.as_tensor(self.y[rows], dtype=torch.float32, device=self.device)
                        with torch.autocast(device_type='cuda' if cuda else 'cpu', dtype=torch.bfloat16, enabled=cuda):
                            if kind == 'mean_mlp':
                                X = torch.as_tensor(features[[local_position[int(a)] for a in rows]], device=self.device)
                                prediction = model.forward_means(X, torch.as_tensor(self.data.counts[rows]>0, device=self.device), empty_prior=False)
                            else:
                                X, mask = self.data.padded(rows, self.device)
                                prediction = model(X, mask, empty_prior=False)
                            losses, observed = author_mse(prediction.float(), targets)
                            loss = losses[observed].sum()/max(denominator,1)
                        if not torch.isfinite(loss):
                            raise FloatingPointError('Nonfinite author MSE')
                        loss.backward()
                        total_loss += float(losses[observed].detach().sum().cpu())
                        total_authors += int(observed.sum())
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.protocol['gradient_clip_norm'], error_if_nonfinite=True)
                    optimizer.step()
                epoch += 1
                score = None
                record['state'] = _cpu_state(model)
                if stop is not None:
                    predictions, _ = self.predict(record, stop, model=model)
                    score = float(rmse_by_trait(self.y[stop], predictions).mean())
                    if not np.isfinite(score):
                        raise FloatingPointError('Invalid early-stopping score')
                    if score < best_score-self.protocol['min_delta_rmse']:
                        best_score, best_epoch, best_state, wait = score, epoch, _cpu_state(model), 0
                    else:
                        wait += 1
                else:
                    best_epoch, best_state = epoch, record['state']
                history.append({'epoch': epoch, 'training_author_mse': total_loss/max(total_authors,1)*10000,
                                'stopping_RMSE_medio': score})
                atomic_torch(checkpoint, {'signature': signature, 'state': _cpu_state(model),
                                         'optimizer': optimizer.state_dict(), 'epoch': epoch,
                                         'best_epoch': best_epoch, 'best_score': best_score, 'best_state': best_state,
                                         'wait': wait, 'history': history, 'rng': _rng(),
                                         'seconds': previous_seconds+time.perf_counter()-started})
                self.status(fit_key=key, kind=kind, epoch=epoch, max_epochs=maximum,
                            fit_authors=len(fit), stopping_score=score)
                if epoch == 1 or epoch % 5 == 0:
                    print(f'fit {kind} {key[:8]} epoch {epoch}/{maximum} stop={score}', flush=True)
        record.update(state=best_state or _cpu_state(model), best_epoch=best_epoch,
                      best_stopping_score=best_score if stop is not None else None,
                      epochs_executed=epoch, history=history,
                      training_seconds=previous_seconds+time.perf_counter()-started,
                      memory=memory, complete=True)
        atomic_torch(completed, record)
        del model, optimizer
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        return record

    def ridge_grid(self, fit, valid, alphas):
        normalizer = fit_normalizer(self.data, fit)
        A = mean_features(self.data, normalizer, fit).astype(np.float64)
        B = mean_features(self.data, normalizer, valid).astype(np.float64)
        with threadpool_limits(limits=4):
            prediction, _ = ridge_grid(A@A.T, B@A.T, self.y[fit], self.data.counts[valid]==0, alphas)
        return prediction

    def ridge_refit(self, fit, valid, alphas):
        signature = {'source': self.data.source, 'code': self.code, 'fit': fit.tolist(),
                     'alphas': alphas.tolist(), 'y': hashlib.sha256(self.y[fit].tobytes()).hexdigest()}
        path = self.output / 'ridge' / (digest(signature)+'.pt')
        started = time.perf_counter()
        if path.exists():
            record = torch.load(path, weights_only=False)
        else:
            normalizer = fit_normalizer(self.data, fit)
            A = sparse.csr_matrix(mean_features(self.data, normalizer, fit))
            with memory_meter('cpu') as memory, threadpool_limits(limits=4):
                model, _ = fit_final_ridge(A, sparse.csr_matrix((0,A.shape[1])), self.y[fit], alphas)
            record = {'model': model, 'normalizer': normalizer, 'fit_indices': fit,
                      'prior': np.nanmean(self.y[fit],axis=0), 'trainable_parameters': self.data.dimension*5+5,
                      'training_seconds': time.perf_counter()-started, 'memory': memory,
                      'signature': signature, 'path': str(path), 'complete': True}
            atomic_torch(path, record)
        started = time.perf_counter()
        B = mean_features(self.data, record['normalizer'], valid).astype(np.float64)
        prediction = B@record['model']['coef']+record['model']['intercept']
        prediction[self.data.counts[valid]==0] = record['prior']
        return record, np.clip(prediction,0,100), time.perf_counter()-started


def semantic_fold(trainer, kind, fit, valid, seed, directory, *, attention_factory=None, anchors=()):
    """Return all fixed-candidate crossfits and a training-only selected refit."""
    fit, valid, anchors = map(lambda x: np.asarray(x,dtype=np.int64), (fit, valid, anchors))
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    completed = directory / 'result.pt'
    signature = {'source': trainer.data.source, 'code': trainer.code, 'protocol': trainer.protocol,
                 'kind':kind, 'fit':fit.tolist(), 'valid':valid.tolist(), 'anchors':anchors.tolist(),
                 'seed':int(seed), 'training_labels_sha256':hashlib.sha256(trainer.y[fit].tobytes()).hexdigest()}
    if completed.exists():
        result = torch.load(completed, weights_only=False)
        if result['signature'] != signature:
            raise ValueError('Completed fold signature changed')
        return result
    started = time.perf_counter()
    cfg = trainer.protocol
    nc = len(cfg['ridge_alphas']) if kind=='mean_ridge' else len(cfg['candidates'])
    calibration = np.empty((len(fit),nc,5), dtype=np.float64)
    epochs = np.zeros((nc,cfg['inner_folds']),dtype=int)
    assignment = np.full(len(fit),-1,dtype=int)
    fit_paths = []; training_seconds = 0.; calibration_inference_seconds=0.; peak_ram = 0; peak_vram = 0
    def account(record):
        nonlocal training_seconds, peak_ram, peak_vram
        training_seconds += record['training_seconds']
        peak_ram = max(peak_ram, record['memory']['peak_ram_bytes'])
        peak_vram = max(peak_vram, record['memory']['peak_vram_reserved_bytes'])
        fit_paths.append(record['path'])
    for meta,(inside, heldout) in enumerate(KFold(cfg['inner_folds'],shuffle=True,random_state=seed).split(fit)):
        assignment[heldout] = meta
        inner_fit, inner_valid = fit[inside], fit[heldout]
        if kind == 'mean_ridge':
            tick = time.perf_counter()
            values = trainer.ridge_grid(inner_fit, inner_valid, cfg['ridge_alphas'])
            calibration[heldout] = values.transpose(0,2,1)
            training_seconds += time.perf_counter()-tick
        else:
            early_fit, early_stop = train_test_split(inner_fit, test_size=cfg['early_stop_fraction'],
                                                    random_state=seed+1000+meta)
            for candidate, settings in enumerate(cfg['candidates']):
                model_seed = seed+10000+meta*100+candidate
                trainer.status(kind=kind, stage='inner_early_stop', meta_fold=meta, candidate=candidate)
                early = trainer.fit(kind, settings, early_fit, model_seed, stop=early_stop)
                account(early); epochs[candidate,meta] = early['best_epoch']
                trainer.status(kind=kind, stage='inner_refit', meta_fold=meta, candidate=candidate)
                refit = trainer.fit(kind, settings, inner_fit, model_seed, epochs=int(early['best_epoch']))
                account(refit)
                calibration[heldout,candidate], seconds = trainer.predict(refit, inner_valid)
                calibration_inference_seconds += seconds
    scores = np.asarray([rmse_by_trait(trainer.y[fit], calibration[:,c]) for c in range(nc)])
    if kind == 'mean_ridge':
        chosen = scores.argmin(0)
        selected_cal = calibration[np.arange(len(fit))[:,None],chosen[None,:],np.arange(5)[None,:]]
        alphas = np.asarray(cfg['ridge_alphas'])[chosen]
        model, predictions, inference_seconds = trainer.ridge_refit(fit, valid, alphas)
        account(model)
        result = {'selected_candidate':chosen.tolist(), 'alphas':alphas.tolist(),
                  'selected_epochs':None, 'predictions':predictions, 'model_path':model['path']}
        replica = None
    else:
        chosen = int(scores.mean(1).argmin())
        selected_cal = calibration[:,chosen]
        selected_epochs = max(1,int(np.median(epochs[chosen])))
        settings = cfg['candidates'][chosen]
        trainer.status(kind=kind, stage='outer_refit', candidate=chosen)
        model = trainer.fit(kind, settings, fit, seed+90000+chosen, epochs=selected_epochs)
        account(model)
        all_rows = np.unique(np.r_[valid,anchors]) if kind in ('shared','htsa') else valid
        writer = attention_factory(0,valid,anchors) if attention_factory and kind in ('shared','htsa') else None
        values, inference_seconds = trainer.predict(model, all_rows, None if writer is None else writer.add)
        if writer:
            writer.finish()
        predictions = values[np.searchsorted(all_rows,valid)] if kind in ('shared','htsa') else values
        # A second seed uses the SAME chosen configuration and epoch count.
        trainer.status(kind=kind, stage='seed_replication', candidate=chosen)
        alternate = trainer.fit(kind, settings, fit, seed+90000+chosen+cfg['replicate_seed_offset'], epochs=selected_epochs)
        account(alternate)
        writer = attention_factory(1,valid,anchors) if attention_factory and kind in ('shared','htsa') else None
        other, extra_seconds = trainer.predict(alternate, all_rows, None if writer is None else writer.add)
        if writer:
            writer.finish()
        replica = other[np.searchsorted(all_rows,valid)] if kind in ('shared','htsa') else other
        inference_seconds += extra_seconds
        result = {'selected_candidate':chosen, 'selected_epochs':selected_epochs,
                  'alphas':None, 'predictions':predictions, 'model_path':model['path'],
                  'replicate_model_path':alternate['path']}
    result.update(signature=signature, calibration=selected_cal, fixed_candidate_calibration=calibration,
                  meta_folds=assignment, search_scores=scores, inner_epochs=epochs,
                  replica_predictions=replica, fit_paths=fit_paths, training_seconds=training_seconds,
                  inference_seconds=inference_seconds+calibration_inference_seconds,
                  calibration_inference_seconds=calibration_inference_seconds, peak_ram_bytes=peak_ram,
                  peak_vram_reserved_bytes=peak_vram, trainable_parameters=model['trainable_parameters'],
                  wall_seconds=time.perf_counter()-started, complete=True)
    if not np.isfinite(result['calibration']).all() or not np.isfinite(result['predictions']).all():
        raise FloatingPointError('Invalid OOF calibration or heldout predictions')
    atomic_torch(completed,result)
    return result
