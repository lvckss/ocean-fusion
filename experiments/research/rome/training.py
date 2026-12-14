"""Fit-scoped, resumable two-stage ROME training; no scheduling or test targets."""
from contextlib import nullcontext
import json
from pathlib import Path
import time

import numpy as np
import torch

from bigfive.mil import atomic_torch, fit_normalizer, mean_features, memory_meter
from bigfive.models import rmse_by_trait
from experiments.semantic_mil.engine import configure, _cpu_state, _rng, _restore_rng
from experiments.research.protocol import Targets, ProtocolViolation, array_hash, digest, file_hash
from experiments.research.rome.model import RomeRegressor, item_priors, masked_author_loss


DEFAULTS = dict(hidden=16, dropout=.2, max_epochs=25, patience=5, batch_authors=64,
                early_stop_fraction=.2, min_delta_rmse=.01, min_delta_aux_rmse=.01,
                replicate_seed_offset=100000, gradient_clip_norm=5., inner_folds=3)


def learning_sources():
    from experiments.research.rome import model
    from experiments.semantic_mil import engine
    from bigfive import mil
    return {str(Path(p).resolve()): file_hash(p) for p in
            (__file__, model.__file__, engine.__file__, mil.__file__)}


class AuxiliaryTargets:
    """Immutable synthetic answers in original [1,5], with a narrowing reader."""
    def __init__(self, ids, values):
        self.ids = np.asarray(ids, dtype=np.int64).copy()
        self.values = np.asarray(values, dtype=np.float64).copy()
        if (self.values.shape != (len(self.ids), 60) or len(set(self.ids)) != len(self.ids)
                or np.isinf(self.values).any()):
            raise ProtocolViolation('Invalid synthetic author/item array')
        finite = self.values[np.isfinite(self.values)]
        if ((finite < 1) | (finite > 5)).any():
            raise ProtocolViolation('BFI2 answers outside original scale')
        self.ids.setflags(write=False); self.values.setflags(write=False)
        self.positions = {int(a): j for j, a in enumerate(self.ids)}

    def subset(self, ids):
        try:
            return AuxiliaryTargets(ids, self.values[[self.positions[int(a)] for a in ids]])
        except KeyError as error:
            raise ProtocolViolation('Requested excluded auxiliary targets') from error

    def normalized(self, ids):
        return (self.subset(ids).values - 1) / 2 - 1


class RomeTrainer:
    def __init__(self, data, questions, inventory, targets, auxiliary, directory,
                 device='cuda', budget=None, settings=None):
        if device not in ('cpu', 'cuda'):
            raise ProtocolViolation('Explicit CPU/CUDA device required')
        self.data, self.questions, self.inventory = data, np.asarray(questions, dtype=np.float32), inventory
        self.targets, self.auxiliary = targets, auxiliary
        self.directory, self.device, self.budget = Path(directory), device, budget
        self.settings = {**DEFAULTS, **(settings or {})}
        if self.questions.shape != (60, 768) or not np.isfinite(self.questions).all():
            raise ProtocolViolation('Expected the sixty frozen MPNet question vectors')
        self.code = learning_sources()

    def _values(self, ids):
        return self.targets.subset(ids).values

    def _aux(self, config, ids):
        if not config.uses_teacher:
            return None
        if self.auxiliary is None:
            raise ProtocolViolation('Auxiliary procedure requires synthetic training targets')
        return self.auxiliary.normalized(ids)

    def signature(self, config, fit, seed, stop=None, epochs=None):
        fit = np.asarray(fit, dtype=np.int64)
        stop = None if stop is None else np.asarray(stop, dtype=np.int64)
        y = self._values(fit)
        if len(set(fit)) != len(fit) or not len(fit) or not np.isfinite(y).any(0).all():
            raise ProtocolViolation('Every trait needs observed, unique training authors')
        if stop is not None and (not len(stop) or np.intersect1d(fit, stop).size):
            raise ProtocolViolation('Early-stop authors must be nonempty and disjoint from fit')
        if (stop is None) == (epochs is None):
            raise ProtocolViolation('Choose separate early-stop authors OR fixed internal epoch counts')
        if epochs is not None and (len(epochs) != 2 or not 0 <= int(epochs[0]) <= self.settings['max_epochs']
                or not 1 <= int(epochs[1]) <= self.settings['max_epochs']
                or (not config.uses_teacher and int(epochs[0]) != 0)):
            raise ProtocolViolation('Invalid selected Answer/Detect epochs')
        result = dict(kind='rome-continuous-v6', config=config.as_dict(), settings=self.settings,
            code=self.code, source=self.data.source, device=self.device, dtype='float32',
            questions_sha256=array_hash(self.questions), inventory=self.inventory.identity,
            fit=fit.tolist(), stop=None if stop is None else stop.tolist(),
            seed=int(seed), epochs=None if epochs is None else list(map(int, epochs)),
            fit_targets=array_hash(y), fit_mask=array_hash(np.isfinite(y)),
            fit_means=array_hash(self.data.means[fit]), fit_seconds=array_hash(self.data.seconds[fit]),
            fit_counts=array_hash(self.data.counts[fit]))
        if stop is not None:
            sy = self._values(stop)
            result.update(stop_targets=array_hash(sy), stop_mask=array_hash(np.isfinite(sy)),
                stop_means=array_hash(self.data.means[stop]), stop_counts=array_hash(self.data.counts[stop]))
        if config.uses_teacher:
            a = self._aux(config, fit)
            result.update(fit_aux=array_hash(a), fit_aux_mask=array_hash(np.isfinite(a)))
            if stop is not None:
                a = self._aux(config, stop)
                result.update(stop_aux=array_hash(a), stop_aux_mask=array_hash(np.isfinite(a)))
        return result

    def build(self, record):
        from experiments.research.rome.model import Config
        model = RomeRegressor(self.data.dimension, self.questions, self.inventory.domains,
            self.inventory.reverse, Config(**record['config']), record['prior'],
            record['availability'], record['item_weights'], self.settings['hidden'], self.settings['dropout'])
        model.load_state_dict(record['state'])
        return model.to(self.device)

    def predict(self, record, authors, model=None):
        """Only author features and train-learned buffers; no auxiliary reader."""
        authors = np.asarray(authors, dtype=np.int64)
        if np.intersect1d(authors, record['fit_indices']).size:
            raise ProtocolViolation('Model asked to predict its training authors')
        model = self.build(record) if model is None else model
        model.eval()
        output = []
        X = mean_features(self.data, record['normalizer'], authors)
        with torch.inference_mode():
            for i in range(0, len(authors), self.settings['batch_authors']):
                rows = authors[i:i + self.settings['batch_authors']]
                prediction, _ = model(torch.as_tensor(X[i:i+len(rows)], device=self.device),
                    torch.as_tensor(self.data.counts[rows] > 0, device=self.device))
                output.append(prediction.float().cpu().numpy().astype(np.float64))
        if self.device == 'cuda':
            torch.cuda.synchronize()
        result = np.concatenate(output) if output else np.empty((0, 5))
        # Match the native empty-author prior in full float64 precision.
        result[self.data.counts[authors] == 0] = record['prior']
        if not np.isfinite(result).all() or ((result < 0) | (result > 100)).any():
            raise ProtocolViolation('Invalid ROME prediction')
        return result

    def _validate_record(self, record, signature):
        if (record['signature'] != signature or record.get('complete') is not True
                or record['config'] != signature['config']):
            raise ProtocolViolation('ROME checkpoint signature mismatch')
        fit = np.asarray(signature['fit'], dtype=np.int64)
        np.testing.assert_array_equal(record['fit_indices'], fit)
        np.testing.assert_array_equal(record['training_label_mask'], np.isfinite(self._values(fit)))
        normalizer = fit_normalizer(self.data, fit)
        for key in ('center', 'scale', 'fit_indices'):
            np.testing.assert_array_equal(record['normalizer'][key], normalizer[key])
        np.testing.assert_array_equal(record['prior'], np.nanmean(self._values(fit), 0))
        from experiments.research.rome.model import Config
        config = Config(**record['config'])
        aux = self._aux(config, fit)
        if config.uses_teacher:
            np.testing.assert_array_equal(record['auxiliary_mask'], np.isfinite(aux))
        elif record['auxiliary_mask'] is not None:
            raise ProtocolViolation('No-aux checkpoint contains auxiliary masks')
        available = np.isfinite(aux).any(0) if config.uses_teacher else np.ones(60, dtype=bool)
        np.testing.assert_array_equal(record['availability'], available)
        np.testing.assert_array_equal(record['item_weights'], item_priors(aux, self._values(fit),
            self.inventory.domains, config.correlation_prior))
        for key in ('prior', 'availability', 'item_weights'):
            np.testing.assert_array_equal(record['state'][key].numpy(), np.asarray(record[key], dtype=np.float32))
        if config.experts:
            np.testing.assert_array_equal(record['state']['answer.questions'].numpy(), self.questions)
        if record['selected_epochs'][0] and not config.uses_teacher:
            raise ProtocolViolation('No-aux control unexpectedly pretrained')
        if signature['epochs'] is not None and record['selected_epochs'] != signature['epochs']:
            # A fixed zero-Answer refit is valid even when some answers are present.
            raise ProtocolViolation('Refit did not preserve selected Answer/Detect epochs')
        for stage, history in enumerate(record['histories']):
            if not history:
                if stage != 0 or record['selected_epochs'][stage] != 0:
                    raise ProtocolViolation('Missing training-stage history')
                continue
            if len(history) > self.settings['max_epochs']:
                raise ProtocolViolation('ROME epoch budget exceeded')
            expected_epoch = len(history)
            if signature['stop'] is not None:
                best = float('inf'); expected_epoch = 0
                delta = self.settings['min_delta_aux_rmse' if stage == 0 else 'min_delta_rmse']
                for epoch, step in enumerate(history, 1):
                    if step['epoch'] != epoch or not np.isfinite(step['stopping_score']):
                        raise ProtocolViolation('Invalid train-only stopping history')
                    if step['stopping_score'] < best - delta:
                        best, expected_epoch = step['stopping_score'], epoch
            if record['selected_epochs'][stage] != expected_epoch:
                raise ProtocolViolation('Stage epoch differs from its internal stopping history')

    def fit(self, config, fit, seed, *, stop=None, epochs=None):
        fit = np.asarray(fit, dtype=np.int64); stop = None if stop is None else np.asarray(stop, dtype=np.int64)
        signature = self.signature(config, fit, seed, stop, epochs)
        directory = self.directory / 'fits' / digest(signature)
        completed = directory / 'complete.pt'
        if completed.exists():
            record = torch.load(completed, map_location='cpu', weights_only=False)
            self._validate_record(record, signature)
            return record
        if self.budget is not None:
            self.budget.charge(fits=1)
        configure(self.device, seed)
        directory.mkdir(parents=True, exist_ok=True)
        aux = self._aux(config, fit)
        record = dict(signature=signature, config=config.as_dict(), normalizer=fit_normalizer(self.data, fit),
            prior=np.nanmean(self._values(fit), 0), fit_indices=fit,
            training_label_mask=np.isfinite(self._values(fit)),
            auxiliary_mask=None if aux is None else np.isfinite(aux),
            availability=np.isfinite(aux).any(0) if aux is not None else np.ones(60, dtype=bool),
            item_weights=item_priors(aux, self._values(fit), self.inventory.domains, config.correlation_prior),
            path=str(completed), complete=False)
        model = RomeRegressor(self.data.dimension, self.questions, self.inventory.domains,
            self.inventory.reverse, config, record['prior'], record['availability'], record['item_weights'],
            self.settings['hidden'], self.settings['dropout']).to(self.device)
        record['trainable_parameters'] = sum(p.numel() for p in model.parameters())
        X = torch.as_tensor(mean_features(self.data, record['normalizer'], fit), device=self.device)
        Y = torch.tensor(self._values(fit), dtype=torch.float32, device=self.device)
        Q = None if aux is None else torch.as_tensor(aux, dtype=torch.float32, device=self.device)
        nonempty = torch.as_tensor(self.data.counts[fit] > 0, device=self.device)
        started = time.monotonic()
        selected, histories = [], []
        with self.budget.measured(self.device) if self.budget else nullcontext(), memory_meter(self.device) as memory:
            for stage in range(2):
                maximum = self.settings['max_epochs'] if stop is not None else int(epochs[stage])
                if stage == 0 and (maximum == 0 or not config.uses_teacher or not np.isfinite(aux).any()):
                    selected.append(0); histories.append([]); continue
                parameters = model.answer.parameters() if stage == 0 else model.parameters()
                optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
                checkpoint = directory / ('answer_checkpoint.pt' if stage == 0 else 'detect_checkpoint.pt')
                epoch, best_epoch, wait = 0, 0, 0
                best_score, best_state, history = float('inf'), None, []
                if checkpoint.exists():
                    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                    if saved['signature'] != signature or saved['stage'] != stage:
                        raise ProtocolViolation('ROME stage checkpoint belongs to a different fit')
                    model.load_state_dict(saved['state']); optimizer.load_state_dict(saved['optimizer'])
                    _restore_rng(saved['rng'])
                    epoch, best_epoch, wait = saved['epoch'], saved['best_epoch'], saved['wait']
                    best_score, best_state, history = saved['best_score'], saved['best_state'], saved['history']
                while epoch < maximum and not (stop is not None and wait >= self.settings['patience']):
                    model.train()
                    order = np.random.default_rng(seed + stage * 1000000 + epoch).permutation(len(fit))
                    for first in range(0, len(order), self.settings['batch_authors']):
                        rows = order[first:first+self.settings['batch_authors']]
                        optimizer.zero_grad(set_to_none=True)
                        if stage == 0:
                            answer = model.answer(X[rows])
                            loss = masked_author_loss(answer, Q[rows], smooth=True)
                        else:
                            prediction, answer = model(X[rows], nonempty[rows], empty_prior=False)
                            loss = masked_author_loss(prediction, Y[rows], scale=100.)
                            if config.uses_teacher:
                                loss = loss + config.auxiliary_weight * masked_author_loss(answer, Q[rows], smooth=True)
                        if not torch.isfinite(loss):
                            raise ProtocolViolation('Nonfinite ROME training loss')
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), self.settings['gradient_clip_norm'], error_if_nonfinite=True)
                        optimizer.step()
                    epoch += 1
                    score = None
                    if stop is not None:
                        if stage == 0:
                            sx = torch.as_tensor(mean_features(self.data, record['normalizer'], stop), device=self.device)
                            sq = torch.as_tensor(self._aux(config, stop), dtype=torch.float32, device=self.device)
                            model.eval()
                            with torch.inference_mode():
                                score = float(torch.sqrt(masked_author_loss(model.answer(sx), sq)).cpu())
                            # No observed stop items: fixed first epoch, not a heldout-label fallback.
                        else:
                            score = float(rmse_by_trait(self._values(stop), self.predict(record, stop, model)).mean())
                        if not np.isfinite(score):
                            raise ProtocolViolation('Nonfinite train-only stopping criterion')
                        delta = self.settings['min_delta_aux_rmse' if stage == 0 else 'min_delta_rmse']
                        if score < best_score - delta:
                            best_score, best_epoch, best_state, wait = score, epoch, _cpu_state(model), 0
                        else:
                            wait += 1
                    else:
                        best_epoch, best_state = epoch, _cpu_state(model)
                    history.append(dict(epoch=epoch, stopping_score=score))
                    atomic_torch(checkpoint, dict(signature=signature, stage=stage, state=_cpu_state(model),
                        optimizer=optimizer.state_dict(), rng=_rng(), epoch=epoch, best_epoch=best_epoch,
                        best_score=best_score, best_state=best_state, wait=wait, history=history))
                if best_state is None:
                    raise ProtocolViolation('No selected ROME stage state')
                model.load_state_dict(best_state)
                selected.append(best_epoch); histories.append(history)
                del optimizer
            if self.device == 'cuda':
                torch.cuda.synchronize()
        record.update(state=_cpu_state(model), selected_epochs=selected, histories=histories,
            training_seconds=time.monotonic()-started, memory=memory, complete=True)
        if self.device == 'cuda':
            capacity = min(10 * 1024**3, int(.85 * torch.cuda.get_device_properties(0).total_memory))
            if memory['peak_vram_reserved_bytes'] > capacity:
                raise ProtocolViolation('ROME exceeded original GPU memory allocation')
        atomic_torch(completed, record)
        self._validate_record(record, signature)
        print(json.dumps(dict(rome_fit=directory.name[:12], candidate=config.index,
            fit_authors=len(fit), stop_authors=0 if stop is None else len(stop), epochs=selected,
            seconds=record['training_seconds'])), flush=True)
        return record
