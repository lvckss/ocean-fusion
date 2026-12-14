"""Original 5x3 protocol adapter with shared fixed-model ROME caches."""
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split

from bigfive.mil import atomic_torch
from bigfive.models import rmse_by_trait
from experiments.semantic_mil.engine import configure
from experiments.research.protocol import ProtocolViolation, digest, array_hash, file_hash
from experiments.research.rome.training import RomeTrainer, DEFAULTS, learning_sources


class RomeProcedure:
    def __init__(self, data, questions, inventory, auxiliary, choices, directory,
                 device='cuda', budget=None, settings=None):
        self.data, self.questions, self.inventory, self.auxiliary = data, questions, inventory, auxiliary
        self.choices, self.directory, self.device, self.budget = tuple(choices), Path(directory), device, budget
        self.settings = {**DEFAULTS, **(settings or {})}
        if not self.choices or len({c.index for c in self.choices}) != len(self.choices):
            raise ProtocolViolation('Unique fixed ROME candidates required')
        self.identity = digest(dict(kind='nested-rome-v6', source=data.source,
            choices=[c.as_dict() for c in self.choices], inventory=inventory.identity,
            questions_sha256=array_hash(questions), settings=self.settings, device=device, dtype='float32',
            code={**learning_sources(), __file__: file_hash(__file__)}))

    def trainer(self, targets):
        # Q0/noaux never even narrow or read the auxiliary reader.
        aux = (self.auxiliary.subset(targets.ids) if any(c.uses_teacher for c in self.choices) else None)
        return RomeTrainer(self.data, self.questions, self.inventory, targets, aux,
                           self.directory, self.device, self.budget, self.settings)

    def _prediction(self, trainer, record, valid):
        signature = dict(model_sha256=file_hash(record['path']), ids=list(map(int, valid)),
            means=array_hash(self.data.means[valid]), counts=array_hash(self.data.counts[valid]),
            device=self.device, dtype='float32', learning_sources=trainer.code)
        key = digest(signature)
        path = self.directory / 'predictions' / (key + '.pt')
        if path.exists():
            saved = torch.load(path, weights_only=False)
            if saved['signature'] != signature or saved['sha256'] != array_hash(saved['predictions']):
                raise ProtocolViolation('ROME point predictions corrupted')
            return saved['predictions']
        from contextlib import nullcontext
        with trainer.budget.measured(self.device) if trainer.budget else nullcontext():
            prediction = trainer.predict(record, valid)
        atomic_torch(path, dict(signature=signature, predictions=prediction, sha256=array_hash(prediction)))
        return prediction

    def _signature(self, trainer, targets, valid, seed):
        result = dict(procedure=self.identity, **targets.audit(), valid=list(map(int, valid)), seed=int(seed),
            fit_means=array_hash(self.data.means[targets.ids]), fit_seconds=array_hash(self.data.seconds[targets.ids]),
            fit_counts=array_hash(self.data.counts[targets.ids]), predict_means=array_hash(self.data.means[valid]),
            predict_counts=array_hash(self.data.counts[valid]))
        if any(c.uses_teacher for c in self.choices):
            # Only authorized training answers, never heldout answers or masks.
            values = trainer.auxiliary.values
            result.update(aux=array_hash(values), aux_mask=array_hash(np.isfinite(values)))
        return result

    def predict(self, targets, valid, seed):
        valid = np.asarray(valid, dtype=np.int64)
        targets.assert_predict(valid)
        configure(self.device, seed)
        trainer = self.trainer(targets)
        signature = self._signature(trainer, targets, valid, seed)
        path = self.directory / 'contexts' / digest(signature) / 'result.pt'
        if path.exists():
            result = torch.load(path, map_location='cpu', weights_only=False)
            if result['signature'] != signature or not result['complete']:
                raise ProtocolViolation('ROME selected context incompatible')
            return result
        n = len(self.choices)
        calibration = np.empty((len(targets.ids), n, 5), dtype=np.float64)
        epochs = np.zeros((n, 3, 2), dtype=np.int64)
        assignment = np.full(len(targets.ids), -1, dtype=np.int64)
        provenance = []
        for meta, (inside, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(targets.ids)):
            inner = targets.ids[inside]; rows = targets.ids[heldout]
            early_fit, early_stop = train_test_split(inner, test_size=self.settings['early_stop_fraction'],
                                                      random_state=seed + 1000 + meta)
            assignment[heldout] = meta
            for local, config in enumerate(self.choices):
                model_seed = seed + 10000 + meta * 100 + config.index
                early = trainer.fit(config, early_fit, model_seed, stop=early_stop)
                epochs[local, meta] = early['selected_epochs']
                refit = trainer.fit(config, inner, model_seed, epochs=early['selected_epochs'])
                calibration[heldout, local] = self._prediction(trainer, refit, rows)
                provenance.append(dict(meta=meta, global_candidate=config.index,
                    early_path=early['path'], early_sha256=file_hash(early['path']),
                    refit_path=refit['path'], refit_sha256=file_hash(refit['path'])))
        scores = np.asarray([rmse_by_trait(targets.values, calibration[:, i]) for i in range(n)])
        chosen = int(scores.mean(1).argmin())
        config = self.choices[chosen]
        selected_epochs = [int(np.median(epochs[chosen, :, 0])), max(1, int(np.median(epochs[chosen, :, 1])))]
        model = trainer.fit(config, targets.ids, seed + 90000 + config.index, epochs=selected_epochs)
        alternate = trainer.fit(config, targets.ids, seed + 90000 + config.index + self.settings['replicate_seed_offset'],
                                epochs=selected_epochs)
        prediction = self._prediction(trainer, model, valid)
        replica = self._prediction(trainer, alternate, valid)
        result = dict(signature=signature, complete=True, predictions=prediction,
            selected=config.as_dict(), selected_index=chosen, selected_epochs=selected_epochs,
            inner_scores=scores.mean(1).tolist(), search_scores=scores, inner_epochs=epochs,
            fixed_candidate_calibration=calibration, meta_folds=assignment,
            calibration_provenance=provenance, fit_audit=targets.audit(), model_path=model['path'],
            model_sha256=file_hash(model['path']), replicate_model_path=alternate['path'],
            replicate_model_sha256=file_hash(alternate['path']), replica_predictions=replica)
        atomic_torch(path, result)
        return result

    def verify_context(self, targets, valid, seed):
        """Rebuild each calibration from exact fit signatures; NoNewFits enforced by caller."""
        result = self.predict(targets, valid, seed)
        trainer = self.trainer(targets)
        actual = np.empty_like(result['fixed_candidate_calibration'])
        epochs = np.zeros_like(result['inner_epochs'])
        provenance = []
        for meta, (inside, heldout) in enumerate(KFold(3, shuffle=True, random_state=seed).split(targets.ids)):
            fit = targets.ids[inside]; rows = targets.ids[heldout]
            ef, es = train_test_split(fit, test_size=self.settings['early_stop_fraction'], random_state=seed + 1000 + meta)
            np.testing.assert_array_equal(result['meta_folds'][heldout], meta)
            for local, config in enumerate(self.choices):
                model_seed = seed + 10000 + meta * 100 + config.index
                early = trainer.fit(config, ef, model_seed, stop=es)
                refit = trainer.fit(config, fit, model_seed, epochs=early['selected_epochs'])
                epochs[local, meta] = early['selected_epochs']
                actual[heldout, local] = self._prediction(trainer, refit, rows)
                provenance.append(dict(meta=meta, global_candidate=config.index,
                    early_path=early['path'], early_sha256=file_hash(early['path']),
                    refit_path=refit['path'], refit_sha256=file_hash(refit['path'])))
        np.testing.assert_array_equal(actual, result['fixed_candidate_calibration'])
        np.testing.assert_array_equal(epochs, result['inner_epochs'])
        if provenance != result['calibration_provenance']:
            raise ProtocolViolation('ROME calibration checkpoint hashes changed')
        scores = np.asarray([rmse_by_trait(targets.values, actual[:, i]) for i in range(len(self.choices))])
        np.testing.assert_array_equal(scores, result['search_scores'])
        chosen = int(scores.mean(1).argmin()); config = self.choices[chosen]
        selected_epochs = [int(np.median(epochs[chosen, :, 0])), max(1, int(np.median(epochs[chosen, :, 1])))]
        if (result['selected_index'] != chosen or result['selected'] != config.as_dict()
                or result['selected_epochs'] != selected_epochs):
            raise ProtocolViolation('ROME selection or epochs differ from inner calibration')
        for offset, prefix, key in ((0, 'model', 'predictions'),
                (self.settings['replicate_seed_offset'], 'replicate_model', 'replica_predictions')):
            record = trainer.fit(config, targets.ids, seed + 90000 + config.index + offset, epochs=selected_epochs)
            if record['path'] != result[prefix + '_path'] or file_hash(record['path']) != result[prefix + '_sha256']:
                raise ProtocolViolation('ROME selected/refit checkpoint changed')
            np.testing.assert_array_equal(self._prediction(trainer, record, np.asarray(valid)), result[key])
        return dict(actual_context_verified=True, global_candidates=[c.index for c in self.choices],
                    actual_checkpoint_checks=6 * len(self.choices) + 2, inner_folds=3,
                    actual_internal_early_stop_and_refit_signatures_checked=True,
                    selection_epochs_and_replica_reconstructed=True,
                    calibration_sha256=array_hash(actual))
