"""Original semantic trainer with fit-cache reuse and explicit device contexts.

No architecture, optimizer, normalization or selection rule is changed. Native
fit signatures remain native: guards do not invalidate identical old models.
Selected contexts additionally bind this adapter and its execution device.
"""
from contextlib import nullcontext
import gc
from pathlib import Path

import numpy as np
import torch

from bigfive.mil import digest as native_digest, fit_normalizer
from experiments.semantic_mil.engine import Trainer, semantic_fold, configure, load_protocol
from experiments.research.jobs.mean_mlp_cpu import native_fit_signature
from experiments.research.native import source_identity, link_completed_fits
from experiments.research.protocol import ROOT, ProtocolViolation, digest, file_hash, array_hash


def validate_native_record(trainer, record, signature):
    fit = np.asarray(signature['fit'], dtype=np.int64)
    if record['signature'] != signature or not record['complete'] or record['kind'] != signature['kind']:
        raise ProtocolViolation('Original native checkpoint signature/kind changed')
    np.testing.assert_array_equal(record['fit_indices'], fit)
    np.testing.assert_array_equal(record['training_label_mask'], np.isfinite(trainer.y[fit]))
    np.testing.assert_array_equal(record['prior'], np.nanmean(trainer.y[fit], axis=0))
    expected = fit_normalizer(trainer.data, fit)
    for key in ('center','scale','fit_indices'):
        np.testing.assert_array_equal(record['normalizer'][key], expected[key])
    for key in ('center','scale','prior'):
        target = record['prior'] if key == 'prior' else expected[key]
        np.testing.assert_array_equal(record['state'][key].numpy(), np.asarray(target, dtype=np.float32))


class NativeSemantic:
    """Use unchanged SemanticMIL/semantic_fold, charge only actual new fits."""
    def __init__(self, data, encoder, architecture, directory, budget=None,
                 device='cuda', protocol=None, fit_sources=()):
        if architecture not in ('mean_mlp','shared','htsa') or device not in ('cpu','cuda'):
            raise ProtocolViolation('Expected an original nonlinear semantic architecture and explicit device')
        self.data, self.encoder, self.architecture = data, encoder, architecture
        self.directory, self.budget, self.device = Path(directory), budget, device
        self.protocol = load_protocol() if protocol is None else protocol
        self.identity = digest(dict(data=data.source, encoder=encoder, architecture=architecture,
            protocol=self.protocol, adapter_source=source_identity(), adapter_sha256=file_hash(__file__),
            means=array_hash(data.means), seconds=array_hash(data.seconds), counts=array_hash(data.counts),
            device=device, dtype='bfloat16_autocast_float32_attention' if device == 'cuda' else 'float32',
            anchors=[]))
        if device == 'cuda' and encoder in self.protocol['encoders']:
            link_completed_fits(ROOT / f'experiments/results/semantic_mil_v1/{encoder}__{architecture}', self.directory)
        for source in fit_sources:
            link_completed_fits(Path(source), self.directory)

    def trainer(self, targets, fit_budget=None):
        # The unchanged native engine sees no label outside this allowed scope.
        y = np.full((1288, 5), np.nan); y[targets.ids] = targets.values
        budget = self.budget if fit_budget is None else fit_budget
        kind = self.architecture
        allowed = set(map(int, targets.ids))

        class ScopedNativeTrainer(Trainer):
            def fit(self, requested_kind, candidate, fit, seed, *, stop=None, epochs=None):
                fit = np.asarray(fit, dtype=np.int64)
                stop = None if stop is None else np.asarray(stop, dtype=np.int64)
                if requested_kind != kind or not set(map(int, fit)) <= allowed:
                    raise ProtocolViolation('Native semantic fit requested excluded architecture/authors')
                if stop is not None and (not set(map(int, stop)) <= allowed or np.intersect1d(fit, stop).size):
                    raise ProtocolViolation('Native stopping split escapes its training scope')
                signature = native_fit_signature(self, requested_kind, candidate, fit, seed, stop, epochs)
                path = self.output / 'fits' / native_digest(signature) / 'complete.pt'
                if budget is not None and not path.exists():
                    budget.charge(fits=1)
                record = super().fit(requested_kind, candidate, fit, seed, stop=stop, epochs=epochs)
                if Path(record['path']).resolve() != path.resolve():
                    raise ProtocolViolation('Native checkpoint path is not the exact requested fit artifact')
                validate_native_record(self, record, signature)
                if self.device == 'cuda':
                    cap = min(10 * 1024**3, int(.85 * torch.cuda.get_device_properties(0).total_memory))
                    if record['memory']['peak_vram_reserved_bytes'] > cap:
                        raise ProtocolViolation('Original semantic fit exceeds the original GPU allowance')
                return record

        return ScopedNativeTrainer(self.data, y, self.directory, self.protocol, self.device)

    def context(self, targets, valid, seed):
        return self.directory / 'contexts' / digest(dict(**targets.audit(),
            valid=list(map(int, valid)), seed=int(seed), procedure=self.identity))

    def predict(self, targets, valid, seed):
        valid = np.asarray(valid, dtype=np.int64); targets.assert_predict(valid)
        configure(self.device, seed)
        trainer = self.trainer(targets)
        try:
            with self.budget.measured(self.device) if self.budget else nullcontext():
                record = semantic_fold(trainer, self.architecture, targets.ids, valid, seed,
                                       self.context(targets, valid, seed), anchors=())
            return dict(predictions=record['predictions'], selected=record['selected_candidate'],
                inner_scores=record['search_scores'].tolist(), fit_audit=targets.audit(),
                fixed_candidate_calibration=record['fixed_candidate_calibration'], meta_folds=record['meta_folds'],
                model_path=record['model_path'], selected_epochs=record['selected_epochs'],
                replica_predictions=record['replica_predictions'], replicate_model_path=record['replicate_model_path'])
        finally:
            if hasattr(self.data, 'X') and hasattr(self.data.X, '_mmap'):
                import mmap
                self.data.X._mmap.madvise(mmap.MADV_DONTNEED)
            gc.collect()
