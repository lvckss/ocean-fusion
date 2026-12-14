"""Dense question-conditioned experts and continuous, masked Big Five detection.

Adaptation of ROME 0827cf13c722a940a58b44fd0054b32bb5ced979. No teacher
answers or per-author teacher masks enter forward(). Priors are fit-only.
"""
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.research.protocol import ProtocolViolation


@dataclass(frozen=True)
class Config:
    index: int
    family: str
    experts: int
    auxiliary_weight: float
    learning_rate: float
    weight_decay: float
    correlation_prior: bool = False

    @property
    def uses_teacher(self):
        return self.auxiliary_weight > 0

    def as_dict(self):
        return asdict(self)


def configurations():
    """Original fixed 26-config grid; global indices survive family subsetting."""
    optimizers = ((.001, .01), (.003, .001))
    result = []
    for family, experts, weights, correlated in (
            ('Q0', (0,), (0.,), False), ('Q2', (1,), (.1, 1.), False),
            ('Q3', (2, 4), (.1, 1.), False), ('Q3-P', (2, 4), (.1, 1.), True),
            ('Q3-noaux', (2, 4), (0.,), False)):
        for count in experts:
            for weight in weights:
                for lr, wd in optimizers:
                    result.append(Config(len(result), family, count, weight, lr, wd, correlated))
    assert len(result) == 26
    return tuple(result)


def item_priors(answers, targets, domains, correlated=False):
    """Only arrays from the current fit are accepted, never heldout targets."""
    domains = np.asarray(domains, dtype=int)
    weights = np.ones(len(domains), dtype=np.float64)
    if correlated:
        if answers is None or targets is None or len(answers) != len(targets):
            raise ProtocolViolation('Correlation priors need matching fit-only arrays')
        weights[:] = 0
        for i, d in enumerate(domains):
            mask = np.isfinite(answers[:, i]) & np.isfinite(targets[:, d])
            a, b = answers[mask, i], targets[mask, d]
            if mask.sum() >= 20 and np.std(a) > 0 and np.std(b) > 0:
                weights[i] = abs(np.corrcoef(a, b)[0, 1])
    for d in range(5):
        mask = domains == d
        if mask.sum() != 12:
            raise ProtocolViolation('BFI2 needs exactly twelve items per domain')
        if weights[mask].sum() <= 0:
            weights[mask] = 1.
        weights[mask] *= 12 / weights[mask].sum()
    return weights.astype(np.float32)


def masked_author_loss(prediction, target, *, smooth=False, scale=1.):
    """Missing values contribute no loss/gradient; observed zero stays observed."""
    observed = torch.isfinite(target)
    safe_target = torch.where(observed, target, torch.zeros_like(target))
    losses = (F.smooth_l1_loss(prediction, safe_target, reduction='none') if smooth
              else (prediction - safe_target).square() / scale**2)
    per_author = torch.where(observed, losses, torch.zeros_like(losses)).sum(1)
    per_author = per_author / observed.sum(1).clamp(min=1)
    present = observed.any(1)
    return per_author[present].mean() if present.any() else prediction.sum() * 0


class DenseAnswer(nn.Module):
    def __init__(self, author_dimension, questions, domains, experts, hidden=16, dropout=.2):
        super().__init__()
        self.register_buffer('questions', torch.as_tensor(np.asarray(questions).copy(), dtype=torch.float32))
        self.register_buffer('domain_onehot', F.one_hot(torch.as_tensor(domains, dtype=torch.long), 5).float())
        width = author_dimension + self.questions.shape[1] + 5
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(width, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1)) for _ in range(experts))
        self.router = (nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, experts))
                       if experts > 1 else None)

    def forward(self, authors):
        n, q = len(authors), len(self.questions)
        x = torch.cat((authors[:, None, :].expand(-1, q, -1),
                       self.questions[None].expand(n, -1, -1),
                       self.domain_onehot[None].expand(n, -1, -1)), dim=-1)
        values = torch.cat([expert(x) for expert in self.experts], dim=-1)
        weights = (self.router(x).softmax(-1) if self.router is not None else torch.ones_like(values))
        return (values * weights).sum(-1).tanh()


class RomeRegressor(nn.Module):
    def __init__(self, dimension, questions, domains, reverse, config, prior,
                 availability, item_weights, hidden=16, dropout=.2):
        super().__init__()
        self.config = config
        self.register_buffer('prior', torch.as_tensor(np.asarray(prior).copy(), dtype=torch.float32))
        self.register_buffer('availability', torch.as_tensor(np.asarray(availability).copy(), dtype=torch.float32))
        self.register_buffer('item_weights', torch.as_tensor(np.asarray(item_weights).copy(), dtype=torch.float32))
        self.register_buffer('orientation', torch.where(torch.as_tensor(reverse, dtype=torch.bool), -1., 1.))
        self.register_buffer('domain_items', torch.stack([torch.as_tensor(np.flatnonzero(np.asarray(domains) == d)) for d in range(5)]))
        self.trunk = nn.Sequential(nn.Linear(dimension, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.answer = (DenseAnswer(dimension, questions, domains, config.experts, hidden, dropout)
                       if config.experts else None)
        self.answer_projections = nn.ModuleList(nn.Linear(24, hidden) for _ in range(5)) if self.answer else None
        self.gates = nn.ModuleList(nn.Linear(hidden * 2, hidden) for _ in range(5)) if self.answer else None
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1)) for _ in range(5))

    def forward(self, authors, nonempty, *, empty_prior=True):
        """Public inference API deliberately has no teacher values/masks."""
        trunk = self.trunk(authors)
        answers = self.answer(authors) if self.answer else None
        outputs = []
        for d in range(5):
            fused = trunk
            if answers is not None:
                ids = self.domain_items[d]
                available = self.availability[ids][None] * nonempty[:, None]
                oriented = answers[:, ids] * self.orientation[ids] * self.item_weights[ids] * available
                q = torch.tanh(self.answer_projections[d](torch.cat((oriented, available.expand_as(oriented)), 1)))
                gate = torch.sigmoid(self.gates[d](torch.cat((trunk, q), 1)))
                fused = gate * trunk + (1 - gate) * q
            outputs.append(self.heads[d](fused).sigmoid() * 100)
        prediction = torch.cat(outputs, 1)
        if empty_prior:
            prediction = torch.where(nonempty[:, None], prediction, self.prior[None])
        return prediction, answers
