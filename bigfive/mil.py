"""Frozen-post MIL components. No encoder inference and no publication sampling."""

from contextlib import contextmanager
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import tempfile
import threading
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bigfive.post_embeddings import atomic_json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_torch(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        torch.save(value, stream); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_numpy(path, array):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        np.save(stream, array); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


class BagStore:
    """One read-only encoder memmap; stable ragged bags, including empty authors."""
    def __init__(self, embeddings_root, encoder, cache):
        root, cache = Path(embeddings_root), Path(cache)
        self.encoder = encoder
        self.manifest = json.loads((root / encoder / 'manifest.json').read_text())
        if not self.manifest['complete']:
            raise ValueError(f'Incomplete encoder: {encoder}')
        self.X = np.load(root / encoder / 'embeddings.npy', mmap_mode='r')
        self.index = np.load(root / 'inputs/post_index.npy', mmap_mode='r')
        with (root / 'inputs/authors.csv').open() as stream:
            self.authors = list(csv.DictReader(stream))
        self.counts = np.asarray([int(a['clean_posts']) for a in self.authors], dtype=np.int64)
        self.pointers = np.r_[0, self.counts.cumsum()]
        self.order = np.argsort(self.index['author_index'], kind='stable')
        if len(self.X) != self.pointers[-1]:
            raise ValueError('Post coverage mismatch')
        self.dimension = self.X.shape[1]
        self.source = digest({'signature': self.manifest['signature'], 'shape': self.manifest['shape']})
        cache.mkdir(parents=True, exist_ok=True)
        info = cache / 'manifest.json'
        if info.exists():
            if json.loads(info.read_text())['source'] != self.source:
                raise ValueError('Author-moment cache belongs to another encoder snapshot')
            self.means = np.load(cache / 'means.npy')
            self.seconds = np.load(cache / 'seconds.npy')
        else:
            self.means = np.zeros((len(self.counts), self.dimension), dtype=np.float64)
            self.seconds = np.zeros_like(self.means)
            for author, count in enumerate(self.counts):
                rows = self.rows(author)
                for start in range(0, len(rows), 8192):
                    block = self.X[rows[start:start+8192]].astype(np.float64)
                    self.means[author] += block.sum(0)
                    self.seconds[author] += np.einsum('ij,ij->j', block, block)
                if count:
                    self.means[author] /= count; self.seconds[author] /= count
            atomic_numpy(cache / 'means.npy', self.means)
            atomic_numpy(cache / 'seconds.npy', self.seconds)
            atomic_json(info, {'source': self.source, 'authors': len(self.counts),
                               'all_posts_used': True, 'normalization_fitted': False})

    def rows(self, author):
        return self.order[self.pointers[author]:self.pointers[author+1]]

    def padded(self, authors, device):
        width = max(1, int(self.counts[authors].max(initial=0)))
        values = np.zeros((len(authors), width, self.dimension), dtype=np.float32)
        mask = np.zeros((len(authors), width), dtype=bool)
        for i, author in enumerate(authors):
            rows = self.rows(author)
            values[i, :len(rows)] = self.X[rows]
            mask[i, :len(rows)] = True
        values, mask = torch.from_numpy(values), torch.from_numpy(mask)
        if str(device).startswith('cuda'):
            values, mask = values.pin_memory(), mask.pin_memory()
        return values.to(device, non_blocking=True), mask.to(device, non_blocking=True)


def fit_normalizer(data, fit):
    """Author-balanced post moments; no validation/test or label-dependent weights."""
    nonempty = np.asarray(fit)[data.counts[fit] > 0]
    if not len(nonempty):
        raise ValueError('No training author has publications')
    center = data.means[nonempty].mean(0)
    variance = np.maximum(data.seconds[nonempty].mean(0)-center**2, 0)
    return {'center': center.astype(np.float32),
            'scale': np.maximum(np.sqrt(variance), 1e-4).astype(np.float32),
            'fit_indices': np.asarray(fit).tolist()}


def mean_features(data, normalizer, rows):
    values = (data.means[rows]-normalizer['center']) / normalizer['scale']
    values[data.counts[rows] == 0] = 0
    return values.astype(np.float32)


class SemanticMIL(nn.Module):
    """Identical five MLP heads; zero, one or five linear attention queries."""
    def __init__(self, dimension, kind, normalizer, prior, hidden=16, dropout=.2):
        super().__init__()
        if kind not in ('mean_mlp', 'shared', 'htsa'):
            raise ValueError(kind)
        self.kind, self.dimension = kind, dimension
        self.register_buffer('center', torch.as_tensor(normalizer['center']).float())
        self.register_buffer('scale', torch.as_tensor(normalizer['scale']).float())
        self.register_buffer('prior', torch.as_tensor(prior).float())
        # Initialize heads before queries: matched seeds give identical heads.
        self.w1 = nn.Parameter(torch.empty(5, dimension, hidden))
        self.b1 = nn.Parameter(torch.zeros(5, hidden))
        self.w2 = nn.Parameter(torch.empty(5, hidden))
        self.b2 = nn.Parameter(torch.zeros(5))
        nn.init.normal_(self.w1, std=1/math.sqrt(dimension))
        nn.init.normal_(self.w2, std=.1/math.sqrt(hidden))
        self.dropout = nn.Dropout(dropout)
        query_rng = torch.Generator().manual_seed(torch.initial_seed()+9349)
        self.queries = None if kind == 'mean_mlp' else nn.Parameter(
            torch.randn(1 if kind == 'shared' else 5, dimension,generator=query_rng)*(.02/math.sqrt(dimension)))

    def pool(self, values, mask):
        # Padding can contain arbitrary values; it never enters scores or sums.
        values = torch.where(mask[..., None], values.float(), 0)
        values = torch.where(mask[..., None], (values-self.center)/self.scale, 0)
        if self.queries is None:
            weights = mask.float()[:, None] / mask.sum(1).clamp_min(1)[:, None, None]
        else:
            scores = torch.einsum('bnd,qd->bqn', values, self.queries.float())
            scores = scores.masked_fill(~mask[:, None], -torch.finfo(scores.dtype).max)
            weights = torch.softmax(scores, -1) * mask[:, None]
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        pooled = torch.bmm(weights, values)
        if pooled.shape[1] == 1:
            pooled = pooled.expand(-1, 5, -1)
        return pooled, weights

    def heads(self, pooled):
        hidden = self.dropout(F.gelu(torch.einsum('brd,rdh->brh', pooled, self.w1)+self.b1))
        residual = (hidden*self.w2).sum(-1)+self.b2
        return self.prior+100*residual.float()

    def forward(self, values, mask, return_attention=False, empty_prior=True):
        # Float32 attention/softmax is deliberate even when the head uses AMP.
        with torch.autocast(device_type=values.device.type, enabled=False):
            pooled, weights = self.pool(values, mask)
        predictions = self.heads(pooled)
        if empty_prior:
            predictions = torch.where(mask.any(1)[:, None], predictions, self.prior)
        return (predictions, weights) if return_attention else predictions

    def forward_means(self, features, nonempty, empty_prior=True):
        predictions = self.heads(features[:, None].expand(-1, 5, -1))
        return torch.where(nonempty[:, None], predictions, self.prior) if empty_prior else predictions


def author_mse(predictions, targets):
    observed = torch.isfinite(targets)
    safe = torch.where(observed, targets, 0)
    losses = torch.where(observed, ((predictions-safe)/100)**2, 0).sum(1)
    counts = observed.sum(1)
    losses = losses / counts.clamp_min(1)
    return losses, counts > 0


def microbatches(authors, counts, post_budget=65536, max_authors=16):
    """Padding budget, never a post cap; oversized individual bags stay intact."""
    ordered = sorted(map(int, authors), key=lambda a: (counts[a], a))
    current = []; largest = 1
    for author in ordered:
        candidate = max(largest, int(counts[author]), 1)
        if current and (candidate*(len(current)+1) > post_budget or len(current) == max_authors):
            yield np.asarray(current); current = []; largest = 1
        current.append(author); largest = max(largest, int(counts[author]), 1)
    if current:
        yield np.asarray(current)


@contextmanager
def memory_meter(device):
    """Sample actual RSS (not lifetime high-water); report allocated/reserved VRAM."""
    stop = threading.Event(); peak = [0]
    try:
        peak[0]=next(int(line.split()[1])*1024 for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:'))
    except (OSError,StopIteration):
        pass
    def sample():
        while not stop.is_set():
            try:
                for line in Path('/proc/self/status').read_text().splitlines():
                    if line.startswith('VmRSS:'):
                        peak[0] = max(peak[0], int(line.split()[1])*1024)
            except OSError:
                peak[0] = max(peak[0], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
            stop.wait(.1)
    thread = threading.Thread(target=sample, daemon=True); thread.start()
    cuda = str(device).startswith('cuda')
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    result = {}
    try:
        yield result
    finally:
        stop.set(); thread.join()
        result.update(peak_ram_bytes=peak[0],
                      process_lifetime_rss_highwater_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                      peak_vram_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
                      peak_vram_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else 0)


def attention_statistics(weights):
    """One [posts, queries] array. Singleton entropy=1; exclude it from collapse rates."""
    weights = np.asarray(weights, dtype=np.float64)
    n, queries = weights.shape
    if not n:
        return [], []
    weights = weights / weights.sum(0, keepdims=True)
    summaries = []
    for q in range(queries):
        w = weights[:, q]
        entropy = float(-(w*np.log(np.maximum(w, 1e-300))).sum())
        effective = math.exp(entropy)
        summaries.append({'query': q, 'posts': n, 'entropy': entropy,
                          'normalized_entropy': entropy/math.log(n) if n > 1 else 1.,
                          'effective_posts': effective, 'effective_fraction': effective/n,
                          'inverse_simpson': float(1/(w@w)), 'max_weight': float(w.max()),
                          'top10_mass': float(np.sort(w)[-min(10,n):].sum()),
                          'top1pct_mass': float(np.sort(w)[-max(1,math.ceil(.01*n)):].sum()),
                          'near_uniform': bool(n > 1 and effective/n >= .95),
                          'over_concentrated': bool(n >= 10 and (effective <= 2 or w.max() >= .8))})
    pairs = []
    for a in range(queries):
        for b in range(a+1, queries):
            pairs.append({'query_a': a, 'query_b': b, **distribution_similarity(weights[:,a], weights[:,b])})
    return summaries, pairs


def distribution_similarity(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    a, b = a/a.sum(), b/b.sum(); middle = (a+b)/2
    kl = lambda x: float(np.sum(x*np.log(np.maximum(x, 1e-300)/np.maximum(middle, 1e-300))))
    k = min(10, len(a))
    first, second = np.argsort(-a, kind='stable')[:k], np.argsort(-b, kind='stable')[:k]
    variable = np.ptp(a) > 1e-12 and np.ptp(b) > 1e-12
    return {'js_divergence': (kl(a)+kl(b))/(2*math.log(2)),
            'cosine': float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b))),
            'spearman': float(spearmanr(a,b).statistic) if variable and len(a)>1 else float('nan'),
            'top10_overlap': len(set(first)&set(second))/k}
