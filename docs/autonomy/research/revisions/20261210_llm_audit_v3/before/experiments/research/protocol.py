"""Fit-scoped labels, signed artifacts and bounded resource accounting.

This module does not schedule jobs. The existing autonomy supervisor owns jobs,
retries, reviews and recovery. No test labels are accepted by any method here.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from experiments.autonomy.run import atomic
from bigfive.corpus import TRAITS, assign_folds

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / 'docs/autonomy/research/PHASES.json'


class ProtocolViolation(RuntimeError):
    """Scientific failure: preserve evidence and stop; never relax the evaluator."""


class DependencyBlocked(RuntimeError):
    """Missing evidence or input; no successful scientific result exists."""


def file_hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def array_hash(value):
    value = np.asarray(value)
    return hashlib.sha256(str((value.shape, value.dtype.str)).encode() + value.tobytes()).hexdigest()


@dataclass(frozen=True)
class Targets:
    """A learner gets this object for its training authors, never the outer y."""
    ids: np.ndarray
    values: np.ndarray

    def __post_init__(self):
        ids = np.asarray(self.ids, dtype=np.int64).copy()
        values = np.asarray(self.values, dtype=np.float64).copy()
        if values.shape != (len(ids), 5) or len(np.unique(ids)) != len(ids):
            raise ProtocolViolation('Expected unique author IDs and author-by-five labels')
        observed = values[np.isfinite(values)]
        if np.isinf(values).any() or np.any((observed < 0) | (observed > 100)):
            raise ProtocolViolation('Invalid observed targets')
        ids.setflags(write=False); values.setflags(write=False)
        object.__setattr__(self, 'ids', ids); object.__setattr__(self, 'values', values)

    def subset(self, ids):
        lookup = {int(x): i for i, x in enumerate(self.ids)}
        try:
            positions = [lookup[int(x)] for x in ids]
        except KeyError as error:
            raise ProtocolViolation('Learner requested excluded targets') from error
        return Targets(np.asarray(ids), self.values[positions])

    def audit(self):
        return {'fit_ids': self.ids.tolist(), 'fit_target_sha256': array_hash(self.values),
                'fit_mask_sha256': array_hash(np.isfinite(self.values))}

    def assert_predict(self, ids):
        if np.intersect1d(self.ids, ids).size:
            raise ProtocolViolation('Training and prediction authors overlap')
        if not np.isfinite(self.values).any(0).all():
            raise ProtocolViolation('A training trait has no observed label')


def validate_dataset(root=ROOT):
    """Check fixed rows/masks via the existing evaluator; never returns test targets."""
    from experiments.semantic_mil.engine import dataset
    data = dataset(root)
    if len(data['train']) != 1288 or len(data['test']) != 323:
        raise ProtocolViolation('Original authors changed')
    mask = np.isfinite(data['y'])
    if mask.sum() != 6404 or mask.size - mask.sum() != 36:
        raise ProtocolViolation('Original missing-label mask changed')
    np.testing.assert_array_equal(data['folds'], assign_folds(1288))
    return data


class Budget:
    """Shared, locked accounting for experiment fits/tokens, not another supervisor."""
    def __init__(self, study, specification=None):
        self.study = Path(study)
        self.study.mkdir(parents=True, exist_ok=True)
        self.spec = specification or json.loads(SPEC.read_text())['budget']
        self.path = self.study / 'usage.json'

    def charge(self, **increments):
        with (self.study / 'usage.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.path.exists():
                usage = json.loads(self.path.read_text())
                if usage['limits'] != self.spec:
                    raise ProtocolViolation('Budget limits changed across contracts')
            else:
                usage = {'created': time.time(), 'limits': self.spec, 'spent': {}}
            if time.time() - usage['created'] > self.spec['elapsed_seconds_max']:
                raise DependencyBlocked('Study elapsed-time budget exhausted')
            bounds = {'fits': 'fit_count_max', 'input_tokens': 'llm_input_tokens_max',
                      'output_tokens': 'llm_output_tokens_max', 'cpu_job_hours': 'cpu_job_hours_max',
                      'gpu_hours': 'gpu_hours_max', 'active_wall_hours': 'active_wall_hours_max'}
            for key, amount in increments.items():
                if key not in bounds or not np.isfinite(amount) or amount < 0:
                    raise ProtocolViolation('Invalid budget charge')
                proposed = usage['spent'].get(key, 0) + amount
                if proposed > self.spec[bounds[key]]:
                    raise DependencyBlocked(f'Study {key} budget exhausted')
                usage['spent'][key] = proposed
            atomic(self.path, usage)
            return usage

    @contextmanager
    def measured(self, device='cpu'):
        self.charge()
        started = time.monotonic()
        try:
            yield
        finally:
            hours = (time.monotonic() - started) / 3600
            self.charge(active_wall_hours=hours, **({'gpu_hours': hours} if device == 'cuda' else {'cpu_job_hours': hours}))
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > self.spec['rss_gib_max'] * 1024**3:
                raise ProtocolViolation('RSS exceeded the preregistered limit')


def require_review(samples, annotations, minimum_precision, reviewers=2):
    """Validate complete independent human annotations, never substitute model votes."""
    expected = {str(row['sample_id']): row for row in samples}
    if len(expected) != len(samples) or not expected:
        raise ProtocolViolation('Invalid or empty review sample')
    by_reviewer = {}
    for row in annotations:
        reviewer = row.get('reviewer', '').strip()
        ident = str(row.get('sample_id', ''))
        if not reviewer or row.get('reviewer_kind') != 'human':
            raise ProtocolViolation('Preregistered human review cannot be replaced by synthetic annotations')
        if ident not in expected or row.get('body_sha256') != expected[ident]['body_sha256']:
            raise ProtocolViolation('Review is not bound to the exact sampled text')
        if row.get('supported') not in ('yes', 'no') or row.get('explicit_bigfive') not in ('yes', 'no'):
            raise ProtocolViolation('Incomplete review decision')
        if ident in by_reviewer.setdefault(reviewer, {}):
            raise ProtocolViolation('Duplicate reviewer/sample decision')
        by_reviewer[reviewer][ident] = row
    if len(by_reviewer) < reviewers or any(set(rows) != set(expected) for rows in by_reviewer.values()):
        raise DependencyBlocked(f'Complete independent annotations by {reviewers} human reviewers required')
    valid = []
    for ident in expected:
        decisions = [rows[ident] for rows in by_reviewer.values()]
        if len({(r['supported'], r['explicit_bigfive']) for r in decisions}) != 1:
            raise DependencyBlocked('Unresolved human-review disagreement')
        valid.append(decisions[0])
    if any(r['explicit_bigfive'] == 'yes' for r in valid):
        raise ProtocolViolation('Explicit Big Five disclosure in proposed retained evidence')
    precision = sum(r['supported'] == 'yes' for r in valid) / len(valid)
    if precision < minimum_precision:
        raise DependencyBlocked('Review precision below the preregistered threshold')
    return {'samples': len(valid), 'human_reviewers': sorted(by_reviewer), 'precision': precision,
            'sample_hash': digest(sorted((k, v['body_sha256']) for k, v in expected.items()))}
