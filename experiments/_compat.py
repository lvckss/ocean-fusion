"""Isolated path/import compatibility for byte-identical historical experiments.

Enabled only by experiments.run (and its child processes). Source fingerprints
keep their historical names; all I/O goes to the reorganized locations.
"""

import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'experiments/scripts'
ALIASES = [
    (ROOT / old, ROOT / new)
    for old, new in [
        ('baselines', 'experiments/scripts/baselines'),
        ('features', 'experiments/scripts/features'),
        ('preprocessing', 'experiments/scripts/preprocessing'),
        ('notebooks/v2', 'experiments/notebooks/v2'),
        ('notebooks/v3', 'experiments/notebooks/v3'),
        ('notebooks', 'experiments/notebooks/v1'),
        ('data/baselines_v3', 'experiments/results/v3'),
        ('data/baselines_v2', 'experiments/results/v2'),
        ('data/baselines', 'experiments/results/v1'),
    ]
]


def _map(path, reverse=False):
    path = Path(path)
    pairs = [(b, a) for a, b in ALIASES] if reverse else ALIASES
    for source, target in sorted(pairs, key=lambda pair: len(pair[0].parts), reverse=True):
        if path.is_relative_to(source):
            return target / path.relative_to(source)
    return path


class ArchivedPath(type(Path())):
    """Historical logical path with relocated physical filesystem operations."""

    def __fspath__(self):
        return str(_map(str(self)))

    def resolve(self, strict=False):
        physical = Path(os.path.realpath(os.fspath(self), strict=strict))
        return type(self)(str(_map(physical, reverse=True)))


class _Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        # Never rewrite disk sources or trust bytecode from their old location.
        source = self.get_data(self.path).decode('utf-8')
        source = source.replace('from pathlib import Path',
                                'from experiments._compat import ArchivedPath as Path')
        return compile(source, self.path, 'exec')


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        search = [str(SCRIPTS)] if path is None else path
        spec = importlib.machinery.PathFinder.find_spec(fullname, search)
        if spec and spec.origin and Path(spec.origin).is_relative_to(SCRIPTS):
            if isinstance(spec.loader, importlib.machinery.SourceFileLoader):
                spec.loader = _Loader(fullname, spec.origin)
            return spec
        return None


def install():
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    # Also supports unittest discovery and legacy subprocess/module launches.
    if str(SCRIPTS) not in sys.path:
        sys.path.append(str(SCRIPTS))

