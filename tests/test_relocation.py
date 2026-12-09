"""Check preserved source/result bytes and the isolated compatibility launcher."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RelocationTests(unittest.TestCase):
    def test_historical_source_notebooks_metrics_and_predictions_are_unchanged(self):
        manifest = json.loads((ROOT / 'experiments/relocation.json').read_text())
        for record in manifest['files']:
            with self.subTest(path=record['new']):
                path = ROOT / record['new']
                expected = manifest.get('relocation_edits', {}).get(record['new'], {}).get('sha256', record['sha256'])
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        for old, version in [('baselines', 'v1'), ('baselines_v2', 'v2'), ('baselines_v3', 'v3')]:
            self.assertEqual((ROOT / 'data' / old).resolve(), ROOT / 'experiments/results' / version)

    def test_legacy_signatures_snapshot_and_child_imports_remain_valid(self):
        code = '''
import hashlib, json, os, subprocess, sys
from pathlib import Path
from experiments._compat import ArchivedPath
from baselines.estilo_v3 import context
root = ArchivedPath.cwd()
ctx = context()
saved = json.loads((root / 'data/baselines_v3/late_fusion_tfidf_estilo/metadata.json').read_text())
assert ctx['signature'] == saved['config']['engine_signature']
snapshot = json.loads((root / 'data/baselines_v3/v2_preservation_hashes.json').read_text())
for path, digest in snapshot.items():
    assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path
subprocess.run([sys.executable, '-c', 'from baselines.estilo_v3 import ROOT; assert (ROOT / "data/authors_train.csv").exists()'], check=True)
print('Historical signatures and', len(snapshot), 'v2 snapshot files verified')
'''
        import tempfile
        with tempfile.TemporaryDirectory() as work:
            Path(work, 'check_archive.py').write_text(code)
            # The runner starts this disposable module; its child must inherit
            # compatibility just as notebook kernels and joblib workers do.
            import os
            environment = dict(os.environ)
            environment['PYTHONPATH'] = str(work)
            subprocess.run([sys.executable, '-m', 'experiments.run', '-m', 'check_archive'],
                           cwd=ROOT, env=environment, check=True)


if __name__ == '__main__':
    unittest.main()
