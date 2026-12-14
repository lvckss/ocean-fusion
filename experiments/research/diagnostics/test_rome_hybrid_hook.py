import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.autonomy.run import atomic
from experiments.research.protocol import DependencyBlocked, ProtocolViolation, file_hash
from experiments.research.questionnaires import Inventory
from experiments.research.rome.job import accepted_training_answers


class FormalRomeHookTests(unittest.TestCase):
    def test_exact_accepted_training_reuse_and_no_generation_or_test_access(self):
        inv = Inventory('bfi2-60', tuple('synthetic ' + str(i) for i in range(60)), 1, 5,
            domains=tuple(i // 12 for i in range(60)), facets=tuple(i // 4 for i in range(60)))
        with tempfile.TemporaryDirectory() as folder:
            origin = Path(folder)
            (origin / 'phases/P09a/generation').mkdir(parents=True)
            (origin / 'phases/P09a/quality').mkdir()
            audit = origin / 'phases/P09a/quality/audit.json'; atomic(audit, dict(quality_passed=True))
            sha = file_hash(audit)
            evidence = 'phases/P09a/receipt.json'
            receipt = dict(complete=True, q1_actual_comparison_complete=True,
                neural_rome_implementation_allowed=True, quality_branch_blocked=False,
                experiments={'Q1-selector': {}}, quality_review=dict(audit=str(audit.relative_to(origin)), audit_sha256=sha))
            atomic(origin / evidence, receipt)
            raw = json.dumps(dict(item_ids=list(range(1,61)), responses=[3]+[None]*59,
                                  support_ids=[[7]]+[[]]*59))
            generation = dict(complete=True, branch_blocked=False, quality_summary_sha256=sha,
                records={str(a): {inv.name: dict(raw=raw, fragments=[dict(post_id=7)])} for a in range(1288)})
            atomic(origin / 'phases/P09a/generation/complete.json', generation)
            study = SimpleNamespace(run=origin, study=origin.parent, inventories=lambda: [inv])
            expected = np.full((1288,60), np.nan); expected[:,0] = 3
            dependency = {'p09a':dict(run=str(origin), evidence=evidence)}
            with patch('experiments.research.pipeline.prerequisite', return_value=dependency), \
                 patch('experiments.research.jobs.q1_bfi2.teacher_blocks', return_value=(expected, {}, {})) as loader:
                values, _ = accepted_training_answers(study)
                np.testing.assert_array_equal(values, expected)
                loader.assert_called_once_with(origin.parent, require_test=False)
                # Altering otherwise valid synthetic answers is rejected.
                changed = expected.copy(); changed[0,0] = 2
                loader.return_value = (changed, {}, {})
                with self.assertRaises(ProtocolViolation):
                    accepted_training_answers(study)
                receipt['quality_branch_blocked'] = True
                atomic(origin / evidence, receipt)
                with self.assertRaises(DependencyBlocked):
                    accepted_training_answers(study)


if __name__ == '__main__':
    unittest.main()
