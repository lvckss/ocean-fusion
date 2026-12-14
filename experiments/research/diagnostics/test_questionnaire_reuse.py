import hashlib
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.research.jobs.questionnaire_reuse import balanced_support_samples, reuse_extraction, NAMES, AUDIT_COUNTS
from experiments.research.features import deterministic_sample
from experiments.research.protocol import DependencyBlocked, ProtocolViolation, file_hash
from experiments.research.questionnaires import Inventory


class ReusedQuestionnaireTests(unittest.TestCase):
    def test_exact_original_balanced200_and_bounded_merge_equivalence(self):
        full = {name:[dict(sample_id=f'{author}-{name}-{item}', body='synthetic training posts',
                          body_sha256=hashlib.sha256(b'synthetic training posts').hexdigest(),
                          proposal='synthetic item response') for author in range(80) for item in range(60)]
                for name in NAMES}
        reference = balanced_support_samples(full)
        self.assertEqual(len(reference), 200)
        small = {name:[] for name in NAMES}
        for name in NAMES:
            for first in range(0,len(full[name]),60):
                small[name].extend(full[name][first:first+60])
                if len(small[name]) > 2000:
                    small[name] = deterministic_sample(small[name], AUDIT_COUNTS[name],
                        'quality-questionnaire-balanced-' + name)
        self.assertEqual(reference, balanced_support_samples(small))
        for name, count in AUDIT_COUNTS.items():
            self.assertEqual(sum('-'+name+'-' in r['sample_id'] for r in reference), count)
        # A missing inventory cannot silently donate its audit allocation to
        # an inventory with higher synthetic answer coverage.
        full['ipip50'] = full['ipip50'][:66]
        with self.assertRaises(DependencyBlocked):
            balanced_support_samples(full)

    def test_synthetic_canonical_reuse_keeps_test_out_of_support_audit_and_preserves_negative(self):
        # Explicit synthetic fixtures test the adapter. Native producer/loaders
        # are tested separately and never replaced in scientific execution.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root/'teacher_bfi2_v5/contexts').mkdir(parents=True)
            (root/'teacher_bfi2_v5/binding.json').write_text('{}')
            inventories = []
            values = {}; paths = {}
            for name in NAMES:
                n = 50 if name == 'ipip50' else 60
                inv = Inventory(name, tuple(f'synthetic {name} item {i}' for i in range(n)),
                    -3 if name == 'rome-mbti60' else 1, 3 if name == 'rome-mbti60' else 5,
                    domains=tuple(i//12 for i in range(60)) if name == 'bfi2-60' else (),
                    facets=tuple(i//4 for i in range(60)) if name == 'bfi2-60' else ())
                inventories.append(inv)
                p = root/(name+'.json')
                p.write_text(json.dumps(dict(raw=json.dumps(dict(item_ids=list(range(1,n+1)),
                    responses=[3]*n, support_ids=[[7]]*n)))))
                paths[name] = {a:p for a in range(1611)}
                values[name] = np.full((1611,n),3.)
            for a in range(1611):
                (root/'teacher_bfi2_v5/contexts'/f'{a}.json').write_text(json.dumps(dict(
                    author_id='synthetic-'+str(a), fragments=[dict(post_id=7,
                    fragment_text='I enjoy reading books.',body_sha256='synthetic',fragment_start=0)])))
            study = SimpleNamespace(study=root,run=root/'run',memo={},quality={},
                inventories=lambda:inventories,budget=SimpleNamespace(measured=lambda _:nullcontext()))
            def directory(phase):
                p = study.run/'phases'/phase;p.mkdir(parents=True,exist_ok=True);return p
            study.directory = directory
            def audit(phase, chosen, task, minimum):
                self.assertEqual((phase,task,minimum),('P09a','questionnaire',.9))
                self.assertEqual(len(chosen),200)
                self.assertTrue(all(int(r['sample_id'].split('-')[0])<1288 for r in chosen))
                p=directory(phase)/'quality/audit.json';p.parent.mkdir();p.write_text('{}')
                study.quality[phase]=dict(audit=str(p.relative_to(study.run)),audit_sha256=file_hash(p))
                return dict(quality_passed=False)
            study.audit = audit
            with patch('experiments.research.jobs.questionnaire_reuse.accepted_roster',
                       return_value=(values,paths,{'explicit_synthetic_fixture':True})), \
                 patch('experiments.research.audits.verify') as verifier:
                first = reuse_extraction(study)
                self.assertTrue(first['branch_blocked'])
                self.assertEqual(first['teacher_responses_regenerated'],0)
                self.assertEqual(len(first['records']),1611)
                study.memo.clear()
                replay = reuse_extraction(study)
                self.assertEqual(first,replay);verifier.assert_called_once()
                study.memo.clear()
                p=directory('P09a')/'generation/complete.json'
                corrupted=json.loads(p.read_text());corrupted['records']['0']['bfi2-60']['raw']='{}'
                p.write_text(json.dumps(corrupted))
                with self.assertRaises(ProtocolViolation):
                    reuse_extraction(study)


if __name__ == '__main__':
    unittest.main()
