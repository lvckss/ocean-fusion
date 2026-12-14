"""Fit counts are informational; actual resources remain bounded."""
import json
from pathlib import Path
import tempfile
import unittest
from experiments.research.protocol import Budget,SPEC,DependencyBlocked

class ComputeBudgetTests(unittest.TestCase):
 def test_fit_counts_have_no_cap_and_do_not_reset_resources(self):
  with tempfile.TemporaryDirectory() as d:
   spec=json.loads(SPEC.read_text())['budget'];b=Budget(d,spec);before=b.charge(cpu_job_hours=.1)
   after=b.charge(fits=1000000)
   self.assertEqual(after['created'],before['created']);self.assertEqual(after['spent']['cpu_job_hours'],.1)
   self.assertEqual(after['spent']['fits'],1000000);self.assertNotIn('fit_count_max',after['limits'])
 def test_measured_resource_caps_still_reject_overrun(self):
  with tempfile.TemporaryDirectory() as d:
   spec=json.loads(SPEC.read_text())['budget'];spec['cpu_job_hours_max']=1;b=Budget(d,spec);b.charge(cpu_job_hours=1)
   with self.assertRaises(DependencyBlocked):b.charge(cpu_job_hours=.01)
   self.assertEqual(json.loads(b.path.read_text())['spent']['cpu_job_hours'],1)

if __name__=='__main__':unittest.main()
