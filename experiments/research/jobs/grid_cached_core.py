"""Continue unchanged P03 with native selected-grid reuse in its baseline.

The original pipeline, estimators, complete nested procedure and supervisor
remain unchanged. Existing genuine ancestor receipts and exact cache keys are
used; the optimization only avoids redundant selected-point refits.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from experiments.autonomy.run import atomic
from experiments.research.jobs import cached_core
from experiments.research.jobs.baseline_grid_reuse import GridReuseOriginal
from experiments.research.protocol import Budget, ProtocolViolation, ROOT, SPEC, file_hash


instances=[]


class GridStudy(cached_core.CachedStudy):
    def original(self):
        if self._original is None:
            self._original=GridReuseOriginal(self.cache/'historical_base',self.budget)
            instances.append(self._original)
        self._original.budget=self.budget
        return self._original


def execute(output,phase,action):
    benchmark=ROOT/'docs/autonomy/research/revisions/20261212_recovery/P03_selected_grid_reuse_v8/actual_outer0_equivalence_and_timing.json'
    measured=json.loads(benchmark.read_text())
    adapter=Path(__file__).with_name('baseline_grid_reuse.py')
    if measured['source_sha256']!=file_hash(adapter) or not measured['actual_full_predictions_weights_calibration_selections_bitexact']:
        raise ProtocolViolation('Actual numerical equivalence does not bind this optimization')
    path=output/'phases'/phase/'receipt.json'
    if action=='verify':
        old=json.loads(path.read_text())['native_selected_grid_reuse']
        if old['source_sha256']!=file_hash(__file__) or old['grid_adapter_sha256']!=file_hash(adapter):
            raise ProtocolViolation('Native grid execution adapter changed')
        if old['actual_tests']['log_sha256']!=file_hash(output/old['actual_tests']['log']):
            raise ProtocolViolation('Actual selected-grid tests changed')
    tests=None
    if action=='run':
        with Budget(output.parent,phase=phase).measured('cpu'):
            tested=subprocess.run([sys.executable,'-m','unittest',
                'experiments.research.diagnostics.test_baseline_grid_reuse','-v'],cwd=ROOT,
                capture_output=True,text=True,timeout=300)
            log=output/'actual_selected_grid_tests.log';log.write_text(tested.stdout+tested.stderr)
            if tested.returncode or 'Ran 2 tests' not in tested.stderr or not tested.stderr.rstrip().endswith('OK'):
                raise ProtocolViolation('Actual five-family selected-grid/cache scope tests failed')
            tests=dict(executed=2,failures=0,errors=0,skipped=0,log=log.name,log_sha256=file_hash(log),
                source_sha256=file_hash(ROOT/'experiments/research/diagnostics/test_baseline_grid_reuse.py'))
        instances.clear()
    with patch.object(cached_core,'CachedStudy',GridStudy):
        result=cached_core.execute(output,phase,action)
    if action=='run':
        result['native_selected_grid_reuse']=dict(source_sha256=file_hash(__file__),grid_adapter_sha256=file_hash(adapter),
            actual_tests=tests,actual_real_outer0_comparison=measured,
            actual_real_outer0_comparison_sha256=file_hash(benchmark),
            original_primitive_and_full_procedure_identities_preserved=True,
            actual_selected_grid_hits=sum(p.selected_grid_hits for p in instances),
            actual_local_search_reuses=sum(p.reused_family_searches for p in instances),
            same_all_candidate_grids_objectives_folds_masks_transforms_and_seeds=True,
            new_supervisor_or_hyperparameter_search=False,whole_study_speedup_claimed=False)
        usage=json.loads((output.parent/'usage.json').read_text())
        result['native_selected_grid_reuse']['actual_shared_resources']=dict(
            original_created=usage['created'],global_limits=usage['limits'],global_spent=usage['spent'],
            phase=phase,phase_limits=next(p['budget'] for p in json.loads(SPEC.read_text())['phases'] if p['id']==phase),
            phase_spent={**usage['phase_spent'].get(phase,{}),'gpu_hours':usage['phase_spent'].get(phase,{}).get('gpu_hours',0.)},
            no_budget_reset_or_limit_change=True,shared_ledger_not_exclusive_job_cost=True)
        atomic(path,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','verify']);parser.add_argument('--phase',choices=['P03','P04'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=execute(args.output.resolve(),args.phase,args.action)
    print(json.dumps(dict(phase=args.phase,action=args.action,complete=value.get('complete',value.get('verified')))))
