"""Expose actual tests/resources omitted from the original joint CPU receipt.

Retain the original native rejection and all numerical artifacts. Re-run the
unchanged full verifier; no primitive model is trained and no acceptance is
copied. The existing supervisor makes a fresh decision on the complete record.
"""
import argparse
import json
from pathlib import Path
import shutil

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.jobs import joint_cpu
from experiments.research.pipeline import Study, report_experiment
from experiments.research.protocol import ProtocolViolation, ROOT, SPEC, file_hash
from experiments.research.verify import remaining


def enrich(output, source):
    state = json.loads((source / 'state.json').read_text())
    test = output / 'actual_joint_tests.log'; text = test.read_text()
    required = ['test_actual_cached_joint_weight_corruption_is_rejected',
                'test_complete_reselected_contexts_large_joint_and_fit_label_cache_isolation']
    if ('Ran 2 tests' not in text or not text.rstrip().endswith('OK')
            or any(not any(line.startswith(n) and line.endswith('... ok') for line in text.splitlines()) for n in required)):
        raise ProtocolViolation('Original two synthetic tests did not actually execute successfully')
    manifest = json.loads((source / 'manifest.json').read_text())
    relative = 'experiments/research/diagnostics/test_joint_cpu.py'
    if manifest['protected'].get(str(ROOT / relative)) != file_hash(ROOT / relative):
        raise ProtocolViolation('Actual test execution does not bind the unchanged test source')
    proof = json.loads((output / 'joint_cpu.json').read_text())
    usage = json.loads((output.parent / 'usage.json').read_text())
    spec = json.loads(SPEC.read_text()); available = remaining(output.parent)
    phase = next(p['budget'] for p in spec['phases'] if p['id'] == 'P05')
    proof['actual_tests'] = dict(executed=2, failures=0, errors=0, skipped=0,
        required_tests=required, actual_passed_log_lines=[line for line in text.splitlines() if line.endswith('... ok')],
        log_sha256=file_hash(test), source_sha256=file_hash(ROOT / relative))
    proof['actual_shared_resource_figures'] = dict(original_created=usage['created'],
        global_limits=usage['limits'], global_spent=usage['spent'],
        P05_limits=phase, P05_spent=usage['phase_spent']['P05'], remaining=available,
        source_command_wall_seconds=[step['ended']-step['started'] for step in state['job_result']['steps']],
        shared_ledger_not_exclusive_model_cost=True, fit_count_is_telemetry=True,
        native_GPU_generator_may_have_unclosed_measurement=True)
    proof['original_execution'] = dict(run=str(source), evidence_sha256=file_hash(source / 'joint_cpu.json'),
        original_native_status=state['status'], original_rejection_retained=True,
        original_review=json.loads((source / 'attempts/joint-cpu-all28-01/review-01/answer.json').read_text()),
        original_run_and_verifier_returncodes=[step['returncode'] for step in state['job_result']['steps']],
        numerical_method_source_unchanged=True, new_primitive_fits=0,
        certificate_source_sha256=file_hash(__file__))
    atomic(output / 'joint_cpu.json', proof)
    return proof


def execute(output, action):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    source = output.parent / 'joint_cpu_v8'
    check_frozen(json.loads((source / 'manifest.json').read_text()))
    state = json.loads((source / 'state.json').read_text())
    if state['status'] != 'blocked' or state['job_result']['returncode'] != 0:
        raise ProtocolViolation('Original rejection or actual successful numerical execution changed')
    study = Study(output); study.current = 'P05'
    if action == 'run':
        with study.budget.measured('cpu'):
            proof = json.loads((source / 'joint_cpu.json').read_text())
            for record in proof['experiments'].values():
                folder = source / record['directory']; target = output / record['directory']
                target.mkdir(parents=True, exist_ok=True)
                for name, key in [('sealed_predictions.npy','predictions_sha256'), ('fit_receipts.json','fit_receipts_sha256')]:
                    if file_hash(folder / name) != record[key]:
                        raise ProtocolViolation('Original predictions/provenance changed')
                    shutil.copy2(folder / name, target / name)
            for name in ['usage_before_joint.json', 'actual_joint_tests.log']:
                shutil.copy2(source / name, output / name)
            atomic(output / 'joint_cpu.json', proof)
    proof = joint_cpu.verify(output)
    if action == 'run':
        with study.budget.measured('cpu'):
            for name, record in proof['experiments'].items():
                report_experiment(study, 'joint-CPU-all28', name, output / record['directory'])
    return enrich(output, source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run','verify']); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); value = execute(args.output.resolve(), args.action)
    print(json.dumps(dict(complete=value['complete'], procedures=len(value['experiments']),
        tests=value['actual_tests'], P05_spent=value['actual_shared_resource_figures']['P05_spent'])))
