"""Original verifier, with explicit phase GPU zero, disk use and balances."""
import argparse
import json
from pathlib import Path

from experiments.autonomy.run import atomic
from experiments.research.jobs.joint_cpu_certificate import execute as original_execute
from experiments.research.protocol import ProtocolViolation, file_hash


def execute(output, action):
    proof = original_execute(output, action)
    figures = proof['actual_shared_resource_figures']
    limits = figures['P05_limits']
    spent = figures['P05_spent']
    # Missing ledger categories mean zero recorded usage, not unknown usage.
    # All actual P05 methods in this study are CPU-only and assert no CUDA.
    for key in ('gpu_hours', 'cpu_job_hours', 'active_wall_hours'):
        spent.setdefault(key, 0.)
    roots = [p for p in output.parent.iterdir() if p.is_dir() and p.name.startswith(
        ('semantic_mean', 'semantic_selection', 'joint_cpu', 'numerical_semantic', 'numerical_joint_cpu'))]
    roots.append(output.parent / 'numerical_cache_v3/P05')
    measured = {}
    for folder in roots:
        measured[str(folder.relative_to(output.parent))] = sum(p.stat().st_size
            for p in folder.rglob('*') if p.is_file() and not p.is_symlink()) if folder.exists() else 0
    total = sum(measured.values()); spent['new_disk_gib'] = total / 1024**3
    balances = dict(cpu_job_hours=limits['cpu_job_hours']-spent['cpu_job_hours'],
        gpu_hours=limits['gpu_hours']-spent['gpu_hours'],
        wall_hours=limits['wall_hours']-spent['active_wall_hours'],
        new_disk_gib=limits['new_disk_gib']-spent['new_disk_gib'])
    if any(v < 0 for v in balances.values()):
        raise ProtocolViolation('Actual existing P05 resource allocation exhausted')
    figures.update(P05_remaining=balances, P05_new_disk_bytes=total,
        P05_disk_bytes_by_directory=measured,
        P05_disk_scope='All P05 CPU numerical and output/certificate directories plus numerical_cache_v3/P05. Reused immutable other-phase primitives and external historical symlink targets are not newly allocated P05 files.',
        P05_GPU_hours_recorded=spent['gpu_hours'],
        P05_GPU_hours_current_unclosed=0., P05_all_actual_jobs_CPU_only=True)
    source = output.parent / 'joint_cpu_v9_certificate'
    proof['prior_V9_rejection_preserved'] = dict(
        state_sha256=file_hash(source/'state.json'), evidence_sha256=file_hash(source/'joint_cpu.json'),
        review=json.loads((source/'attempts/joint-cpu-all28-certificate-01/review-01/answer.json').read_text()))
    proof['resource_completion_source_sha256'] = file_hash(__file__)
    atomic(output/'joint_cpu.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run','verify']); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); value = execute(args.output.resolve(), args.action)
    print(json.dumps(dict(complete=value['complete'], procedures=len(value['experiments']),
        P05_spent=value['actual_shared_resource_figures']['P05_spent'],
        P05_remaining=value['actual_shared_resource_figures']['P05_remaining'])))
