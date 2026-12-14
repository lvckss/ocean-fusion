"""Keep every P05 architecture eligible for complementary joint fusion.

Per-encoder individual-RMSE architecture selectors remain diagnostics. They
must not remove a weaker but complementary architecture from the forward pool.
No numerical engine, evaluation fold, budget or supervisor is changed.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from experiments.autonomy.run import atomic
from experiments.research.composition import JointFusion
from experiments.research.jobs import hybrid_semantics
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.jobs.verify_native_semantic import audit_components
from experiments.research.protocol import Budget, ProtocolViolation, file_hash, ROOT


class AllArchitectureStudy(hybrid_semantics.HybridStudy):
    def build(self, phase):
        if phase != 'P05' or phase in self.branches:
            return super().build(phase)
        original_suite, _ = super().build(phase)
        base = original_suite['H1']
        # All original 4 encoders x 4 architectures remain in the flat pool.
        # The previous per-encoder selector does not gate their admission.
        components = self.hybrid_semantic_components
        suite, selected = self.finish_build(phase, base, components)
        for encoder in self.hybrid_encoder_searches:
            # Retain the old individual/complementary selector diagnostics.
            suite[encoder] = original_suite[encoder]
            suite['base+'+encoder] = original_suite['base+'+encoder]
            # Remove the encoder's entire architecture group, then refit fusion.
            branches = {'anchor':self.original(), **{
                name:p for name,p in self.forward[phase].items()
                if not name.startswith('P05/'+encoder+'-')}}
            suite['without-P05--'+encoder] = JointFusion(branches,
                self.cache/'P05-v8/group-ablations'/encoder)
        for name in ('H0', 'H1', 'reference-shared'):
            suite[name] = original_suite[name]
        suite['H2'] = suite['joint']; suite['phase-selector'] = selected
        self.branches[phase] = (suite, selected)
        required = {'P05/'+encoder+'-'+kind for encoder in self.hybrid_encoder_searches
                    for kind in ('mean_ridge','mean_mlp','shared','htsa')}
        if (len(original_suite)!=51 or len(suite)!=67
                or len(required) != 16 or not required <= set(self.forward[phase])
                or not set(original_suite) <= set(suite)):
            raise ProtocolViolation('A P05 architecture or original contrast was silently removed')
        return suite, selected


def execute(output, phase, action):
    # Bind the existing finite scientific adapter, not a second supervisor.
    original = hybrid_semantics.HybridStudy
    hybrid_semantics.HybridStudy = AllArchitectureStudy
    try:
        graph_test = None
        if action == 'run' and phase == 'P05':
            with Budget(output.parent,phase='P05').measured('cpu'):
                tested = subprocess.run([sys.executable,'-m','unittest',
                    'experiments.research.diagnostics.test_hybrid_all_architectures','-v'],
                    cwd=ROOT,capture_output=True,text=True,timeout=300)
            log=output/'actual_all_architecture_graph_test.log'
            log.write_text(tested.stdout+tested.stderr)
            count=re.search(r'Ran (\d+) tests? in',tested.stderr)
            if tested.returncode or not count or int(count[1])!=1 or 'skipped=' in tested.stderr:
                raise ProtocolViolation('All original architectures must remain in the full fusion graph')
            graph_test=dict(log=log.name,log_sha256=file_hash(log),actual_tests_executed=1,
                failures=0,errors=0,skipped=0,no_training_or_inference=True)
        if action == 'verify':
            proof = json.loads((output/'phases'/phase/'receipt.json').read_text())
            if proof['all_architectures_v8']['source_sha256'] != file_hash(__file__):
                raise ProtocolViolation('All-architecture hybrid changed after execution')
            if phase == 'P05':
                graph=proof['all_architectures_v8']['actual_graph_test']
                if (graph['log_sha256']!=file_hash(output/graph['log'])
                        or proof['all_architectures_v8']['forward_pool_sha256']!=file_hash(output/'phases/P05/forward_pool.json')):
                    raise ProtocolViolation('All-architecture graph proof changed')
        result = hybrid_semantics.execute(output, phase, action)
        if action == 'run':
            proof = result
            proof['all_architectures_v8'] = dict(source_sha256=file_hash(__file__),
                forward_architectures_per_encoder=['mean_ridge','mean_mlp','shared','htsa'],
                original_encoder_count=4, original_architectures_in_forward_pool=16,
                architecture_selectors_are_diagnostics_only=True,
                individual_RMSE_architecture_pruning=False,
                original_contrast_names_preserved=True,
                encoder_group_and_single_architecture_ablations_both_retained=True,
                all_admission_and_fusion_choices_train_only=True,
                exploratory_procedure_variant=True)
            if phase == 'P05':
                pool=output/'phases/P05/forward_pool.json';content=json.loads(pool.read_text())
                required={'P05/'+encoder+'-'+kind for encoder in ('big5_mpnet','mpnet','luar','qwen3')
                    for kind in ('mean_ridge','mean_mlp','shared','htsa')}
                if not required<=set(content['branches']) or content['individual_rmse_pruning']:
                    raise ProtocolViolation('A complementary original architecture was excluded')
                proof['all_architectures_v8'].update(actual_graph_test=graph_test,
                    forward_pool_sha256=file_hash(pool))
            atomic(output/'phases'/phase/'receipt.json',proof)
        elif phase == 'P05':
            if proof['all_architectures_v8']['forward_pool_sha256']!=file_hash(output/'phases/P05/forward_pool.json'):
                raise ProtocolViolation('Reconstructed all-architecture forward pool differs from its fitted graph')
            study=AllArchitectureStudy(output);study.current=phase;study.build(phase)
            components={name:p for name,p in study.hybrid_semantic_components.items()
                if p.architecture!='mean_ridge'}
            if len(components)!=12:
                raise ProtocolViolation('All twelve nonlinear native components must be audited')
            for component in components.values():component.budget=NoNewFits()
            with Budget(output.parent,phase='P05').measured('cuda'):
                native=audit_components(components,study.data['y'])
            counts={name:sum(c['component']==name for c in native['contexts']) for name in components}
            if (any(n<20 for n in counts.values())
                    or native['actual_checkpoint_references_verified']!=14*native['actual_contexts_verified']):
                raise ProtocolViolation('Complete native train/stop/mask/optimizer/epoch/replica contexts missing')
            sidecar=output/'phases/P05/actual_all_native_checkpoint_checks.json'
            atomic(sidecar,native)
            updated=json.loads((output/'phases/P05/receipt.json').read_text())
            updated['all_architectures_v8']['actual_native_verification']=dict(
                actual_context_counts_by_architecture=counts,
                actual_contexts_verified=native['actual_contexts_verified'],
                actual_unique_checkpoints_verified=native['actual_unique_checkpoints_verified'],
                actual_checkpoint_references_verified=native['actual_checkpoint_references_verified'],
                new_training_or_inference_in_checkpoint_audit=0,sha256=file_hash(sidecar))
            atomic(output/'phases/P05/receipt.json',updated)
        return result
    finally:
        hybrid_semantics.HybridStudy = original


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','verify'])
    parser.add_argument('--phase',choices=hybrid_semantics.pipeline.ORDER[5:],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=execute(args.output.resolve(),args.phase,args.action)
    print(json.dumps(dict(phase=args.phase,action=args.action,complete=value.get('complete',value.get('verified')))))
