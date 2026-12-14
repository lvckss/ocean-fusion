"""CPU Ridge/MLP architecture search using exact accepted native contexts.

This is an exploratory architecture-selection contrast, not the complete P05
GPU attention/hybrid phase. All four encoders and both fusion modes are kept.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.autonomy.run import atomic, check_frozen
from experiments.research.jobs.encoder_joint import JointEncoderSearch
from experiments.research.jobs.fixed_fusion import FixedFusion, link_completed
from experiments.research.jobs.hybrid_semantics import HybridMeanRidge, audit_joint_searches
from experiments.research.jobs.mean_mlp_cpu import MeanMLPCPU
from experiments.research.jobs.semantic_means import MeanRidgeCPU
from experiments.research.jobs.verify_fusion import NoNewFits, verify_fixed_fusions
from experiments.research.native import OriginalEnsemble
from experiments.research.pipeline import Study, report_experiment
from experiments.research.protocol import ROOT, ProtocolViolation, file_hash
from experiments.research.tabular import nested_outer
from experiments.research.verify import remaining, verify_predictions


def prerequisites(study):
    result = []
    for name, task, evidence in (
            ('semantic_mean_ridge_cpu_v7_certificate', 'independent-semantic-means', 'semantic_means.json'),
            ('semantic_mean_mlp_cpu_v6', 'semantic-mean-mlp-cpu', 'mean_mlp.json')):
        origin = study/name; path = origin/evidence
        accepted = json.loads((origin/'state.json').read_text()).get('done', {}).get(task)
        proof = json.loads(path.read_text())
        if not accepted or accepted['evidence_sha256'] != file_hash(path) or not proof['complete']:
            raise ProtocolViolation('Original CPU semantic primitive results must be accepted')
        manifest = json.loads((origin/'manifest.json').read_text())
        # Resource/document revisions do not establish numerical equivalence.
        # Check the actual unchanged model/engine and primitive adapter sources.
        critical = ['bigfive/mil.py', 'bigfive/models.py', 'experiments/semantic_mil/engine.py',
                    'experiments/semantic_mil/protocol.json', 'experiments/research/native.py',
                    'experiments/research/jobs/semantic_means.py' if 'ridge' in name else
                    'experiments/research/jobs/mean_mlp_cpu.py']
        for source in critical:
            original = manifest['protected'].get(str(ROOT/source))
            if original is None or original != file_hash(ROOT/source):
                raise ProtocolViolation('CPU primitive numerical source differs from accepted source: '+source)
        compatibility = {}
        if 'mlp' in name:
            sidecar = proof['actual_CPU_checkpoint_verification']['all_checkpoint_file_records_sidecar']
            path = origin/sidecar['file']
            if file_hash(path) != sidecar['sha256']:
                raise ProtocolViolation('Accepted original CPU checkpoint audit changed')
            verified = json.loads(path.read_text())
            for record in verified['actual_checkpoint_records']:
                if file_hash(record['file']) != record['sha256']:
                    raise ProtocolViolation('Accepted CPU checkpoint weights changed')
            for record in verified['actual_context_checks']:
                if file_hash(record['context_file']) != record['context_sha256']:
                    raise ProtocolViolation('Accepted CPU fixed-candidate calibration changed')
            compatibility = dict(actual_native_checkpoints_rehashed=len(verified['actual_checkpoint_records']),
                actual_original_contexts_rehashed=len(verified['actual_context_checks']),
                accepted_checkpoint_audit_sha256=sidecar['sha256'])
        result.append(dict(run=str(origin), task=task, evidence=evidence,
            sha256=file_hash(origin/evidence), actual_critical_numerical_source_hashes_verified=critical,
            actual_source_artifacts_verified=compatibility))
    return result


def build_components(study, private):
    components = {}
    for encoder in ('big5_mpnet', 'mpnet', 'luar', 'qwen3'):
        data = study.bag(encoder)
        legacy = MeanRidgeCPU(data, encoder, study.study/'numerical_semantic_mean_ridge_cpu_v5'/encoder)
        ridge = HybridMeanRidge(data, encoder, private/encoder/'ridge', NoNewFits(),
            legacy_directory=legacy.directory, legacy_identity=legacy.identity)
        mlp = MeanMLPCPU(data, encoder, study.study/'numerical_semantic_mean_mlp_cpu_v6'/encoder, NoNewFits())
        mlp.architecture = 'mean_mlp'
        components[encoder] = JointEncoderSearch([ridge, mlp], private/encoder/'architecture')
    return components


def run(output):
    check_frozen(json.loads((output/'manifest.json').read_text())); remaining(output.parent)
    study = Study(output); study.current = 'P05'; dependencies = prerequisites(study.study)
    atomic(output/'usage_before_selection.json', json.loads((study.study/'usage.json').read_text()))
    private = study.study/'numerical_semantic_selection_cpu_v7'
    source = study.study/'numerical_semantic_mean_mlp_cpu_v6/historical_base'
    # Share immutable completed baseline predictions; never refit cached primitives.
    link_completed(source, private/'historical_base')
    with study.budget.measured('cpu'):
        base = OriginalEnsemble(private/'historical_base', NoNewFits())
        components = build_components(study, private)
        suite = {'base':base, **components}
        for name, component in components.items():
            for mode in ('global', 'trait'):
                suite['base+'+name+'-'+mode] = FixedFusion(base,component,private/'fusions'/name,mode)
        proof = dict(complete=False, scope='CPU_two_architecture_selection_not_full_P05',
            dependencies=dependencies, outer_folds=5, inner_folds=3,
            architectures=['mean_ridge','mean_mlp'], actual_device='cpu',
            full_GPU_four_architecture_hybrid_still_required=True,
            selection_source='original_fixed_candidate_three_inner_calibrations',
            fusion_uses_complete_branch_reselection=True,
            original_primitive_no_new_fit_cache_reuse=True,
            CPU_CUDA_numerical_equivalence_claimed=False,
            test_labels_used=False, external_scores_used_for_selection=False,
            exploratory_after_previous_external_observations=True,
            negative_results_retained=True, individual_and_complementarity_complete=False,
            component_identities={n:p.identity for n,p in components.items()}, experiments={})
        for name, procedure in suite.items():
            path = output/'experiments'/name
            if not (path/'fit_receipts.json').exists():
                nested_outer(procedure, study.data['y'], study.data['folds'], path)
            report = report_experiment(study,'CPU-architecture-selection',name,path)
            proof['experiments'][name] = dict(directory=str(path.relative_to(output)),metrics=report['metrics'],
                predictions_sha256=report['predictions_sha256'],fit_receipts_sha256=report['fit_receipts_sha256'])
            atomic(output/'partial.json',proof)
        proof.update(complete=True,individual_and_complementarity_complete=True)
        atomic(output/'semantic_selection.json',proof)
    return proof


def verify(output):
    check_frozen(json.loads((output/'manifest.json').read_text()))
    proof = json.loads((output/'semantic_selection.json').read_text())
    study = Study(output); study.current='P05'; private=study.study/'numerical_semantic_selection_cpu_v7'
    if proof['dependencies'] != prerequisites(study.study):
        raise ProtocolViolation('Accepted primitive numerical dependencies changed')
    with study.budget.measured('cpu'):
        components=build_components(study,private)
        expected={'base'}|set(components)|{'base+'+n+'-'+m for n in components for m in ('global','trait')}
        if (not proof['complete'] or len(expected)!=13 or set(proof['experiments'])!=expected
                or proof['component_identities']!={n:p.identity for n,p in components.items()}
                or proof['external_scores_used_for_selection']):
            raise ProtocolViolation('CPU architecture contrasts incomplete or changed')
        for record in proof['experiments'].values():
            path=output/record['directory']
            if (file_hash(path/'sealed_predictions.npy')!=record['predictions_sha256']
                    or file_hash(path/'fit_receipts.json')!=record['fit_receipts_sha256']):
                raise ProtocolViolation('CPU selected predictions/provenance changed')
            verify_predictions(np.load(path/'sealed_predictions.npy'),
                json.loads((path/'fit_receipts.json').read_text()),study.data['y'],study.data['folds'])
        base=OriginalEnsemble(private/'historical_base',NoNewFits())
        fusions=verify_fixed_fusions(study,base,components,private,output,proof['experiments'])
        selections=audit_joint_searches(components,study.data['y'])
        if (fusions['actual_outer_fusions_verified']!=40
                or fusions['actual_complete_branch_crossfits_verified']!=240
                or selections['actual_architecture_contexts_verified']!=80
                or selections['actual_branch_calibrations_verified']!=160):
            raise ProtocolViolation('Full five-fold architecture and ensemble crossfits not verified')
        atomic(output/'actual_architecture_selection_checks.json',selections)
    if torch.cuda.is_initialized():raise ProtocolViolation('CPU architecture selection initialized CUDA')
    before=json.loads((output/'usage_before_selection.json').read_text())
    after=json.loads((study.study/'usage.json').read_text())
    if before['created']!=after['created'] or before['limits']!=after['limits']:
        raise ProtocolViolation('CPU architecture-selection original resource ledger changed')
    atomic(output/'usage_after_selection.json',after)
    proof['actual_verification_summary']=dict(procedures=13,outer_fold_mask_checks=65,
        actual_outer_fusions_verified=40,actual_complete_branch_crossfits_verified=240,
        actual_architecture_contexts_verified=80,actual_primitive_calibrations_verified=160,
        new_primitive_fits=0,cuda_initialized=False,
        selection_audit_sha256=file_hash(output/'actual_architecture_selection_checks.json'),
        shared_usage_before_sha256=file_hash(output/'usage_before_selection.json'),
        shared_usage_after_sha256=file_hash(output/'usage_after_selection.json'),
        shared_usage_not_exclusive_experiment_cost=True)
    remaining(study.study);atomic(output/'semantic_selection.json',proof)
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','verify']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=(run if args.action=='run' else verify)(args.output.resolve())
    print(json.dumps(dict(complete=value['complete'],procedures=len(value['experiments']))))
