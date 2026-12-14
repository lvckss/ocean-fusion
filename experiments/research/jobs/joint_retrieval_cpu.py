"""All49 CPU primitive branches, including all accepted retrieval controls.

Reuse original nested procedures; only joint training-fold weights are new.
No selection/encoding/tokenization or primitive training is performed here.
This supplements, rather than replaces, formal P03-P10 consolidation.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.autonomy.run import atomic,check_frozen
from experiments.research.jobs import joint_cpu
from experiments.research.jobs.count_documents import CountDocumentView
from experiments.research.jobs.fixed_fusion import link_completed
from experiments.research.jobs.retrieval_cached_study import accepted_features
from experiments.research.jobs.retrieval_features import KEYS,accepted_selections
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.jobs.verify_mean_mlp import audit_cpu_components
from experiments.research.jobs.mean_mlp_cpu import MeanMLPCPU
from experiments.research.features import statistical_pooling
from experiments.research.methods import ridge_candidates,tabular
from experiments.research.pipeline import Study,report_experiment
from experiments.research.protocol import ROOT,SPEC,ProtocolViolation,Targets,digest,file_hash
from experiments.research.tabular import nested_outer
from experiments.research.verify import remaining,verify_predictions


def reference(study):
    origin=study/'joint_cpu_v10_certificate';path=origin/'joint_cpu.json'
    accepted=json.loads((origin/'state.json').read_text()).get('done',{}).get('joint-cpu-all28-certificate')
    proof=json.loads(path.read_text())
    if not accepted or accepted['evidence_sha256']!=file_hash(path) or not proof['complete']:
        raise ProtocolViolation('Original all28 CPU reference not native accepted')
    return origin,proof,dict(run=str(origin),task='joint-cpu-all28-certificate',evidence='joint_cpu.json',evidence_sha256=file_hash(path))


def build(study,private):
    branches,groups,generation=joint_cpu.build(study,private)
    origin,features,feature_dependency=accepted_features(study.study)
    source,old,selection_dependency=accepted_selections(study.study)
    original=study.study/'numerical_retrieval_independent_v5';components={}

    def add(name,blocks,choices,empty,expected=None):
        p=tabular(blocks,choices,original/'components'/name,empty,NoNewFits())
        p.numeric_cache=original/'kernels'
        rec=old['experiments'][name]
        receipt=json.loads((source/rec['directory']/'fit_receipts.json').read_text())
        if p.identity!=receipt['procedure'] or (expected is not None and p.identity!=expected):
            raise ProtocolViolation('Retrieval primitive differs from actual accepted method: '+name)
        components[name]=p

    for encoder in ('mpnet','luar'):
        bag=study.bag(encoder);blocks=statistical_pooling(bag.means,bag.seconds,bag.counts)
        add('R0-'+encoder,blocks,ridge_candidates('R0',['S2']),bag.counts==0)
    raw=study.corpus_blocks('C0');blocks={n:raw[n] for n in ('words','chars')}
    # Original independent R0 uses these two blocks. Do not silently substitute
    # the full-phase R0 identity that also binds unused feature blocks.
    add('R0-tfidf',blocks,ridge_candidates('R0',['words','chars']),raw['post_counts']==0)
    for key in KEYS:
        folder=origin/'views'/key;view=features['views'][key]
        selected=json.loads((source/old['selections'][key]['file']).read_text())
        for encoder in ('mpnet','luar'):
            mean=np.load(folder/(encoder+'-means.npy'));second=np.load(folder/(encoder+'-seconds.npy'))
            counts=np.load(folder/(encoder+'-counts.npy'))
            add(key+'-'+encoder,statistical_pooling(mean,second,counts),ridge_candidates(key,['S2']),counts==0,
                expected=view['semantic_components'][encoder])
        docs=json.loads((folder/'documents.json').read_text())
        if digest(docs)!=view['documents_content_sha256']:raise ProtocolViolation('Original selected documents changed')
        blocks={kind:CountDocumentView(docs,kind,folder/'counts'/kind) for kind in ('words','chars')}
        add(key+'-tfidf',blocks,ridge_candidates(key,['words','chars']),np.asarray([not len(r) for r in selected['rows']]),
            expected=view['text_component_identity'])
    groups['retrieval-selected']=['retrieval/'+n for n in components if not n.startswith('R0-')]
    groups['retrieval-R0']=['retrieval/'+n for n in components if n.startswith('R0-')]
    groups['retrieval-all']=['retrieval/'+n for n in components]
    branches.update({'retrieval/'+n:joint_cpu.MemoizedBranch(p) for n,p in components.items()})
    if len(branches)!=49 or len(groups)!=7 or len(groups['retrieval-selected'])!=18 or len(groups['retrieval-R0'])!=3:
        raise ProtocolViolation('All selected and full-corpus controls must remain eligible')
    return branches,groups,generation,dict(features=feature_dependency,selections=selection_dependency)


def check_original_outputs(output,proof,ref_origin,ref,selection_origin,selection):
    count=0
    for name in proof['branches']:
        origin,prior=(selection_origin,selection) if name.startswith('retrieval/') else (ref_origin,ref)
        oldname=name[len('retrieval/'):] if name.startswith('retrieval/') else name
        record=prior['experiments'][oldname];path=origin/record['directory']/'sealed_predictions.npy'
        if file_hash(path)!=record['predictions_sha256']:
            raise ProtocolViolation('Accepted original individual predictions changed')
        actual=output/proof['experiments'][name]['directory']/'sealed_predictions.npy'
        if not np.array_equal(np.load(actual),np.load(path)):
            raise ProtocolViolation('Individual CPU primitive no longer reproduces accepted OOF')
        count+=1
    for mode in ('global','trait'):
        control='without-group-retrieval-all-'+mode
        prior=ref['experiments']['joint-'+mode]
        if not np.array_equal(np.load(output/proof['experiments'][control]['directory']/'sealed_predictions.npy'),
                              np.load(ref_origin/prior['directory']/'sealed_predictions.npy')):
            raise ProtocolViolation('Removing all retrieval branches must reproduce the matched all28 reference')
    return dict(actual_individual_OOF_arrays_bitexact_to_originals=count,actual_matched_full_reference_controls_bitexact=2)


def resource_figures(study):
    usage=json.loads((study/'usage.json').read_text());spec=json.loads(SPEC.read_text())
    limits=next(p['budget'] for p in spec['phases'] if p['id']=='P05')
    spent=dict(usage['phase_spent']['P05'])
    for key in ('cpu_job_hours','gpu_hours','active_wall_hours'):spent.setdefault(key,0.)
    prefixes=('semantic_mean','semantic_selection','joint_cpu','joint_retrieval_cpu',
        'numerical_semantic','numerical_joint_cpu','numerical_joint_retrieval_cpu')
    roots=[p for p in study.iterdir() if p.is_dir() and p.name.startswith(prefixes)]+[study/'numerical_cache_v3/P05']
    sizes={str(p.relative_to(study)):sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and not f.is_symlink()) if p.exists() else 0 for p in roots}
    spent['new_disk_gib']=sum(sizes.values())/1024**3
    balance=dict(cpu_job_hours=limits['cpu_job_hours']-spent['cpu_job_hours'],
        gpu_hours=limits['gpu_hours']-spent['gpu_hours'],wall_hours=limits['wall_hours']-spent['active_wall_hours'],
        new_disk_gib=limits['new_disk_gib']-spent['new_disk_gib'])
    if any(v<0 for v in balance.values()):raise ProtocolViolation('Existing P05 resource allocation exhausted')
    return dict(original_created=usage['created'],global_limits=usage['limits'],global_spent=usage['spent'],
        remaining_global=remaining(study),P05_limits=limits,P05_spent=spent,P05_remaining=balance,
        P05_owned_new_disk_bytes_by_directory=sizes,unclosed_P05_GPU_hours=0.,
        accounting='New hybrid weights/read/verification work belongs to P05. Existing immutable P07/P06/P09 inputs and fitted primitives remain charged to their original phases; no past cost or disk allocation is reset or reattributed.',
        shared_ledger_not_exclusive_job_cost=True,fit_count_is_telemetry=True)


def run(output):
    check_frozen(json.loads((output/'manifest.json').read_text()));remaining(output.parent)
    study=Study(output);study.current='P05';private=study.study/'numerical_joint_retrieval_cpu_v8'
    atomic(output/'usage_before_joint.json',json.loads((study.study/'usage.json').read_text()))
    with study.budget.measured('cpu'):
        tested=subprocess.run([sys.executable,'-m','unittest','experiments.research.diagnostics.test_joint_cpu','-v'],
            cwd=ROOT,capture_output=True,text=True,timeout=300)
        log=output/'actual_joint_tests.log';log.write_text(tested.stdout+tested.stderr)
        if tested.returncode or 'Ran 2 tests' not in tested.stderr or not tested.stderr.rstrip().endswith('OK'):
            raise ProtocolViolation('Original actual joint scope/weight/cache regression tests failed')
        ref_origin,ref,parent=reference(study.study);deps=joint_cpu.dependencies(study.study)
        branches,groups,generation,retrieval=build(study,private)
        suite,joints=joint_cpu.make_suite(branches,groups,private)
        if len(suite)!=161 or len(joints)!=112:raise ProtocolViolation('Predeclared complete CPU/retrieval contrasts missing')
        # Exact identity makes the no-retrieval control the original all28 joint.
        link_completed(study.study/'numerical_joint_cpu_v8/joints/joint',private/'joints/without-group-retrieval-all')
        proof=dict(complete=False,scope='all49_CPU_joint_with_selected_posts_not_full_P05_P10',
            dependencies=deps,matched_all28_reference=parent,retrieval_source=retrieval,generation=generation,
            branches={n:p.identity for n,p in branches.items()},groups=groups,
            outer_folds=5,inner_folds=3,new_primitive_fits=0,
            post_embeddings_regenerated=False,post_selection_recomputed=False,documents_retokenized=False,
            GPU_or_teacher_generation=False,test_labels_used=False,external_scores_used_for_selection=False,
            exploratory_after_earlier_external_observations=True,final_model_selected=False,
            negative_results_retained=True,individual_and_complementarity_complete=False,
            actual_tests=dict(executed=2,failures=0,errors=0,skipped=0,log_sha256=file_hash(log),
                source_sha256=file_hash(ROOT/'experiments/research/diagnostics/test_joint_cpu.py'),
                actual_passed_log_lines=[l for l in tested.stderr.splitlines() if l.endswith('... ok')]),experiments={})
        for name,p in suite.items():
            path=output/'experiments'/name
            if not (path/'fit_receipts.json').exists():nested_outer(p,study.data['y'],study.data['folds'],path)
            report=report_experiment(study,'joint-CPU-with-retrieval-all49',name,path)
            proof['experiments'][name]=dict(directory=str(path.relative_to(output)),metrics=report['metrics'],
                predictions_sha256=report['predictions_sha256'],fit_receipts_sha256=report['fit_receipts_sha256'])
            atomic(output/'partial.json',proof)
        selection_origin,selection,_=accepted_selections(study.study)
        proof['actual_original_output_checks']=check_original_outputs(output,proof,ref_origin,ref,selection_origin,selection)
        proof.update(complete=True,individual_and_complementarity_complete=True,
            actual_distinct_complete_primitive_contexts_loaded=sum(len(p.records) for p in branches.values()),
            actual_pure_memory_cache_hits=sum(p.hits for p in branches.values()))
        atomic(output/'joint_retrieval_cpu.json',proof)
    proof['actual_shared_resource_figures']=resource_figures(study.study);atomic(output/'joint_retrieval_cpu.json',proof)
    return proof


def verify(output):
    check_frozen(json.loads((output/'manifest.json').read_text()))
    study=Study(output);study.current='P05';proof=json.loads((output/'joint_retrieval_cpu.json').read_text())
    with study.budget.measured('cpu'):
        origin,ref,parent=reference(study.study)
        branches,groups,generation,retrieval=build(study,study.study/'numerical_joint_retrieval_cpu_v8')
        suite,joints=joint_cpu.make_suite(branches,groups,study.study/'numerical_joint_retrieval_cpu_v8')
        if (not proof['complete'] or len(suite)!=161 or set(suite)!=set(proof['experiments'])
                or proof['groups']!=groups or proof['branches']!={n:p.identity for n,p in branches.items()}
                or proof['generation']!=generation or proof['retrieval_source']!=retrieval
                or proof['dependencies']!=joint_cpu.dependencies(study.study) or proof['matched_all28_reference']!=parent
                or proof['external_scores_used_for_selection']
                or proof['actual_tests']['log_sha256']!=file_hash(output/'actual_joint_tests.log')):
            raise ProtocolViolation('Actual predeclared sources, branch identities, tests or complete contrasts changed')
        for name,rec in proof['experiments'].items():
            p=output/rec['directory'];saved=np.load(p/'sealed_predictions.npy')
            if file_hash(p/'sealed_predictions.npy')!=rec['predictions_sha256'] or file_hash(p/'fit_receipts.json')!=rec['fit_receipts_sha256']:
                raise ProtocolViolation('Original nested predictions or receipts changed')
            verify_predictions(saved,json.loads((p/'fit_receipts.json').read_text()),study.data['y'],study.data['folds'])
            if name in branches:
                for outer in range(5):
                    fit=np.flatnonzero(study.data['folds']!=outer);valid=np.flatnonzero(study.data['folds']==outer)
                    if not np.array_equal(saved[valid],branches[name].predict(Targets(fit,study.data['y'][fit]),valid,20261125+outer+1)['predictions']):
                        raise ProtocolViolation('Current complete primitive differs from saved individual OOF')
        actual=joint_cpu.verify_joints(branches,suite,joints,study.data['y'],study.data['folds'],output,proof['experiments'])
        if (actual['actual_joint_outer_contexts_verified']!=560 or actual['actual_complete_tuned_branch_crossfits_verified']!=78810
                or any(len(p.records)!=20 for p in branches.values()) or torch.cuda.is_initialized()):
            raise ProtocolViolation('Every complete branch crossfit, weight context and CPU condition is required')
        atomic(output/'actual_all_joint_checks.json',actual)
        mlps={n:p.procedure for n,p in branches.items() if isinstance(p.procedure,MeanMLPCPU)}
        native=audit_cpu_components(mlps,study.data['y'])
        if len(mlps)!=8 or native['actual_contexts_verified']!=160 or native['actual_fit_record_references_verified']!=2240:
            raise ProtocolViolation('Original complete CPU optimizer/normalizer/epoch/mask audits missing')
        atomic(output/'actual_CPU_native_checks.json',native)
        selection_origin,selection,_=accepted_selections(study.study)
        proof['actual_original_output_checks']=check_original_outputs(output,proof,origin,ref,selection_origin,selection)
    before=json.loads((output/'usage_before_joint.json').read_text());after=json.loads((study.study/'usage.json').read_text())
    if before['created']!=after['created'] or before['limits']!=after['limits']:raise ProtocolViolation('Original resource ledger reset or caps changed')
    atomic(output/'usage_after_joint.json',after)
    proof['actual_verification_summary']=dict(procedures=161,outer_prediction_and_mask_checks=805,
        joint_weight_contexts=560,complete_tuned_branch_crossfit_references=78810,distinct_primitive_contexts=980,
        actual_CPU_contexts_verified=160,actual_CPU_checkpoint_references_verified=2240,new_primitive_fits=0,
        matched_reference_controls_bitexact=2,all49_individuals_bitexact_to_accepted_sources=True,
        actual_joint_checks_sha256=file_hash(output/'actual_all_joint_checks.json'),
        actual_CPU_checks_sha256=file_hash(output/'actual_CPU_native_checks.json'),CUDA_initialized=False)
    proof['actual_shared_resource_figures']=resource_figures(study.study)
    atomic(output/'joint_retrieval_cpu.json',proof);return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','verify']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=(run if args.action=='run' else verify)(args.output.resolve())
    print(json.dumps(dict(complete=value['complete'],procedures=len(value['experiments']))))
