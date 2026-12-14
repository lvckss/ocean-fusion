"""Reuse accepted label-free P07 inputs in the existing full hybrid pipeline.

Original component identities and fit-local feature transformations remain
unchanged. Ancestor output paths are resolved through genuine accepted lineage
so final consolidation can read historical predictions without copying states.
"""
import argparse
import copy
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from experiments.autonomy.run import atomic
from experiments.research.jobs import hybrid_all_architectures
from experiments.research.jobs.cached_core import accepted_record
from experiments.research.jobs.count_documents import CountDocumentView
from experiments.research.jobs.fixed_fusion import link_completed
from experiments.research.jobs.retrieval_features import KEYS,accepted_selections
from experiments.research.jobs.native_semantic import NativeSemantic
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.jobs.verify_native_semantic import audit_components
from experiments.research.features import statistical_pooling
from experiments.research.methods import ridge_candidates,pooling_methods
from experiments.research.protocol import (ROOT, Budget, DependencyBlocked, ProtocolViolation,
    digest, file_hash)


def accepted_features(study):
    origin=Path(study)/'retrieval_features_v8'
    state=origin/'state.json'
    if not state.exists():raise DependencyBlocked('Exact retrieval feature preparation is not accepted yet')
    accepted=json.loads(state.read_text()).get('done',{}).get('retrieval-feature-reuse')
    path=origin/'features.json'
    if not accepted or accepted['evidence_sha256']!=file_hash(path):
        raise DependencyBlocked('Exact retrieval features not accepted by existing supervisor')
    proof=json.loads(path.read_text());binding=proof['binding']
    _,_,source=accepted_selections(study)
    if (not proof['complete'] or set(proof['views'])!=set(KEYS)
            or proof['target_labels_read'] or proof['new_post_embeddings']
            or binding['dependency']!=source
            or binding['producer_source_sha256']!=file_hash(ROOT/'experiments/research/jobs/retrieval_features.py')
            or binding['moment_function_source_sha256']!=file_hash(ROOT/'experiments/research/selection.py')
            or binding['count_source_sha256']!=file_hash(ROOT/'experiments/research/jobs/count_documents.py')
            or binding['original_document_source_sha256']!=file_hash(ROOT/'experiments/research/auxiliary.py')
            or binding['input_manifest_sha256']!=file_hash(ROOT/'data/features_v3/post_embeddings/inputs/manifest.json')):
        raise ProtocolViolation('Prepared label-free retrieval features are not methodologically compatible')
    # Check scientific inputs, not an obsolete resource/document snapshot of
    # the finished producer. Later audited budget revisions do not alter data.
    for name,sha in binding['inputs_actual_files_sha256'].items():
        if file_hash(ROOT/'data/features_v3/post_embeddings/inputs'/name)!=sha:
            raise ProtocolViolation('Original retrieval input bodies/index/metadata changed')
    for key,view in proof['views'].items():
        for name,sha in view['files'].items():
            if file_hash(origin/'views'/key/name)!=sha:
                raise ProtocolViolation('Prepared selected moments/documents/count manifest changed')
    return origin,proof,dict(run=str(origin),task='retrieval-feature-reuse',evidence='features.json',
        evidence_sha256=file_hash(path))


class CachedRetrievalStudy(hybrid_all_architectures.AllArchitectureStudy):
    def extraction(self,mode):
        if mode=='questionnaire' and self.current in ('P09b','P10'):
            if '_borrowed_questionnaire_generation' in self.memo:
                return self.memo['_borrowed_questionnaire_generation']
            origin,_,accepted,receipt=accepted_record(self.run,'P09a')
            complete=origin/'phases/P09a/generation/complete.json'
            if (not complete.exists() or receipt.get('quality_branch_blocked',True)
                    or not receipt.get('neural_rome_implementation_allowed',False)):
                raise DependencyBlocked('Accepted full Q1 generation/support audit must precede reuse')
            # Validate the existing canonical raw responses against all actual
            # accepted producers and original votes. Existing complete.json is
            # required first, so this call cannot generate responses or an audit.
            from experiments.research.jobs.questionnaire_reuse import ReusedQuestionnaireStudy,reuse_extraction
            source=ReusedQuestionnaireStudy(origin);source.current='P09a'
            source_generation_sha=file_hash(complete)
            def no_new_audit(*args,**kwargs):
                raise ProtocolViolation('Accepted questionnaire reader cannot create new audit votes')
            source.audit=no_new_audit
            generated=reuse_extraction(source)
            if (file_hash(complete)!=source_generation_sha
                    or generated['branch_blocked'] or not generated['complete']
                    or generated['quality_summary_sha256']!=receipt['quality_review']['audit_sha256']):
                raise ProtocolViolation('Accepted questionnaire generation/support eligibility changed')
            result=copy.deepcopy(generated)
            for name in ('samples','annotations','audit'):
                result['quality'][name]=str((origin/result['quality'][name]).resolve())
            if file_hash(result['quality']['audit'])!=receipt['quality_review']['audit_sha256']:
                raise ProtocolViolation('Original accepted questionnaire audit changed')
            if origin!=self.run:
                result['borrowed_from_accepted_phase']=dict(run=str(origin),task='p09a',
                    evidence='phases/P09a/receipt.json',evidence_sha256=accepted['evidence_sha256'],
                    source_generation_sha256=file_hash(complete),new_responses=0,new_audit_votes=0)
                local=self.directory('P09a')/'generation/complete.json';local.parent.mkdir(exist_ok=True)
                if local.exists() and json.loads(local.read_text())!=result:
                    raise ProtocolViolation('Existing child questionnaire features differ from accepted parent')
                if not local.exists():atomic(local,result)
            self.memo['_borrowed_questionnaire_generation']=result
            return result
        generated=super().extraction(mode)
        if mode=='questionnaire':
            # The original phase writer must read complete.json for both
            # outcomes and export an explicit quality_branch_blocked boolean.
            # Leaving this local slot set would bypass that branch of the writer.
            self.quality.pop('P09a',None)
        return generated

    def record(self,phase):
        origin,path,_,source=accepted_record(self.run,phase)
        result=copy.deepcopy(source)
        # A child contract must resolve each ancestor's own relative paths.
        # Do not rewrite accepted receipts, copy predictions or forge states.
        for record in result.get('experiments',{}).values():
            directory=(origin/record['directory']).resolve()
            if (file_hash(directory/'sealed_predictions.npy')!=record['predictions_sha256']
                    or file_hash(directory/'fit_receipts.json')!=record['fit_receipts_sha256']):
                raise ProtocolViolation('Accepted ancestor prediction or provenance changed')
            record['directory']=str(directory)
        return result

    def _retrieval_component(self,blocks,candidates,name,empty,expected=None):
        if name.startswith('R0-'):
            suffix='R0/'+name[3:]
        else:
            key,view=name.rsplit('-',1);suffix=key+'/'+view
        procedure=self.tabular(blocks,candidates,'P07/'+suffix,empty)
        if expected is not None and procedure.identity!=expected:
            raise ProtocolViolation('Prepared retrieval inputs changed the original full-phase component')
        old=self.study/'numerical_retrieval_independent_v5'
        # Exact identity/fit/valid/seed/y/mask keys guard both complete tuned
        # results and fixed-alpha primitive grids. New scopes still fit locally.
        link_completed(old/'components'/name,procedure.cache)
        procedure.numeric_cache=old/'kernels'
        return procedure

    def build(self,phase):
        if phase=='P06' and phase not in self.branches:
            base=self.build('P05')[1];bag=self.bag('luar')
            blocks=statistical_pooling(bag.means,bag.seconds,bag.counts)
            components=pooling_methods(blocks,self.cache/'P06',bag.counts==0,self.budget)
            for name,old in list(components.items()):
                if name.endswith('-mlp'):
                    # Preserve original FeatureBags/model/search. Bind explicit
                    # CUDA contexts and reuse only exact native fit signatures.
                    components[name]=NativeSemantic(old.data,old.encoder,'mean_mlp',
                        self.study/'numerical_pooling_native_v8'/name,self.budget,
                        fit_sources=(old.directory,))
            self.native_pooling_components={name:p for name,p in components.items() if name.endswith('-mlp')}
            return self.finish_build(phase,base,components)
        if phase!='P07' or phase in self.branches:return super().build(phase)
        base=self.build('P06')[1]
        origin,features,dependency=accepted_features(self.study)
        components={}
        for encoder in ('mpnet','luar'):
            bag=self.bag(encoder);blocks=statistical_pooling(bag.means,bag.seconds,bag.counts)
            components['R0-'+encoder]=self._retrieval_component(blocks,
                ridge_candidates('R0',['S2']),'R0-'+encoder,bag.counts==0)
        raw=self.corpus_blocks('C0')
        # Keep the exact original full-phase unused-feature identity, too.
        components['R0-tfidf']=self._retrieval_component(raw,
            ridge_candidates('R0',['words','chars']),'R0-tfidf',raw['post_counts']==0)
        source,prior,_=accepted_selections(self.study)
        for key in KEYS:
            view=features['views'][key];folder=origin/'views'/key
            selected=json.loads((source/prior['selections'][key]['file']).read_text())
            atomic(self.directory(phase)/(key+'-selection.json'),
                dict(source=selected['source'],rows=selected['rows']))
            for encoder in ('mpnet','luar'):
                mean=np.load(folder/(encoder+'-means.npy'));second=np.load(folder/(encoder+'-seconds.npy'))
                counts=np.load(folder/(encoder+'-counts.npy'))
                blocks=statistical_pooling(mean,second,counts)
                components[key+'-'+encoder]=self._retrieval_component(blocks,
                    ridge_candidates(key,['S2']),key+'-'+encoder,counts==0,
                    expected=view['semantic_components'][encoder])
            documents=json.loads((folder/'documents.json').read_text())
            if digest(documents)!=view['documents_content_sha256']:
                raise ProtocolViolation('Prepared retrieval document content/order changed')
            blocks={kind:CountDocumentView(documents,kind,folder/'counts'/kind) for kind in ('words','chars')}
            empty=np.asarray([not len(rows) for rows in selected['rows']])
            components[key+'-tfidf']=self._retrieval_component(blocks,
                ridge_candidates(key,['words','chars']),key+'-tfidf',empty,
                expected=view['text_component_identity'])
        self.retrieval_source_dependency=dependency
        if len(components)!=21:raise ProtocolViolation('All original21retrieval components required')
        return self.finish_build(phase,base,components)


def execute(output,phase,action):
    original=hybrid_all_architectures.AllArchitectureStudy
    hybrid_all_architectures.AllArchitectureStudy=CachedRetrievalStudy
    try:
        tests=None
        if action=='run' and phase in ('P06','P07'):
            with Budget(output.parent,phase=phase).measured('cpu'):
                tested=subprocess.run([sys.executable,'-m','unittest',
                    'experiments.research.diagnostics.test_retrieval_cached_study','-v'],
                    cwd=ROOT,capture_output=True,text=True,timeout=300)
            log=output/'phases'/phase/'actual_cached_stage_tests.log';log.parent.mkdir(parents=True,exist_ok=True)
            log.write_text(tested.stdout+tested.stderr)
            count=re.search(r'Ran (\d+) tests? in',tested.stderr)
            if tested.returncode or not count or int(count[1])!=4 or 'skipped=' in tested.stderr:
                raise ProtocolViolation('Actual pooling graph, primitive replay or ancestor-path tests failed')
            tests=dict(executed=4,failures=0,errors=0,skipped=0,synthetic_only=True,
                log=str(log.relative_to(output)),log_sha256=file_hash(log))
        if action=='verify':
            receipt=json.loads((output/'phases'/phase/'receipt.json').read_text())
            if receipt['exact_retrieval_and_lineage_adapter']['source_sha256']!=file_hash(__file__):
                raise ProtocolViolation('Retrieval/ancestor-path adapter changed after execution')
            if phase in ('P06','P07'):
                tests=receipt['exact_retrieval_and_lineage_adapter']['actual_tests']
                if tests['log_sha256']!=file_hash(output/tests['log']):
                    raise ProtocolViolation('Actual cached-stage integration test log changed')
        result=hybrid_all_architectures.execute(output,phase,action)
        if action=='run':
            result['exact_retrieval_and_lineage_adapter']=dict(source_sha256=file_hash(__file__),
                original_full_phase_model_suites_preserved=True,source_selections_recomputed=False,
                post_or_item_embeddings_regenerated=False,ancestor_output_paths_resolved_without_copying_states=True)
            if tests is not None:result['exact_retrieval_and_lineage_adapter']['actual_tests']=tests
            if phase=='P06':
                result['exact_retrieval_and_lineage_adapter'].update(
                    original_pooling_models_and_native_search_preserved=True,
                    explicit_CUDA_native_contexts_not_CPU_aliases=True,
                    old_CUDA_contexts_not_aliased=True,
                    old_native_fits_reused_only_exact_signatures=True)
            if phase=='P07':
                _,_,dependency=accepted_features(output.parent)
                result['dependency_receipts']['p07-exact-features']=dependency
                result['exact_retrieval_and_lineage_adapter'].update(actual_selected_component_identities_equal=18,
                    original_total_components=21,raw_feature_source=dependency)
            atomic(output/'phases'/phase/'receipt.json',result)
        elif phase=='P06':
            study=CachedRetrievalStudy(output);study.current=phase;study.build(phase)
            components=study.native_pooling_components
            for component in components.values():component.budget=NoNewFits()
            with study.budget.measured('cuda'):
                actual=audit_components(components,study.data['y'])
            counts={name:sum(c['component']==name for c in actual['contexts']) for name in components}
            if (len(components)!=4 or any(n<20 for n in counts.values())
                    or actual['actual_checkpoint_references_verified']!=14*actual['actual_contexts_verified']):
                raise ProtocolViolation('All four original neural pooling context families must be audited')
            sidecar=output/'phases/P06/actual_native_pooling_checkpoint_checks.json';atomic(sidecar,actual)
            updated=json.loads((output/'phases'/phase/'receipt.json').read_text())
            updated['exact_retrieval_and_lineage_adapter']['actual_native_pooling_verification']=dict(
                actual_context_counts=counts,actual_contexts_verified=actual['actual_contexts_verified'],
                actual_checkpoint_references_verified=actual['actual_checkpoint_references_verified'],
                actual_unique_checkpoints_verified=actual['actual_unique_checkpoints_verified'],
                new_training_or_inference_in_checkpoint_audit=0,sha256=file_hash(sidecar))
            atomic(output/'phases'/phase/'receipt.json',updated)
        return result
    finally:hybrid_all_architectures.AllArchitectureStudy=original


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','verify'])
    parser.add_argument('--phase',choices=('P06','P07','P08','P09a','P09b','P10'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=execute(args.output.resolve(),args.phase,args.action)
    print(json.dumps(dict(phase=args.phase,action=args.action,complete=value.get('complete',value.get('verified')))))
