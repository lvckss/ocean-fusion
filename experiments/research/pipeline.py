"""Scientific jobs and verifiers for the existing finite autonomy supervisor.

No job loop, external-score decisions or hidden human callbacks live here.
Q2/Q3 are deliberately unavailable until an accepted Q1 comparison exists.
"""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from bigfive.mil import BagStore,atomic_numpy
from experiments.autonomy.run import atomic,check_frozen
from experiments.research.protocol import (ROOT,SPEC,Budget,Targets,ProtocolViolation,DependencyBlocked,
                                          file_hash,digest,array_hash,validate_dataset)
from experiments.research.tabular import Candidate,RawCounts,TabularProcedure,StackProcedure,nested_outer
from experiments.research.composition import ProcedureSelector,JointFusion,marginal_suite
from experiments.research.methods import (ridge_candidates,mbti_methods,kernel_methods,
                                         autodescription_methods,pooling_methods,tabular,auxiliary_mbti_methods)
from experiments.research.native import OriginalEnsemble,SemanticProcedure,ArchitectureSelector,source_identity
from experiments.research.features import (author_features,safe_pattern_source,statistical_pooling,mbti_counts,
                                          mbti_axes,deterministic_sample,SELF_SELECT)
from experiments.research.auxiliary import DocumentView,AuxiliaryMBTI
from experiments.research.questionnaires import Inventory,response_candidates,answer_features,parse_response
from experiments.research.verify import remaining,scientific_phase,verify_predictions

ORDER=['P00','P01','P02','P03','P04','P05','P06','P07','P08','P09a','P09b','P10']
ALEJANDRO=ROOT.parent/'p5-alejandro/variantes_finales/variantes_finales/4_autodescripciones.py'


class FinalCounts(RawCounts):
    """Nested fits use raw counts; final test uses the verified all-train TFIDF."""
    def __init__(self,path,kind):
        super().__init__(path);self.final=ROOT/'data/features_v3/tfidf_full'/kind
        self.signature['final_tfidf']={name:file_hash(self.final/name) for name in ('X_train.npz','X_test.npz','vectorizer.joblib')}
    def fold_features(self,fit,valid):
        if np.max(valid,initial=-1)<1288:return super().fold_features(fit,valid)
        from scipy import sparse
        if not np.array_equal(fit,np.arange(1288)) or np.any(np.asarray(valid)<1288):
            raise ProtocolViolation('Test features only available to final all-training fit')
        return (sparse.load_npz(self.final/'X_train.npz'),sparse.load_npz(self.final/'X_test.npz')[np.asarray(valid)-1288],
                {'fit_ids':list(map(int,fit)),'final_all_train_tfidf_hashes':self.signature['final_tfidf']})


def write_samples(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['sample_id','body_sha256','body','proposal']);writer.writeheader();writer.writerows(rows)


def sample_record(ident,body,proposal):
    return {'sample_id':str(ident),'body':body,'body_sha256':hashlib.sha256(body.encode()).hexdigest(),'proposal':proposal}


def accepted_phase_quality(run,phase):
    """Bind downstream quality decisions to an actually accepted LLM receipt."""
    run=Path(run).resolve();origins=[run]
    if (run/'parent_contract.json').exists():
        origins.append(Path(json.loads((run/'parent_contract.json').read_text())['run']).resolve())
    for origin in origins:
        state_path=origin/'state.json'
        if not state_path.exists():continue
        accepted=json.loads(state_path.read_text()).get('done',{}).get(phase.lower())
        if accepted is None:continue
        path=origin/'phases'/phase/'receipt.json'
        if not path.exists() or file_hash(path)!=accepted['evidence_sha256']:
            raise ProtocolViolation('Accepted source-quality phase receipt changed: '+phase)
        record=json.loads(path.read_text());excluded=record.get('quality_branch_blocked')
        if record.get('phase')!=phase or record.get('complete') is not True or type(excluded) is not bool:
            raise ProtocolViolation('Explicit accepted source-quality decision missing: '+phase)
        quality=record.get('quality_review')
        if not isinstance(quality,dict) or not quality.get('audit'):
            raise DependencyBlocked('Source LLM audit receipt missing: '+phase)
        audit_path=origin/quality['audit']
        if not audit_path.exists() or file_hash(audit_path)!=quality.get('audit_sha256'):
            raise ProtocolViolation('Source LLM quality audit changed: '+phase)
        audit=json.loads(audit_path.read_text())
        if (audit.get('complete') is not True or audit.get('reviewer_kind')!='llm'
                or audit.get('human_validation') is not False or audit.get('labels_used') is not False
                or audit.get('test_text_used') is not False):
            raise ProtocolViolation('Downstream source quality must be explicitly automated')
        if type(audit.get('quality_passed')) is not bool or audit['quality_passed']==excluded:
            raise ProtocolViolation('Source phase and LLM quality decision disagree')
        return not excluded,{'phase':phase,'run':str(origin),'receipt_sha256':file_hash(path),
                             'audit_sha256':file_hash(audit_path),'allowed':not excluded}
    raise DependencyBlocked('No supervisor-accepted source-quality phase: '+phase)


def verify_input_quality(run,phase,proof):
    if phase!='P04':return True
    allowed,binding=accepted_phase_quality(run,'P02')
    if proof.get('input_quality_decisions',{}).get('P02')!=binding:
        raise ProtocolViolation('P04 does not bind the accepted P02 source-quality decision')
    names=set(proof.get('experiments',{}))
    auxiliary={name for name in names if name.startswith(('aux-','base+aux-','without-P04--aux-'))}
    if not allowed and auxiliary:
        raise ProtocolViolation('Quality-excluded MBTI source reintroduced by P04 auxiliary/explicit branch')
    required={'aux-'+form for form in ('predicted','explicit','both')}
    required|={'base+'+name for name in list(required)}
    if allowed and not required<=names:
        raise ProtocolViolation('Admissible auxiliary MBTI comparisons were silently omitted')
    return True


def sample_matches(posts,train,task,count,patterns=None):
    groups={'self':[],'mention':[]} if task=='mbti' else {'all':[]}
    csv.field_size_limit(10**8)
    with Path(posts).open() as stream:
        for row in csv.DictReader(stream):
            if row['username'] not in train:continue
            body=row['body'];ident=row['source_post_id']
            if task=='mbti':
                value=mbti_counts(body)
                group='self' if value['self'].any() else 'mention'
                if not value['mentions'].any():continue
                proposal=json.dumps({'extraction_kind':group,'type_counts':value[group if group=='self' else 'mentions'].tolist()})
            else:
                matched=[name for name,pattern in patterns.items() if re.search(pattern,body,re.I)]
                if not matched:continue
                group='all';proposal=json.dumps({'first_person_pattern_families':matched})
            groups[group].append(sample_record(task+':'+ident,body,proposal))
            if len(groups[group])>=2000:groups[group]=deterministic_sample(groups[group],count,task)
    return [r for key,rows in groups.items() for r in deterministic_sample(rows,count//len(groups),task)]


class Study:
    def __init__(self,output):
        self.run=Path(output).resolve();self.study=self.run.parent;self.spec=json.loads(SPEC.read_text())
        self.data=validate_dataset();self.names=[a['username'] for a in self.data['authors']]
        self.train=set(self.names[:1288]);self.cache=self.study/'numerical_cache_v3'
        self.memo={};self.bags={};self.forward={};self._c0=None;self._lexical=None;self._original=None
        self.current='P00';self.quality={};self.branches={}
    @property
    def budget(self):return Budget(self.study,phase='P09' if self.current.startswith('P09') else self.current)
    def directory(self,phase):
        path=self.run/'phases'/phase;path.mkdir(parents=True,exist_ok=True);return path
    def record(self,phase):
        path=self.directory(phase)/'receipt.json'
        if not path.exists() and (self.run/'parent_contract.json').exists():
            parent=Path(json.loads((self.run/'parent_contract.json').read_text())['run'])
            candidate=parent/'phases'/phase/'receipt.json'
            accepted=json.loads((parent/'state.json').read_text()).get('done',{}).get(phase.lower())
            if candidate.exists() and accepted and accepted['evidence_sha256']==file_hash(candidate):path=candidate
        if not path.exists():raise DependencyBlocked('Missing previous phase receipt: '+phase)
        return json.loads(path.read_text())
    def bag(self,encoder):
        if encoder not in self.bags:
            old=ROOT/f'experiments/results/semantic_mil_v1/{encoder}__shared/author_moments'
            # Use only the original signed moment cache when it really exists.
            for candidate in (ROOT/f'experiments/results/semantic_mil_v1/author_moments/{encoder}',
                              ROOT/f'data/features_v3/post_embeddings/{encoder}/author_moments',
                              ROOT/f'experiments/results/semantic_mil_v1/{encoder}__shared/moments',old):
                if (candidate/'manifest.json').exists():old=candidate;break
            if not (old/'manifest.json').exists():
                matches=list((ROOT/'experiments/results/semantic_mil_v1').glob(f'{encoder}__*/moments/manifest.json'))
                if matches:old=matches[0].parent
                else:old=self.study/'moments'/encoder
            self.bags[encoder]=BagStore(ROOT/'data/features_v3/post_embeddings',encoder,old)
        return self.bags[encoder]
    def original(self):
        if self._original is None:self._original=OriginalEnsemble(self.cache/'historical_base',self.budget)
        self._original.budget=self.budget;return self._original
    def patterns(self):
        source=self.study/'inputs/alejandro_autodesc_source.py'
        meta=json.loads((ROOT/'docs/audits/alejandro_20261209.json').read_text())
        expected=next(row['sha256'] for row in meta['source_files'] if row['relative_path']=='4_autodescripciones.py')
        if not source.exists() or file_hash(source)!=expected:raise DependencyBlocked('Audited 15-pattern Alejandro literal source missing or changed')
        return safe_pattern_source(source)
    def corpus_blocks(self,name):
        if name in self.memo:return self.memo[name]
        postpath=ROOT/'data/processed_v3/posts_clean.csv' if name=='C0' else self.study/'corpora/C1/posts_clean.csv'
        folder=self.study/'features'/name
        binding={'posts':file_hash(postpath),'authors':digest(self.names),'patterns':self.patterns(),
                 'extractor_sha256':file_hash(ROOT/'experiments/research/features.py')}
        if (folder/'binding.json').exists():
            if json.loads((folder/'binding.json').read_text())!=binding:raise ProtocolViolation('Feature source incompatibility')
            meta=json.loads((folder/'manifest.json').read_text());blocks={}
            for key,sha in meta['files'].items():
                if file_hash(folder/(key+'.npy'))!=sha:raise ProtocolViolation('Feature matrix changed')
                blocks[key]=np.load(folder/(key+'.npy'))
        else:
            with self.budget.measured('cpu'):
                blocks=author_features(postpath,self.names,self.patterns(),folder)
            atomic(folder/'binding.json',binding)
        if name=='C0':
            blocks.update({kind:FinalCounts(ROOT/f'data/features_v3/raw_{label}_counts/counts_train.npz',kind)
                           for kind,label in [('words','word'),('chars','char')]})
            blocks['style']=np.r_[np.load(ROOT/'data/features_v3/estilo/X_original_train.npy'),
                                      np.load(ROOT/'data/features_v3/estilo/X_original_test.npy')]
        else:
            with self.budget.measured('cpu'):
                documents,style=self.documents(postpath,folder/'documents')
            blocks.update(words=DocumentView(documents,'words'),chars=DocumentView(documents,'chars'),style=style)
        self.memo[name]=blocks;return blocks
    def documents(self,postpath,destination):
        from bigfive.features import manual_features
        destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
        signature={'posts':file_hash(postpath),'authors':digest(self.names),'feature_source':file_hash(ROOT/'bigfive/_estilo.py')}
        info=destination/'manifest.json'
        if info.exists():
            manifest=json.loads(info.read_text())
            if manifest['signature']!=signature:raise ProtocolViolation('Document/style cache changed')
            if any(file_hash(destination/name)!=sha for name,sha in manifest['files'].items()):raise ProtocolViolation('Document/style artifact corrupted')
            return json.loads((destination/'documents.json').read_text()),np.load(destination/'style.npy')
        lookup={name:i for i,name in enumerate(self.names)};posts=[[] for _ in self.names]
        csv.field_size_limit(10**8)
        with Path(postpath).open() as stream:
            for row in csv.DictReader(stream):posts[lookup[row['username']]].append(row['body'])
        style=manual_features(posts);documents=[' \n '.join(rows) for rows in posts]
        (destination/'documents.json').write_text(json.dumps(documents));atomic_numpy(destination/'style.npy',style)
        atomic(info,{'signature':signature,'files':{name:file_hash(destination/name) for name in ('documents.json','style.npy')}})
        return documents,style
    def tabular(self,blocks,candidates,name,empty=None):
        return tabular(blocks,candidates,self.cache/name,empty,self.budget)
    def corpus_names(self):
        result=['C0']
        if (self.study/'corpora/C1/manifest.json').exists():result.append('C1')
        return result
    def audit(self,phase,samples,task,minimum):
        from experiments.research.audits import audit_samples,verify
        output=self.directory(phase)/'quality';output.mkdir(exist_ok=True)
        write_samples(output/'samples.csv',samples)
        if not (output/'audit.json').exists():audit_samples(samples,output,self.study,task,minimum)
        verify(output,self.study);proof=json.loads((output/'audit.json').read_text())
        self.quality[phase]={'samples':str((output/'samples.csv').relative_to(self.run)),
                             'annotations':str((output/'annotations.csv').relative_to(self.run)),
                             'audit':str((output/'audit.json').relative_to(self.run)),
                             'audit_sha256':file_hash(output/'audit.json')}
        return proof
    def allowed(self,phase):
        if phase in self.quality:
            return json.loads((self.run/self.quality[phase]['audit']).read_text())['quality_passed']
        return accepted_phase_quality(self.run,phase)[0]
    def finish_build(self,phase,base,components,joint=True):
        # Forward fusion is flat. Pairwise diagnostics can use the previous
        # complete ensemble, but it never becomes a recursively nested branch
        # of every subsequent joint predictor.
        previous=ORDER[ORDER.index(phase)-1]
        pool=dict(self.forward.get(previous,{}))
        primary={phase+'/'+name:procedure for name,procedure in components.items() if not name.startswith(('kernel-without-','late-without-'))}
        pool.update(primary);self.forward[phase]=pool
        suite=marginal_suite(base,components,self.cache/(phase+'-marginals'),joint=False)
        if not components:
            suite['phase-selector']=base;self.branches[phase]=(suite,base);return suite,base
        anchor=self.original();branches={'anchor':anchor,**pool}
        suite['joint']=JointFusion(branches,self.cache/(phase+'-flat-joint'))
        if joint:
            for name in primary:
                reduced={key:value for key,value in branches.items() if key!=name}
                if len(reduced)>1:suite['without-'+name.replace('/','--')]=JointFusion(reduced,self.cache/phase/('without-'+name.replace('/','--')))
                else:suite['without-'+name.replace('/','--')]=anchor
        selector=ProcedureSelector({'anchor':anchor,'joint':suite['joint']},self.cache/(phase+'-selector'))
        atomic(self.directory(phase)/'forward_pool.json',{'kind':'flat_primitive_pool','branches':{k:v.identity for k,v in branches.items()},
            'previous_phase_selector_is_forward_branch':False,'individual_rmse_pruning':False,
            'ablation_diagnostics_not_forward_candidates':['kernel-without-*','late-without-*'],'outer_scores_used':False})
        suite['phase-selector']=selector;self.branches[phase]=(suite,selector)
        return suite,selector
    def build(self,phase):
        if phase in self.branches:return self.branches[phase]
        if phase=='P01':
            base=self.original();components={}
            for corpus in self.corpus_names():
                b=self.corpus_blocks(corpus);empty=b['post_counts']==0
                for block in ('words','chars','style'):
                    components[corpus+'-'+block]=self.tabular(b,ridge_candidates(block,[block]),'P01/'+corpus+'/'+block,empty)
                components[corpus+'-tfidf']=self.tabular(b,ridge_candidates('tfidf',['words','chars']),'P01/'+corpus+'/tfidf',empty)
                components[corpus+'-tfidf-style']=JointFusion({k:components[corpus+'-'+k] for k in ('words','chars','style')},
                                                    self.cache/'P01'/corpus/'style-fusion',allow_base=False)
            return self.finish_build(phase,base,components,joint=False)
        previous=ORDER[ORDER.index(phase)-1];base=self.build(previous)[1]
        if phase=='P02':
            components={}
            if self.allowed(phase):
                for corpus in self.corpus_names():
                    b=self.corpus_blocks(corpus)
                    components.update({corpus+'-'+key:value for key,value in mbti_methods(b,self.cache/'P02'/corpus,b['post_counts']==0,self.budget).items()})
            return self.finish_build(phase,base,components)
        b=self.corpus_blocks('C0');empty=b['post_counts']==0
        if phase=='P03':
            # Fixed M4 on C0 equalizes information across all three fusion families.
            blocks={k:b[k] for k in ('words','chars','style')};blocks['mbti']=b['M4'] if self.allowed('P02') else np.zeros_like(b['M4'])
            components=kernel_methods(blocks,self.cache/'P03',empty,self.budget)
            late={k:self.tabular(blocks,ridge_candidates(k,[k]),'P03/late/'+k,empty) for k in blocks}
            components['F0']=JointFusion(late,self.cache/'P03/late/joint',allow_base=False)
            for dropped in blocks:
                reduced={k:v for k,v in blocks.items() if k!=dropped}
                candidates=[]
                for family in ('F1','F2'):
                    for c in components[family].candidates:
                        from dataclasses import replace
                        keep=[i for i,k in enumerate(c.blocks) if k!=dropped]
                        weights=tuple(c.weights[i] for i in keep);total=sum(weights)
                        if total>0:candidates.append(replace(c,name=c.name+'-without-'+dropped,blocks=tuple(c.blocks[i] for i in keep),weights=tuple(w/total for w in weights)))
                components['kernel-without-'+dropped]=self.tabular(reduced,candidates,'P03/without/'+dropped,empty)
                components['late-without-'+dropped]=JointFusion({key:value for key,value in late.items() if key!=dropped},
                                            self.cache/'P03/late'/('without-'+dropped),allow_base=False)
            return self.finish_build(phase,base,components)
        if phase=='P04':
            components=autodescription_methods(b,self.cache/'P04',empty,self.budget)
            style_candidates=[Candidate('style-rbf-'+str(alpha)+'-'+str(gamma),('style',),algorithm='kernel',alpha=alpha,style_rbf_gamma=gamma)
                              for alpha in self.spec['grids']['ridge_alphas'] for gamma in self.spec['grids']['kernel_rbf_gamma']]
            components['style-rbf']=self.tabular(b,style_candidates,'P04/style-rbf',empty)
            source_allowed,_=accepted_phase_quality(self.run,'P02')
            components.update(auxiliary_mbti_methods(b,self.cache/'P04/aux',empty,self.budget,
                                                    source_quality_allowed=source_allowed))
            selected,matched=self.autodescription_documents()
            for name,documents in [('autodesc',selected),('matched',matched)]:
                blocks={kind:DocumentView(documents,kind) for kind in ('words','chars')}
                components['tfidf-'+name]=self.tabular(blocks,ridge_candidates(name,list(blocks)),'P04/tfidf/'+name,empty)
            return self.finish_build(phase,base,components)
        if phase=='P05':
            components={};encoders={}
            for encoder in ('big5_mpnet','mpnet','luar','qwen3'):
                procedures={architecture:SemanticProcedure(self.bag(encoder),encoder,architecture,self.cache/'P05'/encoder/architecture,self.budget)
                            for architecture in ('mean_ridge','mean_mlp','shared','htsa')}
                components.update({encoder+'-'+name:p for name,p in procedures.items()})
                encoders[encoder]=ArchitectureSelector(list(procedures.values()),self.cache/'P05'/encoder/'selector')
            suite,selector=self.finish_build(phase,base,encoders)
            suite.update(marginal_suite(base,components,self.cache/'P05/architecture-marginals',joint=False))
            suite['H0']=self.original();suite['H1']=base
            suite['reference-shared']=StackProcedure(self.original(),components['luar-shared'],self.cache/'P05/reference')
            suite['H2']=suite['joint']
            suite['phase-selector']=selector;self.branches[phase]=(suite,selector);return suite,selector
        if phase=='P06':
            bag=self.bag('luar');blocks=statistical_pooling(bag.means,bag.seconds,bag.counts)
            return self.finish_build(phase,base,pooling_methods(blocks,self.cache/'P06',bag.counts==0,self.budget))
        if phase=='P07':
            from experiments.research.selection import PostSelector,selected_moments
            selector=PostSelector(self.bag('mpnet'));queries,domains=self.queries();components={}
            for encoder in ('mpnet','luar'):
                bag=self.bag(encoder);blocks=statistical_pooling(bag.means,bag.seconds,bag.counts)
                components['R0-'+encoder]=self.tabular(blocks,ridge_candidates('R0',['S2']),'P07/R0/'+encoder,bag.counts==0)
            components['R0-tfidf']=self.tabular(b,ridge_candidates('R0',['words','chars']),'P07/R0/tfidf',empty)
            for method in ('R1','R2','R3'):
                for k in (32,128):
                    key=f'{method}-{k}';rows=[selector.select(a,method,k,queries,domains) for a in range(len(self.names))]
                    atomic(self.directory(phase)/(key+'-selection.json'),{'source':self.bag('mpnet').source,'rows':[r.tolist() for r in rows]})
                    for encoder in ('mpnet','luar'):
                        with self.budget.measured('cpu'):
                            mean,second,counts=selected_moments(self.bag(encoder),rows)
                        blocks=statistical_pooling(mean,second,counts)
                        components[key+'-'+encoder]=self.tabular(blocks,ridge_candidates(key,['S2']),f'P07/{key}/{encoder}',counts==0)
                    docs=[' \n '.join(selector.corpus.texts(r)) for r in rows]
                    blocks={kind:DocumentView(docs,kind) for kind in ('words','chars')}
                    components[key+'-tfidf']=self.tabular(blocks,ridge_candidates(key,list(blocks)),'P07/'+key+'/tfidf',np.asarray([len(r)==0 for r in rows]))
            selector.close();return self.finish_build(phase,base,components)
        if phase=='P08':
            blocks=self.evidence_blocks();components={}
            for name,matrix in blocks.items():
                candidates=ridge_candidates(name,[name])
                candidates.extend(Candidate(f'{name}-catboost-{j}',(name,),algorithm='catboost',catboost=tuple(sorted(c.items()))) for j,c in enumerate(self.spec['grids']['catboost']))
                components[name]=self.tabular(blocks,candidates,'P08/'+name,empty)
            return self.finish_build(phase,base,components)
        if phase=='P09a':
            blocks=self.questionnaire_blocks();components={}
            if 'bfi2-60__raw' in blocks:
                candidates=response_candidates(blocks,self.spec['grids'])
                for inventory in ('rome-mbti60','ipip50','bfi2-60'):
                    for algorithm in ('ridge','catboost'):
                        for with_luar in ((False,True) if inventory=='bfi2-60' else (False,)):
                            family=[c for c in candidates if c.name.startswith(inventory+'-') and c.algorithm==algorithm and ('luar_mean' in c.blocks)==with_luar]
                            name=inventory+('+U' if with_luar else '')+'-'+algorithm
                            components[name]=self.tabular(blocks,family,'P09a/'+name,empty)
                components['Q1-selector']=self.tabular(blocks,candidates,'P09a/all-77',empty)
                components['coverage-control']=self.tabular({'coverage':blocks['coverage']},ridge_candidates('coverage',['coverage']),'P09a/coverage',empty)
            return self.finish_build(phase,base,components)
        if phase=='P09b':
            q1=self.record('P09a')
            if not q1.get('neural_rome_implementation_allowed'):
                raise DependencyBlocked('No accepted valid Q1 Ridge/CatBoost comparison; neural ROME remains prohibited')
            # The package must be implemented and frozen only after Q1 is accepted.
            from experiments.research.rome.job import build_after_q1
            suite,selector=build_after_q1(self,base)
            self.branches[phase]=(suite,selector);return suite,selector
        raise DependencyBlocked('Neural ROME implementation requires accepted Q1; no automatic premature architecture construction')
    def autodescription_documents(self):
        path=self.study/'features/autodescription_documents.json'
        if path.exists():value=json.loads(path.read_text());return value['selected'],value['matched']
        from bigfive.post_embeddings import PostCorpus
        corpus=PostCorpus(ROOT/'data/features_v3/post_embeddings/inputs');bag=self.bag('mpnet');selected=[];matched=[]
        for a in range(len(self.names)):
            rows=bag.rows(a);texts=corpus.texts(rows);chosen=[i for i,t in enumerate(texts) if SELF_SELECT.search(t)]
            # Deterministic greedy length-matched control; no labels or model scores.
            available=set(range(len(texts)));control=[]
            for i in chosen:
                # Prefer non-selected posts; overlapping controls are reported when
                # an author has insufficient alternative text, never invented.
                pool=available-set(chosen) or available
                other=min(pool,key=lambda j:(abs(len(texts[j])-len(texts[i])),hashlib.sha256(str(int(bag.index[rows[j]]['source_post_id'])).encode()).hexdigest()))
                control.append(other);available.remove(other)
            selected.append(' \n '.join(texts[i] for i in chosen));matched.append(' \n '.join(texts[i] for i in control))
        corpus.close();atomic(path,{'selected':selected,'matched':matched,'source':bag.source});return selected,matched
    def inventories(self):
        return [Inventory(**json.loads((self.study/'inputs'/(name+'.json')).read_text())) for name in ('rome-mbti60','ipip50','bfi2-60')]
    def queries(self):
        from experiments.research.selection import encode_items
        inventory=self.inventories()[1]
        with Budget(self.study,phase='P07').measured('cuda'):
            vectors,ordered=encode_items([inventory],self.study/'items50')
        return vectors,np.asarray(inventory.domains)
    def extraction(self,mode):
        """Frozen text-only generator with preflight pilot and one format retry."""
        from experiments.research.generation import FrozenGenerator,validate_evidence
        from experiments.research.selection import PostSelector
        from experiments.research.contexts import pack
        from experiments.research.audits import audit_samples,verify as verify_audit
        folder=self.directory('P08' if mode=='evidence' else 'P09a')/'generation';folder.mkdir(exist_ok=True)
        manifest=folder/'complete.json'
        if manifest.exists():return json.loads(manifest.read_text())
        phase='P08' if mode=='evidence' else 'P09';budget=Budget(self.study,phase=phase)
        inventories=self.inventories();queries,domains=self.queries();selector=PostSelector(self.bag('mpnet'))
        rows_by_author=[selector.select(a,'R3',32,queries,domains) for a in range(len(self.names))]
        pilot=sorted(range(1288),key=lambda a:hashlib.sha256(('pilot:'+self.names[a]).encode()).hexdigest())[:32]
        author_order=pilot+[a for a in range(len(self.names)) if a not in pilot]
        records={};samples=[];costs=[];failed=[];started=time.monotonic()
        with budget.measured('cuda'):
            generator=FrozenGenerator(ROOT/'data/models/research/qwen3_1_7b',self.spec['grids']['llm_revision'],folder/'cache',budget)
            for position,a in enumerate(author_order):
                remaining(self.study);records[str(a)]={}
                kinds=('E1','E2') if mode=='evidence' else inventories
                shared=pack(selector,a,rows_by_author[a],generator.tokenizer,inventories=inventories)[0] if mode!='evidence' else None
                for kind in kinds:
                    fragments=shared if shared is not None else pack(selector,a,rows_by_author[a],generator.tokenizer,kind=kind)[0]
                    ident=fragments[0].author_id if fragments else 'empty-author-'+str(a)
                    name=kind if isinstance(kind,str) else kind.name
                    try:
                        saved=generator.evidence(ident,fragments,kind) if mode=='evidence' else generator.answer(kind,fragments)
                    except DependencyBlocked as exc:
                        failed.append({'author':a,'kind':name,'error':str(exc)})
                        atomic(folder/'branch_failure.json',{'failed':failed,'stop':'technical_schema_or_context','fallback':'E0' if mode=='evidence' else 'Q0'})
                        # The bounded failed branch is preserved. No prompt iteration.
                        atomic(manifest,{'complete':True,'branch_blocked':True,'failure':failed,'records':{},'samples':[]})
                        selector.close();return json.loads(manifest.read_text())
                    records[str(a)][name]={'raw':saved['raw'],'fragments':[f.payload() for f in fragments],'author_id':ident}
                    costs.extend(saved['attempts'])
                    if a<1288:
                        body='\n'.join(f.text for f in fragments)
                        if mode=='evidence':
                            value=validate_evidence(saved['raw'],ident,fragments)
                            for j,observation in enumerate(value['observations']):samples.append(sample_record(f'{a}-{name}-{j}',body,json.dumps(observation)))
                        else:
                            answers=parse_response(saved['raw'],kind,{f.post_id for f in fragments})
                            for j,response in enumerate(answers):
                                if np.isfinite(response):samples.append(sample_record(f'{a}-{name}-{j}',body,json.dumps({'item':kind.items[j],'response':int(response),'anchors':{'lower':kind.lower,'upper':kind.upper}})))
                    atomic(folder/'progress.json',{'authors_completed':position+1,'total':len(author_order),'last_author':a,'mode':mode})
                if position==31:
                    projected={key:sum(c[key] for c in costs)*len(self.names)/32 for key in ('input_tokens','output_tokens')}
                    elapsed=time.monotonic()-started;projected['gpu_hours']=elapsed*len(self.names)/32/3600
                    envelope=next(p['budget'] for p in self.spec['phases'] if p['id']==phase)
                    usage=json.loads((self.study/'usage.json').read_text());local=usage.get('phase_spent',{}).get(phase,{})
                    for key in ('input_tokens','output_tokens'):
                        limit=envelope['llm_'+key];past=local.get(key,0)
                        # This process has already charged pilot tokens; compare remaining work.
                        unspent_projection=projected[key]-sum(c[key] for c in costs)
                        if not self.spec['budget'].get('local_llm_tokens_advisory',False) and past+unspent_projection>limit:raise DependencyBlocked('Pilot forecasts phase token budget exhaustion: '+key)
                    if projected['gpu_hours']>envelope['gpu_hours']:raise DependencyBlocked('Pilot forecasts phase GPU exhaustion')
                    atomic(folder/'pilot.json',{'authors':pilot,'projected':projected,'labels_used':False,'target_metrics_computed':False})
        del generator;gc.collect()
        import torch;torch.cuda.empty_cache();selector.close()
        chosen=deterministic_sample(samples,200,'quality-'+mode)
        if len(chosen)<200:
            atomic(manifest,{'complete':True,'branch_blocked':True,'failure':'insufficient supported outputs for 200-sample quality audit','records':records,'samples':chosen})
            return json.loads(manifest.read_text())
        actual='P08' if mode=='evidence' else 'P09a';quality=self.audit(actual,chosen,'evidence' if mode=='evidence' else 'questionnaire',.9)
        result={'complete':True,'branch_blocked':not quality['quality_passed'],'records':records,'samples':chosen,
                'quality':self.quality[actual],'quality_summary_sha256':file_hash(self.run/self.quality[actual]['audit'])}
        atomic(manifest,result);return result
    def evidence_blocks(self):
        b=self.corpus_blocks('C0');blocks={'E0':b['volume']};generated=self.extraction('evidence')
        if generated['branch_blocked']:return blocks
        for kind in ('E1','E2'):
            matrix=np.zeros((len(self.names),5*5+5))
            for a in range(len(self.names)):
                observations=json.loads(generated['records'][str(a)][kind]['raw'])['observations']
                traits=('agreeableness','openness','conscientiousness','extraversion','neuroticism')
                for obs in observations:
                    if obs['construct'] not in traits or obs['subject']!='self':continue
                    t=traits.index(obs['construct']);p={'positive':0,'negative':1,'uncertain':2}[obs['polarity']]
                    matrix[a,t*5+p]+=1;matrix[a,t*5+3]+=obs['time_scope']=='habitual';matrix[a,t*5+4]+=obs['negated']
                matrix[a,25:]=[len(observations),len({x['context'] for x in observations}),len({x['post_id'] for x in observations}),
                                len({x['construct'] for x in observations}),not observations]
            blocks[kind]=matrix
        return blocks
    def questionnaire_blocks(self):
        generated=self.extraction('questionnaire');blocks={};coverage=[]
        if generated['branch_blocked']:return blocks
        for inventory in self.inventories():
            answers=np.full((len(self.names),len(inventory.items)),np.nan)
            for a in range(len(self.names)):
                item=generated['records'][str(a)][inventory.name]
                answers[a]=parse_response(item['raw'],inventory,{f['post_id'] for f in item['fragments']})
            blocks[inventory.name+'__raw']=answer_features(answers,inventory)
            if inventory.name!='rome-mbti60':blocks[inventory.name+'__aggregate']=answer_features(answers,inventory,True)
            atomic_numpy(self.directory('P09a')/(inventory.name+'-responses.npy'),answers)
            coverage.append(np.isfinite(answers).mean(1))
        blocks['luar_mean']=self.bag('luar').means;blocks['coverage']=np.c_[np.asarray(coverage).T,self.corpus_blocks('C0')['volume']]
        return blocks


def guards(directory):
    """Executable leakage evidence bound to numerical sources, not receipt flags."""
    patterns=['test_research*.py','test_prompt_binding.py','test_structured_questionnaires.py','test_composition.py','test_automatic_audits.py','test_pipeline.py','test_quality_dependencies.py','test_context_budget.py','test_budget_stop.py']
    logs=[]
    for i,pattern in enumerate(patterns):
        path=directory/f'guards-{i}.log'
        with path.open('w') as stream:
            result=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p',pattern,'-v'],cwd=ROOT,
                                  stdout=stream,stderr=subprocess.STDOUT,timeout=300)
        if result.returncode:raise ProtocolViolation('Scientific isolation regression: '+pattern)
        logs.append(path)
    # The final flat ensemble exceeds eight branches; verify that actual size,
    # not only the old small synthetic fusion examples, before scientific fits.
    extra=directory/'guards-scalable-numerics.log'
    with extra.open('w') as stream:
        result=subprocess.run([sys.executable,'-m','unittest','discover','-s','experiments/research/jobs/tests','-p','test_*.py','-v'],
                              cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=300)
    if result.returncode:raise ProtocolViolation('Scalable fusion or teacher/Q1 identity regression')
    # Full suites contain the actual outer-label and heldout-transform mutation tests.
    bindings=source_identity()
    bindings.update({str(p.relative_to(ROOT)):file_hash(p) for p in
        [ROOT/'bigfive/fusion.py',ROOT/'bigfive/_simplex_large.py',
         *sorted((ROOT/'experiments/research/jobs/tests').glob('test_*.py'))]})
    for pattern in patterns:
        bindings.update({str(p.relative_to(ROOT)):file_hash(p) for p in (ROOT/'tests').glob(pattern)})
    return {name:{'passed':True,'log':str(logs[0].relative_to(directory.parent.parent)),
                   'log_sha256':file_hash(logs[0]),'source_hashes':bindings}
            for name in ('outer_label_mutation','heldout_text_fit_isolation')}


def prerequisite(run,phase):
    if phase=='P00':
        dep=run.parent/'corpus_audit_certificate_v3';task='corpus-llm-certificate';evidence='audit_certificate.json'
    else:
        dep=run;previous=ORDER[ORDER.index(phase)-1];task=previous.lower();evidence=f'phases/{previous}/receipt.json'
        if phase=='P09b' and (run/'parent_contract.json').exists():
            dep=Path(json.loads((run/'parent_contract.json').read_text())['run'])
    state=json.loads((dep/'state.json').read_text());accepted=state.get('done',{}).get(task)
    if accepted is None or accepted['evidence_sha256']!=file_hash(dep/evidence):
        raise DependencyBlocked('Previous task not accepted by existing supervisor: '+task)
    return {task:{'run':str(dep),'task':task,'evidence':evidence,'evidence_sha256':accepted['evidence_sha256']}}


def descriptive_result(y,prediction):
    from bigfive.models import metrics
    result=metrics(y,prediction);result['MAE_por_rasgo']={};result['Pearson_por_rasgo']={}
    for j,name in enumerate(json.loads(SPEC.read_text())['traits']):
        observed=np.isfinite(y[:,j]);a,b=y[observed,j],prediction[observed,j]
        result['MAE_por_rasgo'][name]=float(np.mean(np.abs(a-b)))
        result['Pearson_por_rasgo'][name]=float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
    return result


def report_experiment(study,phase,name,target):
    receipts=json.loads((target/'fit_receipts.json').read_text());prediction=np.load(target/'sealed_predictions.npy')
    verify_predictions(prediction,receipts,study.data['y'],study.data['folds'])
    report={'phase':phase,'experiment':name,'complete_nested_experiment':True,'outer_folds':5,
        'inner_folds':3,'observed_targets':int(np.isfinite(study.data['y']).sum()),
        'metrics':descriptive_result(study.data['y'],prediction),'predictions_sha256':file_hash(target/'sealed_predictions.npy'),
        'fit_receipts_sha256':file_hash(target/'fit_receipts.json'),'used_for_selection':False,
        'interpretation':'Descriptive outer nested CV; exploratory research; all model/feature/fusion choices remain inner-only. No best-OOF independent claim.',
        'test_labels_used':False,'protocol_sha256':file_hash(SPEC)}
    folder=study.run/'reports'/phase;folder.mkdir(parents=True,exist_ok=True)
    atomic(folder/(name.replace('/','--')+'.json'),report);return report


def report_existing(output):
    """Evaluate complete historical nested predictions without retraining/selection."""
    run=Path(output).resolve();check_frozen(json.loads((run/'manifest.json').read_text()));data=validate_dataset()
    old=run.parent/'autonomous_A_v3_flat';partial=json.loads((old/'phases/P01/partial.json').read_text());results={}
    for name in ('base','C0-words'):
        record=partial['experiments'][name];folder=old/record['directory']
        if file_hash(folder/'sealed_predictions.npy')!=record['predictions_sha256'] or file_hash(folder/'fit_receipts.json')!=record['fit_receipts_sha256']:
            raise ProtocolViolation('Historical completed experiment was altered')
        receipts=json.loads((folder/'fit_receipts.json').read_text());prediction=np.load(folder/'sealed_predictions.npy')
        verify_predictions(prediction,receipts,data['y'],data['folds'])
        results[name]={'metrics':descriptive_result(data['y'],prediction),'predictions_sha256':file_hash(folder/'sealed_predictions.npy'),
                      'receipt_sha256':file_hash(folder/'fit_receipts.json'),'source_procedure':receipts['procedure']}
    proof={'complete':True,'scope':'completed_individual_nested_experiments_not_full_P01','results':results,
        'outer_folds':5,'inner_folds':3,'observed_labels':6404,'missing_labels':36,
        'folds_sha256':array_hash(data['folds']),'mask_sha256':array_hash(np.isfinite(data['y'])),
        'external_scores_used_for_selection':False,'test_labels_used':False,'new_model_fits':0,
        'protocol_hash':file_hash(SPEC),'interpretation':'Exploratory descriptive reporting; all v4 methods and grids frozen before observation; never optimize on these external OOF.'}
    atomic(run/'existing_nested_metrics.json',proof);return proof


def independent(output,phase,verify=False):
    """Existing numerical methods run before unrelated expensive prerequisites.

    These diagnostics complement the original fully tuned ensemble. They do
    not claim completion of the later full hybrid consolidation phase.
    """
    run=Path(output).resolve();check_frozen(json.loads((run/'manifest.json').read_text()));remaining(run.parent)
    directory=run/'independent'/phase;directory.mkdir(parents=True,exist_ok=True)
    if verify:
        proof=json.loads((directory/'receipt.json').read_text());data=validate_dataset()
        for rec in proof['experiments'].values():
            target=run/rec['directory'];prediction=np.load(target/'sealed_predictions.npy')
            verify_predictions(prediction,json.loads((target/'fit_receipts.json').read_text()),data['y'],data['folds'])
            if file_hash(target/'sealed_predictions.npy')!=rec['predictions_sha256']:raise ProtocolViolation('Independent prediction changed')
        return proof
    study=Study(run);study.current=phase;base=study.original();components={}
    if phase=='P06':
        bag=study.bag('luar');blocks=statistical_pooling(bag.means,bag.seconds,bag.counts)
        for name in ('S0','S1','S2','S3'):
            components[name+'-ridge']=tabular(blocks,ridge_candidates(name,[name]),study.cache/'P06'/(name+'-ridge'),bag.counts==0,study.budget)
    elif phase=='P07':
        from experiments.research.selection import PostSelector,selected_moments
        selector=PostSelector(study.bag('mpnet'));queries,domains=study.queries()
        for method in ('R1','R2','R3'):
            for k in (32,128):
                key=f'{method}-{k}';rows=[selector.select(a,method,k,queries,domains) for a in range(len(study.names))]
                for encoder in ('mpnet','luar'):
                    bag=study.bag(encoder)
                    with study.budget.measured('cpu'):mean,second,counts=selected_moments(bag,rows)
                    blocks=statistical_pooling(mean,second,counts)
                    components[key+'-'+encoder]=tabular(blocks,ridge_candidates(key,['S2']),study.cache/'P07'/key/encoder,counts==0,study.budget)
                docs=[' \n '.join(selector.corpus.texts(r)) for r in rows]
                blocks={kind:DocumentView(docs,kind) for kind in ('words','chars')}
                components[key+'-tfidf']=tabular(blocks,ridge_candidates(key,list(blocks)),study.cache/'P07'/key/'tfidf',np.asarray([len(r)==0 for r in rows]),study.budget)
        selector.close()
    else:raise ProtocolViolation('Only preregistered pooling/retrieval methods are independent jobs')
    suite={'base':base,**components}
    suite.update({'base+'+name:StackProcedure(base,p,study.cache/'independent'/phase/('base+'+name)) for name,p in components.items()})
    proof={'complete':False,'scope':'independent_nested_diagnostics_not_full_phase_acceptance','phase':phase,
        'outer_folds':5,'inner_folds':3,'test_labels_used':False,'experiments':{},'external_scores_used_for_selection':False}
    for name,p in suite.items():
        target=directory/'experiments'/name
        if not (target/'fit_receipts.json').exists():nested_outer(p,study.data['y'],study.data['folds'],target)
        rec=report_experiment(study,'independent-'+phase,name,target)
        proof['experiments'][name]={'directory':str(target.relative_to(run)),'predictions_sha256':rec['predictions_sha256'],
                                   'fit_receipts_sha256':rec['fit_receipts_sha256'],'metrics':rec['metrics']}
        atomic(directory/'partial.json',proof)
    proof['complete']=True;atomic(directory/'receipt.json',proof);return proof


def run_phase(output,phase):
    run=Path(output).resolve();remaining(run.parent);manifest=json.loads((run/'manifest.json').read_text());check_frozen(manifest)
    deps=prerequisite(run,phase);study=Study(run);study.current=phase;directory=study.directory(phase)
    leakage=guards(directory)
    proof={'phase':phase,'protocol_hash':file_hash(SPEC),'dependency_receipts':deps,
           'folds_sha256':array_hash(study.data['folds']),'mask_sha256':array_hash(np.isfinite(study.data['y'])),
           'selection_scope':'training_context_only','fit_audit':{},'leakage_tests':leakage,
           'artifact_reuse':{'post_embeddings_regenerated':False,'training_moments_reused':True},
           'individual_complete':True,'complementarity_complete':True,'negative_results_retained':True,
           'budget':remaining(run.parent),'external_scores_released':False,'violations':[],'complete':False,
           'human_validation':False,'human_intervention_required':False,'research_status':'exploratory_automated_audit',
           'experiments':{}}
    if phase=='P00':
        source=run.parent/'preparation/embedding_integrity.json';reuse=json.loads(source.read_text())
        for name,sha in reuse['source_hashes'].items():
            if file_hash(name)!=sha:raise ProtocolViolation('Historical corpus source changed')
        for item in [reuse['inputs_manifest']]+[item for model in reuse['models'].values() for item in model.values() if isinstance(item,dict) and 'path' in item]:
            if file_hash(item['path'])!=item['sha256']:raise ProtocolViolation('Historical embedding artifact incompatible')
        from experiments.semantic_mil.engine import load_protocol
        from experiments.semantic_mil.report import ExistingEnsemble
        base=ExistingEnsemble(ROOT,study.data,load_protocol())
        for fold in range(5):base.calibration(fold,np.flatnonzero(study.data['folds']!=fold),np.flatnonzero(study.data['folds']==fold))
        import resource
        import torch
        reference=json.loads((run.parent/'preparation/inventory.json').read_text())
        if proof['folds_sha256']!=reference['folds_sha256'] or proof['mask_sha256']!=reference['mask_sha256']:
            raise ProtocolViolation('Original fold/mask reference mismatch')
        proof['original_fold_mask_reference']={'folds_sha256':reference['folds_sha256'],'mask_sha256':reference['mask_sha256'],
            'reference_receipt_sha256':file_hash(run.parent/'preparation/inventory.json'),'matched':True}
        usage=json.loads((run.parent/'usage.json').read_text())
        proof['real_resource_limits']=usage['limits'];proof['cumulative_resources_spent']=usage['spent']
        proof['memory']={'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'ram_cap_bytes':usage['limits']['rss_gib_max']*1024**3,'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,
            'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
            'gpu_allowed_reserved_bytes':min(usage['limits']['vram_gib_absolute_max']*1024**3,int(usage['limits']['vram_capacity_fraction_max']*torch.cuda.get_device_properties(0).total_memory))}
        if proof['memory']['process_peak_rss_bytes']>proof['memory']['ram_cap_bytes'] or proof['memory']['gpu_peak_reserved_bytes']>proof['memory']['gpu_allowed_reserved_bytes']:
            raise ProtocolViolation('Actual entry resource limit exceeded')
        proof.update(complete=True,scope='scientific_technical_entry_gate',embedding_reuse_sha256=file_hash(source),original_calibrations_verified=5,
                     numerical_bindings={p['id']:p['command_binding'] for p in study.spec['phases']},
                     neural_rome_deferred_until_Q1=True)
        atomic(directory/'receipt.json',proof);return proof
    if phase=='P01':
        from experiments.research.corpus_variant import corpus_review_gate,build_c1
        batch=run.parent/'preparation/corpus_review';quality=corpus_review_gate(batch)
        if quality['c1_allowed'] and not (run.parent/'corpora/C1/manifest.json').exists():build_c1(ROOT,batch,run.parent/'corpora/C1')
        proof['corpus_automatic_audit']=quality;proof['quality_branch_blocked']=not quality['c1_allowed']
        proof['fallback']='C0' if not quality['c1_allowed'] else None
    elif phase in ('P02','P04'):
        if phase=='P04':
            _,source_quality=accepted_phase_quality(run,'P02')
            proof['input_quality_decisions']={'P02':source_quality}
        task='mbti' if phase=='P02' else 'autodescription';size=200 if phase=='P02' else 150
        samples=sample_matches(ROOT/'data/processed_v3/posts_clean.csv',study.train,task,size,study.patterns())
        quality=study.audit(phase,samples,task,.9 if phase=='P02' else 0.)
        proof['quality_branch_blocked']=not quality['quality_passed']
    if phase=='P10':
        return finalize(study,proof)
    if phase=='P09b' and not study.record('P09a').get('neural_rome_implementation_allowed'):
        raise DependencyBlocked('Accepted real Q1 comparison required before neural ROME implementation/execution')
    suite,selected=study.build(phase)
    if phase=='P09a' and 'Q1-selector' not in suite:
        proof.update(complete=False,quality_branch_blocked=True,q1_actual_comparison_complete=False,
                     neural_rome_implementation_allowed=False,stop='Mandatory Q1 generation/quality gate failed; no fabricated Ridge/CatBoost comparison')
        atomic(directory/'receipt.json',proof)
        raise DependencyBlocked('Mandatory Q1 response-quality gate failed; preserve Q0 and stop before ROME')
    if phase=='P06':
        bag=study.bag('luar');authors=sorted(range(1288),key=lambda a:hashlib.sha256(study.names[a].encode()).hexdigest())[:32]
        sigma=statistical_pooling(bag.means,bag.seconds,bag.counts)['S1']
        for a in authors:
            values=np.asarray(bag.X[bag.rows(a)],np.float64)
            direct=values.std(0) if len(values) else np.zeros(bag.dimension)
            if not np.allclose(direct,sigma[a],atol=1e-6,rtol=0):raise ProtocolViolation('LUAR moment/direct sigma mismatch')
        proof['moment_direct_validation_authors']=authors
    for name,procedure in suite.items():
        remaining(study.study);target=directory/'experiments'/name
        if (target/'fit_receipts.json').exists():
            fits=json.loads((target/'fit_receipts.json').read_text())
            if fits['procedure']!=procedure.identity:raise ProtocolViolation('Resumed experiment method changed')
            prediction=np.load(target/'sealed_predictions.npy')
            verify_predictions(prediction,fits,study.data['y'],study.data['folds'])
        else:nested_outer(procedure,study.data['y'],study.data['folds'],target)
        proof['experiments'][name]={'directory':str(target.relative_to(run)),
            'predictions_sha256':file_hash(target/'sealed_predictions.npy'),'fit_receipts_sha256':file_hash(target/'fit_receipts.json')}
        report=report_experiment(study,phase,name,target)
        proof['experiments'][name]['metrics']=report['metrics']
        atomic(directory/'partial.json',proof)
    if phase in study.quality:proof['quality_review']=study.quality[phase]
    elif phase in ('P08','P09a'):
        generated=json.loads((directory/'generation/complete.json').read_text())
        proof['quality_branch_blocked']=generated['branch_blocked']
        if 'quality' in generated:proof['quality_review']=generated['quality']
        else:proof['quality_gate_failure_artifact']={'file':str((directory/'generation/complete.json').relative_to(run)),
                                                    'sha256':file_hash(directory/'generation/complete.json')}
    proof.update(complete=True,budget=remaining(run.parent),selected_procedure_identity=selected.identity,
                 quality_fallbacks_preserved=True,candidate_evidence_retained=True,
                 external_scores_released=True,descriptive_reports_only=True,external_scores_used_for_selection=False)
    if phase=='P09a':
        proof['q1_actual_comparison_complete']='Q1-selector' in suite
        proof['neural_rome_implementation_allowed']=proof['q1_actual_comparison_complete'] and not proof.get('quality_branch_blocked',False)
    atomic(directory/'receipt.json',proof);return proof


def verify_phase(output,phase):
    output=Path(output).resolve();check_frozen(json.loads((output/'manifest.json').read_text()));remaining(output.parent)
    proof=json.loads((output/'phases'/phase/'receipt.json').read_text());data=validate_dataset()
    if proof['protocol_hash']!=file_hash(SPEC) or proof['folds_sha256']!=array_hash(data['folds']) or proof['mask_sha256']!=array_hash(np.isfinite(data['y'])):
        raise ProtocolViolation('Protocol, masks or folds changed')
    if not proof['complete'] or proof['human_intervention_required'] or proof['human_validation']:
        raise ProtocolViolation('Incomplete or incorrectly labeled scientific evidence')
    prerequisite(output,phase)
    verify_input_quality(output,phase,proof)
    if phase=='P00':
        if proof['original_calibrations_verified']!=5 or not proof['neural_rome_deferred_until_Q1']:
            raise ProtocolViolation('Entry gate incomplete')
        return {'verified':phase,'scope':proof['scope']}
    if phase=='P10':
        directory=output/'phases/P10'
        for key,name in [('final_seal_sha256','seal.json'),('final_predictions_sha256','predictions_test.csv'),('results_sha256','results.json')]:
            if proof[key]!=file_hash(directory/name):raise ProtocolViolation('Final export changed: '+name)
        if proof.get('test_labels_used') or proof.get('test_submission_sent'):
            raise ProtocolViolation('Forbidden test evaluation or submission')
    return scientific_phase(output,phase)


def finalize(study,proof):
    """Seal first, then evaluate once; no ranking feeds any learner afterward."""
    from bigfive.models import metrics
    from bigfive.corpus import TRAITS
    directory=study.directory('P10');phases=ORDER[:ORDER.index('P10')];inventory={}
    for phase in phases:
        receipt=study.record(phase)
        for name,record in receipt.get('experiments',{}).items():
            path=study.run/record['directory']/'sealed_predictions.npy'
            if file_hash(path)!=record['predictions_sha256']:raise ProtocolViolation('Prediction changed before final seal')
            inventory[phase+'/'+name]={'path':str(path),'sha256':record['predictions_sha256']}
    # All choices, including the final selector identity, precede external scores.
    final_procedure=study.build('P09b')[1]
    atomic(directory/'seal.json',{'complete':True,'protocol_hash':file_hash(SPEC),'predictions':inventory,
           'final_procedure_identity':final_procedure.identity,'no_selection_after_release':True})
    # Refit and final prediction precede metric release, so evaluation cannot steer them.
    fit=np.arange(1288);test=np.arange(1288,len(study.names))
    prediction=final_procedure.predict(Targets(fit,study.data['y']),test,20271125)['predictions']
    if prediction.shape!=(323,5) or not np.isfinite(prediction).all() or np.any((prediction<0)|(prediction>100)):
        raise ProtocolViolation('Invalid final test predictions')
    with (directory/'predictions_test.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(TRAITS);writer.writerows(prediction.tolist())
    baseline=np.load(Path(inventory['P01/base']['path']));results={};rng=np.random.default_rng(20261125)
    for name,item in inventory.items():
        values=np.load(item['path']);score=metrics(study.data['y'],values)
        differences=[]
        for _ in range(2000):
            rows=rng.integers(0,len(baseline),len(baseline))
            differences.append(metrics(study.data['y'][rows],values[rows])['RMSE_medio']-metrics(study.data['y'][rows],baseline[rows])['RMSE_medio'])
        results[name]={'metrics':score,'paired_rmse_difference_ci95':np.quantile(differences,[.025,.975]).tolist(),
                       'interpretation':'Nested evaluation of the preregistered procedure; exploratory adaptive research, not a confirmatory best-OOF estimate'}
    atomic(directory/'results.json',results)
    proof.update(complete=True,external_scores_released=True,experiments=study.record('P09b')['experiments'],
                 final_seal_sha256=file_hash(directory/'seal.json'),final_predictions_sha256=file_hash(directory/'predictions_test.csv'),
                 results_sha256=file_hash(directory/'results.json'),test_labels_used=False,test_submission_sent=False)
    atomic(directory/'receipt.json',proof);return proof


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','verify','report-existing','verify-existing','independent','verify-independent'])
    p.add_argument('--phase',choices=ORDER);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.action=='report-existing':result=report_existing(args.output)
    elif args.action=='verify-existing':
        result=json.loads((args.output/'existing_nested_metrics.json').read_text())
        if not result['complete'] or result['external_scores_used_for_selection'] or result['test_labels_used']:raise ProtocolViolation('Invalid descriptive report')
    elif args.action in ('independent','verify-independent'):
        result=independent(args.output,args.phase,verify=args.action.startswith('verify'))
    else:result=(run_phase if args.action=='run' else verify_phase)(args.output,args.phase)
    print(json.dumps({'phase':args.phase,'complete':result.get('complete',True),'scope':result.get('scope','nested_predictive_procedure')},ensure_ascii=False))

if __name__=='__main__':main()
