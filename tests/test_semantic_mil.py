"""CPU-only checks: all posts, masks, gradients, leakage, resume and full report."""

import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch

from bigfive.corpus import TRAITS, assign_folds
from bigfive.mil import (BagStore, SemanticMIL, attention_statistics, author_mse,
                        distribution_similarity, fit_normalizer, microbatches, atomic_numpy)
from bigfive.models import convex_weights, metrics
from bigfive.post_embeddings import INDEX_DTYPE, SPECS, prepare_inputs, atomic_json, fingerprint
from experiments.semantic_mil.analysis import AttentionWriter, attention_stability, stable_panel, validate_embeddings
from experiments.semantic_mil.engine import Trainer, load_protocol, semantic_fold
from experiments.semantic_mil.report import ExistingEnsemble, fusion_and_report, select_fusion


class ToyBags:
    padded=BagStore.padded
    def __init__(self,n=24,test=4,dimension=8):
        rng=np.random.default_rng(108)
        self.dimension=dimension;self.source='fixed-synthetic-posts-v1'
        self.counts=np.asarray(([0,1,3,7,5,11]*(1+(n+test)//6))[:n+test])
        self.counts[n:]=[2,3,4,5][:test]
        self.pointers=np.r_[0,self.counts.cumsum()]
        raw=rng.normal(size=(int(self.counts.sum()),dimension))
        self.X=(raw/np.linalg.norm(raw,axis=1,keepdims=True)).astype(np.float16)
        self.index=np.zeros(len(self.X),dtype=INDEX_DTYPE)
        self.authors=[{'username':f'author_{i}','source_split':'train' if i<n else 'test',
                       'split':'train' if i<n else 'test','source_author_row':i if i<n else i-n,
                       'clean_posts':str(self.counts[i])} for i in range(n+test)]
        self.means=np.zeros((n+test,dimension));self.seconds=np.zeros_like(self.means)
        for a,count in enumerate(self.counts):
            rows=self.rows(a);self.index[rows]['author_index']=a
            self.index['author_index'][rows]=a
            self.index['source_post_id'][rows]=rows+1
            self.index['author_post_index'][rows]=np.arange(count)
            if count:
                self.means[a]=self.X[rows].astype(np.float64).mean(0)
                self.seconds[a]=(self.X[rows].astype(np.float64)**2).mean(0)
        self.y=rng.uniform(0,100,(n,5));self.y[1,0]=0;self.y[2,1]=np.nan

    def rows(self,a):
        return np.arange(self.pointers[a],self.pointers[a+1])


def quick_protocol():
    p=load_protocol()
    p.update(max_epochs=1,patience=1,hidden=3,logical_batch_authors=8,
             post_padding_budget=24,candidates=[{'learning_rate':.003,'weight_decay':.01}],
             ridge_alphas=[.1,1.],bootstrap_repetitions=8,encoders=['toy'],
             unlabeled_stability_panel_authors=2)
    return p


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.data=ToyBags()
        torch.set_num_threads(1)

    def model(self,kind):
        torch.manual_seed(8)
        normalizer=fit_normalizer(self.data,np.arange(18))
        return SemanticMIL(8,kind,normalizer,np.ones(5)*50,hidden=4,dropout=0)

    def test_padding_permutation_empty_and_trait_queries(self):
        for kind in ['mean_mlp','shared','htsa']:
            model=self.model(kind).eval()
            values,mask=self.data.padded(np.array([0,2,5]),'cpu')
            values[~mask]=float('nan')
            prediction,weights=model(values,mask,True)
            self.assertTrue(torch.isfinite(prediction).all())
            torch.testing.assert_close(prediction[0],model.prior)
            self.assertEqual(float(weights[0].sum()),0.)
            torch.testing.assert_close(weights[1:].sum(-1),torch.ones_like(weights[1:].sum(-1)))
            permutation=torch.randperm(values.shape[1])
            other,permuted=model(values[:,permutation],mask[:,permutation],True)
            torch.testing.assert_close(prediction,other)
            torch.testing.assert_close(weights[:,:,permutation],permuted)
            if kind=='htsa':
                self.assertGreater(float((weights[2,0]-weights[2,1]).abs().max()),1e-7)

    def test_identical_heads_and_nearby_capacity_between_nonlinear_controls(self):
        models=[self.model(kind) for kind in ['mean_mlp','shared','htsa']]
        for name in ['w1','b1','w2','b2']:
            torch.testing.assert_close(getattr(models[0],name),getattr(models[1],name),rtol=0,atol=0)
            torch.testing.assert_close(getattr(models[0],name),getattr(models[2],name),rtol=0,atol=0)
        base=sum(p.numel() for p in models[0].parameters())
        self.assertEqual(sum(p.numel() for p in models[1].parameters())-base,8)
        self.assertEqual(sum(p.numel() for p in models[2].parameters())-base,40)

    def test_normalization_ignores_heldout_and_test_moments(self):
        fit=np.arange(12);a=fit_normalizer(self.data,fit)
        self.data.means[12:]=1e8;self.data.seconds[12:]=1e20
        b=fit_normalizer(self.data,fit)
        np.testing.assert_array_equal(a['center'],b['center']);np.testing.assert_array_equal(a['scale'],b['scale'])

    def test_author_masked_loss_includes_zero_and_ignores_missing(self):
        prediction=torch.tensor([[10.,20.,30.,40.,50.],[1,2,3,4,5]],requires_grad=True)
        target=torch.tensor([[0.,float('nan'),30,40,50],[float('nan')]*5])
        loss,valid=author_mse(prediction,target)
        self.assertAlmostEqual(float(loss[0]),.0025)
        self.assertEqual(valid.tolist(),[True,False])
        loss.sum().backward()
        self.assertEqual(float(prediction.grad[0,1]),0.)
        self.assertGreater(float(prediction.grad[0,0]),0.)
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_logical_batch_gradient_is_independent_of_padding_budget(self):
        authors=np.array([0,1,2,3,4,5])
        first=self.model('htsa');second=copy.deepcopy(first)
        for model,budget in [(first,10000),(second,8)]:
            for rows in microbatches(authors,self.data.counts,budget):
                X,mask=self.data.padded(rows,'cpu')
                losses,observed=author_mse(model(X,mask,empty_prior=False),torch.tensor(self.data.y[rows],dtype=torch.float32))
                (losses[observed].sum()/len(authors)).backward()
        for a,b in zip(first.parameters(),second.parameters()):
            torch.testing.assert_close(a.grad,b.grad,atol=1e-7,rtol=2e-5)
        batches=list(microbatches(authors,self.data.counts,2))
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)),authors)
        self.assertIn(5,np.concatenate(batches))  # 11-post bag exceeds budget, remains intact.

    def test_uniform_and_concentrated_attention_diagnostics(self):
        stats,pairs=attention_statistics(np.ones((20,5))/20)
        self.assertAlmostEqual(stats[0]['normalized_entropy'],1.)
        self.assertAlmostEqual(stats[0]['effective_posts'],20.)
        self.assertTrue(stats[0]['near_uniform']);self.assertAlmostEqual(pairs[0]['js_divergence'],0.)
        peaked=np.zeros((20,1));peaked[0]=1
        sharp,_=attention_statistics(peaked)
        self.assertTrue(sharp[0]['over_concentrated']);self.assertEqual(sharp[0]['effective_posts'],1.)
        other=peaked[::-1,0]
        self.assertAlmostEqual(distribution_similarity(peaked[:,0],other)['js_divergence'],1.)

    def test_epoch_checkpoint_resume_restores_rng_and_optimizer(self):
        protocol=quick_protocol();protocol.update(max_epochs=3,dropout=.2)
        fit=np.arange(18);candidate=protocol['candidates'][0]
        trainer=Trainer(self.data,self.data.y,self.root / 'resume',protocol,'cpu')
        def interrupt(**fields):
            if fields.get('epoch')==1:raise RuntimeError('simulated interruption')
        trainer.progress=interrupt
        with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
            trainer.fit('htsa',candidate,fit,42,epochs=3)
        trainer.progress=None
        resumed=trainer.fit('htsa',candidate,fit,42,epochs=3)
        clean=Trainer(self.data,self.data.y,self.root / 'clean',protocol,'cpu').fit('htsa',candidate,fit,42,epochs=3)
        for name in resumed['state']:
            torch.testing.assert_close(resumed['state'][name],clean['state'][name],rtol=0,atol=0)

    def test_outer_labels_cannot_change_epochs_candidates_predictions_or_fusion(self):
        protocol=quick_protocol();fit=np.arange(18);valid=np.arange(18,24)
        a=Trainer(self.data,self.data.y,self.root / 'a',protocol,'cpu')
        changed=self.data.y.copy();changed[valid]=100-changed[valid]
        b=Trainer(self.data,changed,self.root / 'b',protocol,'cpu')
        first=semantic_fold(a,'shared',fit,valid,31,self.root / 'fold_a')
        second=semantic_fold(b,'shared',fit,valid,31,self.root / 'fold_b')
        self.assertEqual(first['selected_epochs'],second['selected_epochs'])
        self.assertEqual(first['selected_candidate'],second['selected_candidate'])
        np.testing.assert_array_equal(first['calibration'],second['calibration'])
        np.testing.assert_array_equal(first['predictions'],second['predictions'])
        base_cal=np.broadcast_to(np.nanmean(self.data.y[fit],axis=0),(len(fit),5))
        base_pred=np.broadcast_to(np.nanmean(self.data.y[fit],axis=0),(len(valid),5))
        f1=select_fusion(self.data.y[fit],base_cal,base_pred,{'model':first})
        f2=select_fusion(changed[fit],base_cal,base_pred,{'model':second})
        np.testing.assert_array_equal(f1['selected_prediction'],f2['selected_prediction'])

    def test_end_to_end_four_architectures_five_folds_fusion_and_report(self):
        protocol=quick_protocol();bags=self.data;ntrain=len(bags.y);folds=assign_folds(ntrain)
        data={'y':bags.y,'folds':folds,'train':bags.authors[:ntrain],
              'test':bags.authors[ntrain:],'authors':bags.authors}
        self._text_inputs(bags)
        self._baseline(data,protocol)
        output=self.root / 'results';output.mkdir()
        for kind in protocol['architectures']:
            entry=output / f'toy__{kind}';entry.mkdir()
            trainer=Trainer(bags,bags.y,entry,protocol,'cpu')
            oof=np.empty_like(bags.y);second=np.empty_like(oof);records=[]
            anchors=stable_panel(bags,ntrain,2)
            for fold in [0,1,2,3,4,'final']:
                fit=np.arange(ntrain) if fold=='final' else np.flatnonzero(folds!=fold)
                valid=np.arange(ntrain,len(bags.counts)) if fold=='final' else np.flatnonzero(folds==fold)
                seed=protocol['seed']+10000 if fold=='final' else protocol['seed']+fold+1
                def factory(rep,valid,panel):return AttentionWriter(bags,entry / f'attention_seed{rep}',fold,kind,valid,panel)
                r=semantic_fold(trainer,kind,fit,valid,seed,entry / f'fold_{fold}',
                                attention_factory=factory,anchors=anchors if kind in ('shared','htsa') else ())
                records.append(r)
                if fold!='final':
                    oof[valid]=r['predictions']
                    if kind!='mean_ridge':second[valid]=r['replica_predictions']
                else:
                    atomic_numpy(entry / 'pred_test.npy',r['predictions'])
            atomic_numpy(entry / 'pred_oof.npy',oof)
            if kind!='mean_ridge':atomic_numpy(entry / 'pred_oof_seed2.npy',second)
            summary={key:sum(r[key] for r in records) for key in ['training_seconds','inference_seconds']}
            summary.update({key:max(r[key] for r in records) for key in ['peak_ram_bytes','peak_vram_reserved_bytes','trainable_parameters']})
            atomic_json(entry / 'summary.json',summary)
            if kind in ('shared','htsa'):attention_stability(bags,entry,ntrain)
        baseline=ExistingEnsemble(self.root,data,protocol)
        fusion_and_report(self.root,output,data,protocol,baseline)
        self.assertTrue(json.loads((output / 'complete.json').read_text())['complete'])
        selected=np.load(output / 'fusion/selector_pred_oof.npy')
        self.assertEqual(selected.shape,bags.y.shape);self.assertTrue(np.isfinite(selected).all())
        self.assertTrue((output / 'REPORT.md').is_file());self.assertTrue((output / 'attention_examples.csv').is_file())
        for kind in ['shared','htsa']:
            self.assertTrue(np.isfinite(np.load(output / f'toy__{kind}/attention_seed0/weights.npy')).all())

    def test_embedding_gate_checks_coverage_values_and_independent_post_identity(self):
        bags=self.data;self._text_inputs(bags)
        root=self.root / 'data/features_v3/post_embeddings'
        rows=[{'username':a['username'],'split':a['split'],'clean_posts':int(bags.counts[i])} for i,a in enumerate(bags.authors)]
        pd.DataFrame(rows).to_csv(self.root / 'data/processed_v3/authors_summary.csv',index=False)
        atomic_json(self.root / 'data/processed_v3/manifest.json',{'complete':True,'output_hashes':{
            'posts_clean.csv':fingerprint(self.root / 'data/processed_v3/posts_clean.csv')['sha256']}})
        source=fingerprint(root / 'inputs/manifest.json')['sha256']
        for name,spec in SPECS.items():
            folder=root / name;folder.mkdir()
            X=np.zeros((len(bags.X),spec['dimension']),dtype=np.float16);X[:,:8]=bags.X
            np.save(folder / 'embeddings.npy',X)
            np.save(folder / 'done.npy',np.ones(len(X),dtype=bool))
            np.save(folder / 'raw_token_lengths.npy',np.ones(len(X),dtype=np.uint32)*12)
            atomic_json(folder / 'manifest.json',{'complete':True,'completed_posts':len(X),
                'signature':{'model':spec,'inputs_manifest_sha256':source}})
        proof=validate_embeddings(self.root,root,bags.authors,self.root / 'proof.json')
        self.assertTrue(proof['all_post_ids_and_bodies_verified'])
        X=np.load(root / 'mpnet/embeddings.npy',mmap_mode='r+');X[0,0]=np.nan;X.flush()
        with self.assertRaisesRegex(ValueError,'Nonfinite embeddings'):
            validate_embeddings(self.root,root,bags.authors,self.root / 'invalid.json')
        # A forged cache digest cannot conceal a wrong row-to-post identifier.
        index=np.load(root / 'inputs/post_index.npy',mmap_mode='r+');index[0]['source_post_id']=999;index.flush()
        manifest=json.loads((root / 'inputs/manifest.json').read_text())
        manifest['files']['post_index.npy']['sha256']=fingerprint(root / 'inputs/post_index.npy')['sha256']
        atomic_json(root / 'inputs/manifest.json',manifest)
        with self.assertRaisesRegex(ValueError,'Post identity/order mismatch'):
            validate_embeddings(self.root,root,bags.authors,self.root / 'forged.json')

    def _text_inputs(self,bags):
        data=self.root / 'data';(data / 'processed_v3').mkdir(parents=True)
        for split in ['train','test']:
            with (data / f'authors_{split}.csv').open('w',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['username',*TRAITS])
                for i,a in enumerate(bags.authors):
                    if a['split']!=split:continue
                    labels=['']*5 if split=='test' else ['' if np.isnan(v) else v for v in bags.y[i]]
                    writer.writerow([a['username'],*labels])
        with (data / 'processed_v3/posts_clean.csv').open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['source_post_id','username','body'])
            for i,row in enumerate(bags.index):writer.writerow([i+1,bags.authors[row['author_index']]['username'],f'Post {i}, exactly.\nCafé'])
        atomic_json(data / 'processed_v3/summary.json',{'clean_posts':len(bags.X),'by_split':{
            split:{'clean_posts':int(sum(bags.counts[i] for i,a in enumerate(bags.authors) if a['split']==split))} for split in ['train','test']}})
        prepare_inputs(self.root,data / 'features_v3/post_embeddings')

    def _baseline(self,data,protocol):
        y,folds=data['y'],data['folds'];n=len(y)
        path=self.root / 'experiments/results/v3'
        names=['tfidf_words_chars_ridge','estilo_all85_catboost','estilo_selected_nested','late_fusion_tfidf_estilo']
        oof=np.empty_like(y)
        for fold in range(5):oof[folds==fold]=np.nanmean(y[folds!=fold],axis=0)
        test=np.broadcast_to(np.nanmean(y,axis=0),(len(data['test']),5)).copy()
        for name in names:
            folder=path / name;folder.mkdir(parents=True)
            atomic_json(folder / 'metadata.json',{'protocol':{'fold_hash':hashlib.sha256(folds.tobytes()).hexdigest()}})
            np.save(folder / 'pred_oof.npy',oof);np.save(folder / 'pred_test.npy',test)
        for fold in [0,1,2,3,4,'final']:
            fit=np.arange(n) if fold=='final' else np.flatnonzero(folds!=fold)
            seed=protocol['seed']+10000 if fold=='final' else protocol['seed']+fold+1
            cal=np.empty((len(fit),2,5));assignment=np.zeros(len(fit),dtype=int)
            for meta,(inside,heldout) in enumerate(KFold(3,shuffle=True,random_state=seed).split(fit)):
                cal[heldout]=np.nanmean(y[fit[inside]],axis=0);assignment[heldout]=meta
            joblib.dump({'signature':{'training_labels_sha256':hashlib.sha256(y[fit].tobytes()).hexdigest(),
                                     'fold':fold,'fusion':'late_fusion_tfidf_estilo'},
                         'predictions':cal,'meta_folds':assignment},
                        path / 'late_fusion_tfidf_estilo' / f'calibration_{fold}.joblib')


if __name__=='__main__':unittest.main()
