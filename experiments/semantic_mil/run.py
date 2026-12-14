"""Autonomous wait -> validate -> smoke -> sequential nested suite -> report."""

import argparse
import csv
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for variable in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[variable]='4'

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT=ROOT / 'experiments/results/semantic_mil_v1'
EMBEDDINGS=ROOT / 'data/features_v3/post_embeddings'


def alive(pid):
    try:
        value=Path(f'/proc/{pid}/stat').read_text()
        return value[value.rfind(')')+2:].split()[0] != 'Z'
    except (OSError,ValueError):
        return False


def process_start(pid):
    try:
        value=Path(f'/proc/{pid}/stat').read_text()
        return value[value.rfind(')')+2:].split()[19]
    except (OSError,ValueError):
        return None


def extraction_active(pid):
    if not alive(pid):return False
    try:
        command=Path(f'/proc/{pid}/cmdline').read_bytes()
        return b'bigfive.post_embeddings' in command or b'extract_post_embeddings' in command
    except OSError:
        return False


def state(output, phase, **fields):
    from bigfive.post_embeddings import atomic_json
    path=Path(output) / 'state.json'
    previous=json.loads(path.read_text()) if path.exists() else {}
    previous.update(phase=phase,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                    supervisor_pid=os.getpid(),**fields)
    atomic_json(path,previous)
    print(json.dumps(previous,ensure_ascii=False),flush=True)


def initialize(output):
    from bigfive.post_embeddings import atomic_json, fingerprint
    from experiments.semantic_mil.engine import code_signature, load_protocol, dataset
    from experiments.semantic_mil.report import ExistingEnsemble
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    packages=['numpy','scipy','pandas','torch','scikit-learn','joblib','threadpoolctl']
    protocol=load_protocol()
    reference=ExistingEnsemble(ROOT,dataset(ROOT),protocol)
    signature={'code':code_signature(),'protocol':protocol,
               'dependencies':{p:version(p) for p in packages},
               'inputs_manifest':fingerprint(EMBEDDINGS / 'inputs/manifest.json'),
               'existing_branch_fingerprints':reference.fingerprints,
               'test_labels_for_selection':False,'encoders_reexecuted':False}
    path=output / 'run_manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != signature:
            raise ValueError('Run code/protocol/dependencies changed: choose a new output directory')
    else:
        atomic_json(path,signature)
    return signature


def cpu_tests(output):
    environment=dict(os.environ);environment['CUDA_VISIBLE_DEVICES']=''
    with (Path(output) / 'smoke_cpu.log').open('a') as log:
        subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_semantic_mil.py','-v'],
                       cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)


def gpu_smoke(output):
    import numpy as np
    import torch
    from bigfive.mil import SemanticMIL, author_mse
    from bigfive.post_embeddings import atomic_json
    from experiments.semantic_mil.engine import configure
    configure('cuda',20261125)
    values=torch.randn(3,11,64,device='cuda')
    mask=torch.arange(11,device='cuda')[None]<torch.tensor([0,3,11],device='cuda')[:,None]
    normalizer={'center':np.zeros(64,dtype=np.float32),'scale':np.ones(64,dtype=np.float32)}
    y=torch.tensor([[0.,20,30,40,float('nan')],[40,50,60,70,80],[90,30,40,50,60]],device='cuda')
    for kind in ['mean_mlp','shared','htsa']:
        model=SemanticMIL(64,kind,normalizer,np.ones(5)*50,hidden=16).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        for _ in range(2):
            optimizer.zero_grad()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                prediction=model(values,mask,empty_prior=False)
                loss=author_mse(prediction.float(),y)[0].mean()
            loss.backward()
            if not torch.isfinite(loss) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError('GPU smoke test failed')
            optimizer.step()
        model.eval()
        with torch.no_grad():
            result=model(values,mask)
            torch.testing.assert_close(result[0],model.prior)
        del model,optimizer
    torch.cuda.empty_cache()
    atomic_json(Path(output) / 'smoke_gpu.json',{'complete':True,'gpu':torch.cuda.get_device_name(0),
                                               'vram_bytes':torch.cuda.get_device_properties(0).total_memory,
                                               'architectures':['mean_mlp','shared','htsa'],'encoder_inference':False})


def worker(output):
    import numpy as np
    import pandas as pd
    import torch
    from bigfive.mil import BagStore, atomic_numpy
    from bigfive.models import metrics
    from bigfive.post_embeddings import atomic_json
    from experiments.semantic_mil.analysis import (AttentionWriter,atomic_csv,attention_stability,stable_panel)
    from experiments.semantic_mil.engine import Trainer,dataset,load_protocol,semantic_fold
    from experiments.semantic_mil.report import ExistingEnsemble,fusion_and_report
    output=Path(output);initialize(output)
    worker_lock=(output / '.worker.lock').open('a')
    try:fcntl.flock(worker_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another semantic worker is active') from None
    data=dataset(ROOT);protocol=load_protocol();baseline=ExistingEnsemble(ROOT,data,protocol)
    progress={}
    def update(**fields):
        progress.update(fields,timestamp=time.time(),pid=os.getpid())
        atomic_json(output / 'worker_progress.json',progress)
    for encoder in protocol['encoders']:
        update(encoder=encoder,stage='load_memmap')
        bags=BagStore(EMBEDDINGS,encoder,output / 'author_moments' / encoder)
        if [a['username'] for a in bags.authors] != [a['username'] for a in data['authors']]:
            raise ValueError('Bag author order differs from evaluation')
        ntrain=len(data['y']);anchors=stable_panel(bags,ntrain,protocol['unlabeled_stability_panel_authors'])
        for kind in protocol['architectures']:
            name=f'{encoder}__{kind}';entry=output / name;entry.mkdir(exist_ok=True)
            update(architecture=kind,combination=name,stage='combination_start')
            if (entry / 'complete.json').exists():
                if json.loads((entry / 'complete.json').read_text()).get('complete'):
                    print(f'Skipping completed {name}',flush=True);continue
            trainer=Trainer(bags,data['y'],entry,protocol,'cuda',update)
            oof=np.empty_like(data['y']);replica=np.empty_like(oof)
            records=[];fold_tables=[]
            for fold in [0,1,2,3,4,'final']:
                update(fold=fold,stage='fold_start')
                fit=np.arange(ntrain) if fold=='final' else np.flatnonzero(data['folds']!=fold)
                valid=np.arange(ntrain,len(data['authors'])) if fold=='final' else np.flatnonzero(data['folds']==fold)
                seed=protocol['seed']+10000 if fold=='final' else protocol['seed']+fold+1
                def factory(rep,valid_rows,panel):
                    return AttentionWriter(bags,entry / f'attention_seed{rep}',fold,kind,valid_rows,panel)
                record=semantic_fold(trainer,kind,fit,valid,seed,entry / f'fold_{fold}',
                                     attention_factory=factory,anchors=anchors if kind in ('shared','htsa') else ())
                records.append(record)
                if fold=='final':
                    test=record['predictions'];test_replica=record['replica_predictions']
                else:
                    oof[valid]=record['predictions']
                    if record['replica_predictions'] is not None: replica[valid]=record['replica_predictions']
                    m=metrics(data['y'][valid],record['predictions'])
                    fold_tables.append({'fold':fold,'RMSE_global':m['RMSE_global'],'RMSE_medio':m['RMSE_medio'],
                                        **m['por_rasgo'],'selected_candidate':str(record['selected_candidate']),
                                        'selected_epochs':record['selected_epochs'],'training_seconds':record['training_seconds'],
                                        'inference_seconds':record['inference_seconds'],
                                        'peak_ram_bytes':record['peak_ram_bytes'],
                                        'peak_vram_reserved_bytes':record['peak_vram_reserved_bytes']})
                    expected=np.broadcast_to(np.nanmean(data['y'][fit],axis=0),oof[valid][bags.counts[valid]==0].shape)
                    np.testing.assert_allclose(oof[valid][bags.counts[valid]==0],expected,atol=1e-10,rtol=0)
            atomic_numpy(entry / 'pred_oof.npy',oof);atomic_numpy(entry / 'pred_test.npy',test)
            if kind!='mean_ridge':
                atomic_numpy(entry / 'pred_oof_seed2.npy',replica);atomic_numpy(entry / 'pred_test_seed2.npy',test_replica)
            for label,values,authors in [('oof',oof,data['train']),('test',test,data['test'])]:
                frame=pd.DataFrame(values,columns=['agreeableness','openness','conscientiousness','extraversion','neuroticism'])
                frame.insert(0,'username',[a['username'] for a in authors])
                if label=='oof':frame.insert(1,'fold',data['folds'])
                atomic_csv(entry / f'pred_{label}.csv',frame)
            atomic_csv(entry / 'by_fold.csv',pd.DataFrame(fold_tables))
            summary={'modelo':name,**metrics(data['y'],oof),
                     'training_seconds':sum(r['training_seconds'] for r in records),
                     'inference_seconds':sum(r['inference_seconds'] for r in records),
                     'peak_ram_bytes':max(r['peak_ram_bytes'] for r in records),
                     'peak_vram_reserved_bytes':max(r['peak_vram_reserved_bytes'] for r in records),
                     'trainable_parameters':records[0]['trainable_parameters'],'authors':ntrain,
                     'observed_labels':int(np.isfinite(data['y']).sum()),'all_posts_used':True,
                     'replicate_seed_selected_by_external_score':False}
            atomic_json(entry / 'summary.json',summary)
            if kind in ('shared','htsa'):
                update(stage='attention_stability')
                attention_stability(bags,entry,ntrain)
            atomic_json(entry / 'complete.json',{'complete':True,'combination':name,'folds':5,
                                               'full_train_refit':True,'test_labels_used':False})
            print(f'COMPLETE {name} RMSE mean {summary["RMSE_medio"]:.5f}',flush=True)
        del bags
    update(stage='fusion_and_report')
    fusion_and_report(ROOT,output,data,protocol,baseline)
    update(stage='complete',completed_combinations=16)


def supervisor(output):
    from bigfive.post_embeddings import atomic_json,SPECS
    from experiments.semantic_mil.analysis import validate_embeddings
    from experiments.semantic_mil.engine import dataset
    output=Path(output);initialize(output)
    with (output / '.supervisor.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('A supervisor already owns this run') from None
        if (output / 'complete.json').exists():
            state(output,'COMPLETE',report=str(output / 'REPORT.md'));return
        original_pid=int((EMBEDDINGS / 'extraction.pid').read_text().strip())
        while True:
            progress={};complete=True
            for name in SPECS:
                p=EMBEDDINGS / name / 'manifest.json'
                m=json.loads(p.read_text()) if p.exists() else {}
                progress[name]={'complete':m.get('complete',False),'posts':m.get('completed_posts',0)}
                complete &= bool(m.get('complete',False))
            # Read-only: never send signals to or restart the extraction.
            latest_pid=int((EMBEDDINGS / 'extraction.pid').read_text().strip())
            running=extraction_active(latest_pid)
            if complete and not running:break
            if not complete and not running:
                state(output,'BLOCKED_EMBEDDINGS_FAILED',extraction_pid=latest_pid,embedding_progress=progress,
                      gpu_training_started=False,
                      reason='Extraction ended with incomplete caches; training was NOT started')
            else:
                state(output,'WAITING_FOR_EMBEDDINGS',extraction_pid=latest_pid,embedding_progress=progress,
                      gpu_training_started=False)
            time.sleep(30)
        state(output,'VERIFYING_EMBEDDINGS',gpu_training_started=False)
        data=dataset(ROOT)
        try:
            validate_embeddings(ROOT,EMBEDDINGS,data['authors'],output / 'embedding_verification.json')
        except Exception as error:
            atomic_json(output / 'embedding_validation_error.json',{'error':repr(error),'traceback':traceback.format_exc()})
            while True:
                state(output,'BLOCKED_INVALID_EMBEDDINGS',gpu_training_started=False,reason=repr(error))
                time.sleep(30)
        state(output,'CPU_SMOKE_TESTS',gpu_training_started=False)
        cpu_tests(output)
        state(output,'GPU_SMOKE_TESTS',gpu_training_started=True)
        with (output / 'smoke_gpu.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','experiments.semantic_mil.run','--gpu-smoke','--output',str(output)],
                           cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        retries=0
        while retries<3:
            frozen=initialize(output)
            with (output / 'training.log').open('a',buffering=1) as log:
                child=subprocess.Popen([sys.executable,'-u','-m','experiments.semantic_mil.run',
                                        '--worker','--output',str(output)],cwd=ROOT,
                                       stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                       start_new_session=True)
                while child.poll() is None:
                    completed=sum((output / f'{e}__{a}/complete.json').exists()
                                  for e in frozen['protocol']['encoders']
                                  for a in frozen['protocol']['architectures'])
                    state(output,'TRAINING',worker_pid=child.pid,restart_attempt=retries,
                          completed_combinations=completed,total_combinations=16)
                    time.sleep(30)
            if child.returncode==0 and (output / 'complete.json').exists():
                state(output,'COMPLETE',completed_combinations=16,worker_pid=None,report=str(output / 'REPORT.md'))
                return
            retries+=1
            state(output,'WORKER_RETRY',last_exit_code=child.returncode,restart_attempt=retries,
                  recovery='Resume atomic fold/fit/epoch checkpoints; finished combinations skipped')
            time.sleep(30)
        raise RuntimeError('Worker failed three times; checkpoints retained. See training.log')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--gpu-smoke',action='store_true')
    parser.add_argument('--status',action='store_true')
    args=parser.parse_args()
    if args.status:
        for name in ['state.json','worker_progress.json','complete.json']:
            path=args.output / name
            if path.exists():print(name,path.read_text())
        return
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.worker and not args.gpu_smoke:
        (args.output / 'supervisor.pid').write_text(str(os.getpid())+'\n')
    try:
        if args.gpu_smoke:gpu_smoke(args.output)
        elif args.worker:worker(args.output)
        else:supervisor(args.output)
    except BaseException as error:
        from bigfive.post_embeddings import atomic_json
        atomic_json(args.output / ('worker_error.json' if args.worker else 'supervisor_error.json'),
                    {'error':repr(error),'traceback':traceback.format_exc(),'pid':os.getpid()})
        if not args.worker:state(args.output,'FAILED',reason=repr(error))
        raise


if __name__=='__main__':main()
