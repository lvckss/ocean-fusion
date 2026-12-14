"""One-off exact compatible cache reuse into the live original P03 consumer."""
import json,time
from pathlib import Path
import joblib
import numpy as np
from experiments.autonomy.run import atomic
from experiments.research.jobs.kernels_zero_mbti import build,quality_dependency
from experiments.research.jobs.verify_fusion import NoNewFits
from experiments.research.pipeline import Study
from experiments.research.methods import kernel_methods,tabular,ridge_candidates
from experiments.research.composition import JointFusion
from experiments.research.protocol import ROOT,Budget,file_hash

s=ROOT/'experiments/results/research_bigfive_v1';source=s/'matched_kernel_zero_mbti_v8'
proof=json.loads((source/'kernels_zero_mbti.json').read_text())
accepted=json.loads((source/'state.json').read_text())['done']['matched-kernel-late-zero-mbti']
assert accepted['evidence_sha256']==file_hash(source/'kernels_zero_mbti.json')
with Budget(s,phase='P03').measured('cpu'):
 study=Study(source);study.current='P03'
 private=s/'numerical_kernels_zero_mbti_v8';src,late,policy=build(study,private,NoNewFits())
 assert proof['input_quality_dependency']==quality_dependency(s) and policy==proof['input_policy']
 raw=study.corpus_blocks('C0');blocks={n:raw[n] for n in ('words','chars','style')};blocks['mbti']=np.zeros_like(raw['M4'])
 empty=raw['post_counts']==0
 target=study.cache/'P03'
 current=kernel_methods(blocks,target,empty,NoNewFits())
 current_late={n:tabular(blocks,ridge_candidates(n,[n]),target/'late'/n,empty,NoNewFits()) for n in blocks}
 joint=JointFusion(current_late,target/'late/joint',allow_base=False)
 pairs=[]
 for name,p in current.items():
  assert p.identity==src[name].identity
  pairs.append((src[name].cache,p.cache,p.identity))
 for name,p in current_late.items():
  assert p.identity==late[name].identity
  pairs.append((late[name].cache,p.cache,p.identity))
 assert joint.identity==src['F0-global'].joint.identity==src['F0-trait'].joint.identity
 pairs.append((src['F0-global'].joint.cache,joint.cache,joint.identity))
 links=[];existing=0
 def share(path,destination,kind,identity):
  global existing
  target=destination/path.name
  if target.exists() or target.is_symlink():existing+=1;return
  resolved=path.resolve();payload=joblib.load(resolved)
  assert payload['signature']==path.stem
  try:target.symlink_to(resolved)
  except FileExistsError:existing+=1;return
  links.append(dict(source=str(resolved),target=str(target),source_sha256=file_hash(resolved),
      cache_kind=kind,exact_procedure_identity=identity))
 for origin,destination,identity in pairs:
  destination.mkdir(parents=True,exist_ok=True)
  for path in sorted(origin.glob('*.joblib')):share(path,destination,'complete_or_fixed_procedure',identity)
 for kind in ('blocks','grids'):
  destination=s/'kernel_cache_v4'/kind;destination.mkdir(exist_ok=True,parents=True)
  for path in sorted((private/'kernels'/kind).glob('*.joblib')):share(path,destination,'exact_original_'+kind,None)
 record=dict(created=time.time(),native_source_receipt_sha256=file_hash(source/'kernels_zero_mbti.json'),
     original_input_quality_policy=policy,actual_full_procedure_identities_equal=len(pairs),
     new_links=len(links),existing_files_never_overwritten=existing,
     new_regressor_fits=0,source_or_protocol_changed=False,alpha_geometry_fit_valid_seed_features_y_mask_keys_unchanged=True,
     no_observation_timeout_restart=True,links=links)
 atomic(Path(__file__).parent/'actual_core_cache_reuse.json',record)
 print(json.dumps({k:v for k,v in record.items() if k!='links'}))
