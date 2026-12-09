"""Prespecified suite and parallel orchestration, separate from numerical fits."""

import argparse
from pathlib import Path

import joblib

from baselines import estilo_v3 as engine

# A fixed 85-column CatBoost control makes comparisons to fixed 19/66/76/57
# fusions depend only on the feature group, even if the original selector
# chooses a different family in some internal calibration split.
FIXED85 = 'late_fusion_tfidf_catboost85'
engine.GROUP_FUSIONS[FIXED85] = 'estilo_all85_catboost'
MODELS = [*engine.MODELS, FIXED85]
SHAP_MODELS = [name for name,spec in engine.SPECS.items() if spec['algorithm']=='catboost']


def train_one(name,root):
    ctx=engine.context(root)
    if name in ['media',*engine.TFIDF_MODELS]: return engine.run_baseline(ctx,name)
    return engine.run_single(ctx,name)


def prime_one(outer,meta,root):
    engine.GROUP_FUSIONS[FIXED85] = 'estilo_all85_catboost'
    return engine.prime_meta(engine.context(root),outer,meta)


def fuse_one(name,root):
    # Loky/cloudpickle can reconstruct this function from __main__ without
    # rerunning this module's registration side effect in the new process.
    engine.GROUP_FUSIONS[FIXED85] = 'estilo_all85_catboost'
    assert name == engine.FUSION or name in engine.GROUP_FUSIONS
    ctx = engine.context(root)
    metadata = engine.directory(ctx,name) / 'metadata.json'
    if metadata.exists():
        import json
        record = json.loads(metadata.read_text())
        if record['config']['fixed_group'] != engine.GROUP_FUSIONS.get(name):
            raise ValueError(f'Existing fusion uses a different family-selection protocol: {name}')
    return engine.run_fusion(ctx,name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['baselines','models','prime','fusion','all'],default='all')
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args(); root=Path(__file__).resolve().parents[1]
    if args.phase in ['baselines','all']:
        ctx=engine.context(root)
        for name in ['media',*engine.TFIDF_MODELS]: engine.run_baseline(ctx,name)
    if args.phase in ['models','all']:
        joblib.Parallel(n_jobs=args.jobs,backend='loky')(
            joblib.delayed(train_one)(name,root) for name in engine.SPECS)
    if args.phase in ['prime','all']:
        joblib.Parallel(n_jobs=args.jobs,backend='loky')(
            joblib.delayed(prime_one)(outer,meta,root) for outer in [0,1,2,3,4,'final'] for meta in range(3))
    if args.phase in ['fusion','all']:
        engine.run_selector(engine.context(root))
        joblib.Parallel(n_jobs=args.jobs,backend='loky')(
            joblib.delayed(fuse_one)(name,root) for name in [engine.FUSION,*engine.GROUP_FUSIONS])


if __name__=='__main__': main()
