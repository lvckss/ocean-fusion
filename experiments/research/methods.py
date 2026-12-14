"""Finite preregistered method builders; no job loop and no outer-score selection."""
import itertools
import json
from pathlib import Path

import numpy as np

from experiments.research.protocol import ROOT,SPEC,ProtocolViolation
from experiments.research.tabular import Candidate,TabularProcedure,StackProcedure
from experiments.research.native import FeatureBags,SemanticProcedure,source_identity


def tabular(blocks,candidates,cache,empty=None,budget=None):
    return TabularProcedure(blocks,candidates,cache,budget,empty,source=source_identity())


def ridge_candidates(name,blocks,alphas=None):
    alphas=alphas or json.loads(SPEC.read_text())['grids']['ridge_alphas']
    return [Candidate(f'{name}-ridge-{alpha}',tuple(blocks),alpha=alpha) for alpha in alphas]


def mbti_methods(blocks,cache,empty,budget=None):
    required={f'M{i}' for i in range(1,7)}
    if not required<=set(blocks):raise ProtocolViolation('Incomplete fixed MBTI representations')
    return {name:tabular(blocks,ridge_candidates(name,[name]),Path(cache)/name,empty,budget) for name in sorted(required)}


def kernel_methods(blocks,cache,empty,budget=None):
    grids=json.loads(SPEC.read_text())['grids'];required=('words','chars','style','mbti')
    if not set(required)<=set(blocks):raise ProtocolViolation('Kernel comparison needs the same four blocks')
    linear=[];rbf=[]
    for ws,wm,alpha in itertools.product(grids['kernel_style_weights'],grids['kernel_mbti_weights'],grids['kernel_alphas']):
        weights=((1-ws-wm)/2,(1-ws-wm)/2,ws,wm)
        linear.append(Candidate(f'F1-{ws}-{wm}-{alpha}',required,algorithm='kernel',alpha=alpha,weights=weights))
        for gamma in grids['kernel_rbf_gamma']:
            rbf.append(Candidate(f'F2-{ws}-{wm}-{alpha}-{gamma}',required,algorithm='kernel',alpha=alpha,
                                 weights=weights,style_rbf_gamma=gamma))
    if len(linear)!=36 or len(rbf)!=72:raise ProtocolViolation('Kernel candidate grid changed')
    return {'F1':tabular(blocks,linear,Path(cache)/'F1',empty,budget),
            'F2':tabular(blocks,rbf,Path(cache)/'F2',empty,budget),
            'F1-F2-selector':tabular(blocks,linear+rbf,Path(cache)/'selector',empty,budget)}


def autodescription_methods(blocks,cache,empty,budget=None):
    grids=json.loads(SPEC.read_text())['grids']
    methods={}
    for name in ('autodesc_counts','autodesc_presence','autodesc_rates','volume'):
        if name not in blocks:raise ProtocolViolation('Missing autodescription/volume control')
        candidates=ridge_candidates(name,[name])
        for j,c in enumerate(grids['catboost']):
            candidates.append(Candidate(f'{name}-catboost-{j}',(name,),algorithm='catboost',catboost=tuple(sorted(c.items()))))
        methods[name]=tabular(blocks,candidates,Path(cache)/name,empty,budget)
    if 'style' in blocks:
        methods['style_hist']=tabular(blocks,[Candidate('style-hist-fixed',('style',),algorithm='hist')],Path(cache)/'style_hist',empty,budget)
    return methods


def auxiliary_mbti_methods(blocks,cache,empty,budget=None,*,source_quality_allowed):
    """Never train on auxiliary targets from a quality-excluded extractor."""
    if type(source_quality_allowed) is not bool:
        raise ProtocolViolation('Explicit source-quality decision required for MBTI auxiliary targets')
    if not source_quality_allowed:return {}
    from experiments.research.features import mbti_axes
    from experiments.research.auxiliary import AuxiliaryMBTI
    axes=mbti_axes(blocks['self_type_counts'])
    auxiliary=AuxiliaryMBTI(blocks['words'],axes['axes'],axes['observed'],budget=budget)
    inputs={'aux':auxiliary,'explicit':blocks['M4']};methods={}
    for form,selection in (('predicted',['aux']),('explicit',['explicit']),('both',['aux','explicit'])):
        methods['aux-'+form]=tabular(inputs,ridge_candidates(form,selection),Path(cache)/form,empty,budget)
    return methods


def pooling_methods(blocks,cache,empty,budget=None):
    required={'S0','S1','S2','S3'}
    if not required<=set(blocks):raise ProtocolViolation('All four pooling controls required')
    methods={}
    for name in sorted(required):
        methods[name+'-ridge']=tabular(blocks,ridge_candidates(name,[name]),Path(cache)/(name+'-ridge'),empty,budget)
        data=FeatureBags(blocks[name],empty,source_identity())
        methods[name+'-mlp']=SemanticProcedure(data,'pooled-luar-'+name,'mean_mlp',Path(cache)/(name+'-mlp'),budget)
    return methods


def paired_methods(base,components,cache):
    """Return every individual and base+component procedure, including weak models."""
    result={'base':base}
    for name,component in components.items():
        result[name]=component
        result['base+'+name]=StackProcedure(base,component,Path(cache)/('base+'+name))
    # The base is the refitted without-component ablation for each marginal pair.
    return result
