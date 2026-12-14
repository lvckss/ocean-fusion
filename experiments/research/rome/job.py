"""Formal P09b hook already expected by Study.build, without another supervisor.

This hook is for a future signed full-hybrid contract, after formal all-inventory
P09a. The independent BFI2 job does not call it or claim these prerequisites.
It reads the accepted generation directly, never generates new teacher answers.
"""
import json
from pathlib import Path

import numpy as np

from experiments.research.protocol import DependencyBlocked, ProtocolViolation, file_hash, digest
from experiments.research.questionnaires import parse_response
from experiments.research.rome.cv import RomeProcedure
from experiments.research.rome.model import configurations
from experiments.research.rome.training import AuxiliaryTargets


def accepted_training_answers(study):
    from experiments.research.pipeline import prerequisite
    dependency = prerequisite(study.run, 'P09b')['p09a']
    origin = Path(dependency['run'])
    receipt = json.loads((origin / dependency['evidence']).read_text())
    if (receipt.get('complete') is not True or receipt.get('q1_actual_comparison_complete') is not True
            or receipt.get('neural_rome_implementation_allowed') is not True
            or receipt.get('quality_branch_blocked', True)
            or 'Q1-selector' not in receipt.get('experiments', {})):
        raise DependencyBlocked('Formal all-inventory Q1 and its support audit are not complete')
    generation = origin / 'phases/P09a/generation/complete.json'
    if not generation.exists():
        raise DependencyBlocked('Accepted original generation missing; do not regenerate inside ROME')
    generated = json.loads(generation.read_text())
    if generated.get('complete') is not True or generated.get('branch_blocked') is not False:
        raise ProtocolViolation('Formal Q1 generation is incomplete or its quality gate failed')
    quality = receipt['quality_review']
    if (file_hash(origin / quality['audit']) != quality['audit_sha256']
            or generated.get('quality_summary_sha256') != quality['audit_sha256']):
        raise ProtocolViolation('Formal Q1 generation/audit binding changed')
    inventory = next(i for i in study.inventories() if i.name == 'bfi2-60')
    answers = np.full((1288, 60), np.nan)
    for author in range(1288):
        item = generated['records'][str(author)][inventory.name]
        answers[author] = parse_response(item['raw'], inventory, {f['post_id'] for f in item['fragments']})
    # Reuse requires equality to the existing author-bound, signed producer
    # outputs, not merely a syntactically valid mutable generation manifest.
    from experiments.research.jobs.q1_bfi2 import teacher_blocks
    certified, _, _ = teacher_blocks(study.study, require_test=False)
    if not np.array_equal(answers, certified, equal_nan=True):
        raise ProtocolViolation('Formal Q1 answers differ from the accepted reusable BFI2 producer')
    return answers, inventory


def build_after_q1(study, base):
    """Preserve flat primitive fusion and full inner selection of the existing plan."""
    answers, inventory = accepted_training_answers(study)
    directory = study.study / 'items_bfi2_rome_v6'
    manifest_path = directory / 'manifest.json'
    if not manifest_path.exists():
        raise DependencyBlocked('Frozen BFI2 item vectors from the independent job are not ready')
    from bigfive.post_embeddings import SPECS
    signature = dict(encoder=SPECS['mpnet'],
                     items=[(inventory.name, i + 1, text) for i, text in enumerate(inventory.items)])
    manifest = json.loads(manifest_path.read_text())
    if (manifest['signature_sha256'] != digest(signature)
            or manifest['vectors_sha256'] != file_hash(directory / 'vectors.npy')):
        raise ProtocolViolation('Formal ROME item vectors incompatible with the official inventory')
    questions = np.load(directory / 'vectors.npy')
    auxiliary = AuxiliaryTargets(np.arange(1288), answers)
    grid = configurations()
    families = {f: tuple(c for c in grid if c.family == f) for f in ('Q0','Q2','Q3','Q3-P','Q3-noaux')}
    families['ROME-all26-selector'] = grid
    # Exact same fixed fit keys as the independent experiment when inputs,
    # scopes, seeds and chosen epochs really match. No checkpoint aliasing.
    shared = study.study / 'numerical_rome_bfi2_v6/shared_models'
    components = {name: RomeProcedure(study.bag('luar'), questions, inventory, auxiliary, choices,
                                      shared, 'cuda', study.budget) for name, choices in families.items()}
    return study.finish_build('P09b', base, components)
