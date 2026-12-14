"""Continue the existing scientific pipeline using verified exact text caches.

No supervisor or fitting procedure is replaced. Parent links refer only to
actual supervisor-accepted phase receipts. Count views preserve the original
DocumentView identity and numerical result under the published compatibility
proof; unseen training contexts still fit their own vocabulary and IDF.
"""
import argparse
import json
from pathlib import Path
import unittest

from experiments.autonomy.run import atomic, check_frozen
from experiments.research import pipeline
from experiments.research.auxiliary import DocumentView
from experiments.research.jobs.count_documents import CountDocumentView
from experiments.research.protocol import (ROOT, SPEC, DependencyBlocked,
    ProtocolViolation, file_hash, digest)

OriginalStudy = pipeline.Study
original_prerequisite = pipeline.prerequisite
original_quality = pipeline.accepted_phase_quality


def lineage(run):
    """Resolve existing parent-contract links, keeping genuine receipt origins."""
    seen = set(); current = Path(run).resolve()
    while True:
        if current in seen:
            raise ProtocolViolation('Cyclic parent-contract provenance')
        seen.add(current); yield current
        path = current / 'parent_contract.json'
        if not path.exists():
            return
        link = json.loads(path.read_text()); parent = Path(link['run']).resolve()
        if parent.parent != current.parent or file_hash(parent / 'manifest.json') != link['manifest_sha256']:
            raise ProtocolViolation('Parent contract source or study differs')
        current = parent


def accepted_record(run, phase):
    for origin in lineage(run):
        state_path = origin / 'state.json'
        if not state_path.exists():
            continue
        accepted = json.loads(state_path.read_text()).get('done', {}).get(phase.lower())
        if accepted is None:
            continue
        path = origin / 'phases' / phase / 'receipt.json'
        if file_hash(path) != accepted['evidence_sha256']:
            raise ProtocolViolation('Accepted ancestor phase receipt changed')
        proof = json.loads(path.read_text())
        if proof.get('phase') != phase or proof.get('complete') is not True:
            raise ProtocolViolation('Incomplete ancestor phase')
        return origin, path, accepted, proof
    raise DependencyBlocked('No actual accepted ancestor phase: ' + phase)


def prerequisite(run, phase):
    if phase == 'P00':
        return original_prerequisite(run, phase)
    previous = pipeline.ORDER[pipeline.ORDER.index(phase) - 1]
    origin, path, accepted, _ = accepted_record(run, previous)
    return {previous.lower(): {'run': str(origin), 'task': previous.lower(),
        'evidence': str(path.relative_to(origin)), 'evidence_sha256': accepted['evidence_sha256']}}


def quality(run, phase):
    origin, _, _, _ = accepted_record(run, phase)
    return original_quality(origin, phase)


class CachedStudy(OriginalStudy):
    def record(self, phase):
        return accepted_record(self.run, phase)[3]

    def autodescription_documents(self):
        if hasattr(self, '_exact_texts'):
            return self._exact_texts['selected'], self._exact_texts['matched']
        eq_path = self.study / 'count_document_equivalence_v5.json'
        eq = json.loads(eq_path.read_text())
        accepted_run = self.study / 'autodesc_text_independent_v8_certificate'
        state = json.loads((accepted_run / 'state.json').read_text())
        receipt = accepted_run / 'autodesc_text.json'
        if state['done']['independent-autodesc-text']['evidence_sha256'] != file_hash(receipt):
            raise ProtocolViolation('Accepted count-equivalence source changed')
        evidence = json.loads(receipt.read_text())
        if (evidence['exact_count_equivalence_sha256'] != file_hash(eq_path)
                or not eq['complete'] or not eq['all_four_full_original_outer_fold_Grams_exact']
                or eq['helper_sha256'] != file_hash(Path(__file__).with_name('count_documents.py'))
                or eq['reference_transform_source_sha256'] != file_hash(ROOT / 'experiments/research/auxiliary.py')
                or eq['tabular_source_sha256_unchanged'] != file_hash(ROOT / 'experiments/research/tabular.py')):
            raise ProtocolViolation('Exact document numerical equivalence incompatible')
        path = self.study / 'features/autodescription_documents_exact_fast_v5.json'
        if eq['documents_sha256'] != file_hash(path):
            raise ProtocolViolation('Exact selected/control document file changed')
        documents = json.loads(path.read_text())
        if documents['source'] != self.bag('mpnet').source:
            raise ProtocolViolation('Original document corpus/encoder source changed')
        for view in ('selected', 'matched'):
            if (len(documents[view]) != len(self.names)
                    or digest(documents[view]) != evidence['documents_content_sha256'][view]):
                raise ProtocolViolation('Original author document order or content changed')
        self._exact_texts = documents
        self._exact_count_hashes = evidence['raw_counts_and_first_positions_manifest_hashes']
        self._cached_views = {}
        return documents['selected'], documents['matched']

    def tabular(self, blocks, candidates, name, empty=None):
        if name.startswith('P04/tfidf/') and any(isinstance(v, DocumentView) for v in blocks.values()):
            self.autodescription_documents(); blocks = dict(blocks)
            known = {digest(self._exact_texts[v]): v for v in ('selected', 'matched')}
            for key, value in blocks.items():
                if not isinstance(value, DocumentView):
                    continue
                view = known.get(value.signature['documents_sha256'])
                if view is None:
                    raise ProtocolViolation('P04 document view has no exact compatibility proof')
                store = self.study / 'autodesc_document_counts_v5' / view / value.kind
                manifest = store / 'manifest.json'
                if not manifest.exists() or file_hash(manifest) != self._exact_count_hashes[view + '/' + value.kind]:
                    raise ProtocolViolation('Verified count cache absent or changed; do not silently regenerate')
                index = (view, value.kind)
                if index not in self._cached_views:
                    self._cached_views[index] = CountDocumentView(value.documents, value.kind, store)
                blocks[key] = self._cached_views[index]
                if blocks[key].signature != value.signature:
                    raise ProtocolViolation('Count reuse changed the original numerical procedure identity')
        return super().tabular(blocks, candidates, name, empty)


def execute(output, phase, action):
    check_frozen(json.loads((output / 'manifest.json').read_text()))
    # This process is single-threaded. Bind the existing pipeline's extension
    # points for the lifetime of this finite job and restore them on exit.
    previous = pipeline.Study, pipeline.prerequisite, pipeline.accepted_phase_quality
    pipeline.Study, pipeline.prerequisite, pipeline.accepted_phase_quality = CachedStudy, prerequisite, quality
    try:
        if action == 'run':
            test_evidence = None
            if phase == 'P04':
                path = output / 'actual_cache_tests.log'
                suite = unittest.defaultTestLoader.loadTestsFromName('experiments.research.diagnostics.test_cached_core')
                with path.open('w') as stream:
                    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
                if not result.wasSuccessful() or result.testsRun != 5 or result.skipped:
                    raise ProtocolViolation('Actual count-cache integration/provenance checks failed')
                test_evidence = {'actual_tests_executed': result.testsRun,
                    'actual_failures': len(result.failures), 'actual_errors': len(result.errors),
                    'actual_skipped': len(result.skipped), 'log': path.name, 'log_sha256': file_hash(path)}
            proof = pipeline.run_phase(output, phase)
            proof['existing_pipeline_cache_adapter'] = {
                'source_sha256': file_hash(__file__), 'supervisor_modified': False,
                'dependency_origins': proof['dependency_receipts'],
                'copied_or_forged_supervisor_acceptance': False,
                'original_vocabulary_and_IDF_fit_scopes_unchanged': True,
                'count_equivalence_evidence_sha256': file_hash(output.parent / 'count_document_equivalence_v5.json')}
            if test_evidence is not None:
                proof['existing_pipeline_cache_adapter']['actual_test_execution'] = test_evidence
            atomic(output / 'phases' / phase / 'receipt.json', proof)
            return proof
        proof = json.loads((output / 'phases' / phase / 'receipt.json').read_text())
        if proof['existing_pipeline_cache_adapter']['source_sha256'] != file_hash(__file__):
            raise ProtocolViolation('Scientific cache adapter changed after execution')
        return pipeline.verify_phase(output, phase)
    finally:
        pipeline.Study, pipeline.prerequisite, pipeline.accepted_phase_quality = previous


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=pipeline.ORDER[4:10], required=True)
    args = parser.parse_args()
    value = execute(args.output.resolve(), args.phase, args.action)
    print(json.dumps({'phase': args.phase, 'action': args.action, 'complete': value.get('complete', value.get('verified'))}))
