"""Restore the recorded manual audit only for the exact reviewed data/rules."""

import csv
import json
from pathlib import Path
import re

import pandas as pd

from features.tfidf import fingerprint


def prepare_review(root):
    root=Path(root); corpus=root/'data/processed_v3'; catalog_path=root/'preprocessing/bigfive_results_review.json'
    catalog=json.loads(catalog_path.read_text())
    assert fingerprint(root/'data/posts_v2.csv')['sha256']==catalog['raw_posts_sha256']
    assert fingerprint(root/'preprocessing/bigfive_results.py')['sha256']==catalog['filter_sha256']
    frame=pd.read_csv(corpus/'excluded_results.csv')
    assert frame.source_post_id.tolist()==catalog['reviewed_source_post_ids'], 'Filter exclusions differ from the recorded manual review'
    assert set(catalog['previous_11_source_post_ids']).issubset(set(frame.source_post_id))
    review={'filter_source':fingerprint(root/'preprocessing/bigfive_results.py'),'review_catalog':fingerprint(catalog_path),
            'excluded_posts':len(frame),'excluded_rows_manually_reviewed':catalog['reviewed_posts'],
            'all_previous_11_direct_result_posts_excluded':True,
            'general_discussion_false_positives_retained':catalog['general_discussion_false_positives_retained'],
            'target_labels_not_used_for_review':True,'mbti_and_enneagram_self_reports_allowed':True}
    (corpus/'manual_review.json').write_text(json.dumps(review,indent=2)+'\n')
    supplemental=corpus/'supplemental_audit.json'
    source=fingerprint(corpus/'posts_clean.csv')
    if supplemental.exists() and json.loads(supplemental.read_text())['source']==source:
        return review
    pattern=re.compile(r"(?:\bI\s+(?:am|got|scored|tested)|\bI['’]m|\bmy\s+(?:type|result)\s*(?:is|:))\s*(?:an?\s+)?SLOAN\b",re.I)
    csv.field_size_limit(10**8); matches=[]
    with (corpus/'posts_clean.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            if 'sloan' in row['body'].lower() and pattern.search(row['body']): matches.append(int(row['source_post_id']))
    assert not matches, matches
    record={'source':source,'ambiguous_literal_SLOAN_own_type_phrases_remaining':0,
            'generic_SLOAN_mentions_retained':True,'target_labels_consulted':False,
            'note':'The literal acronym SLOAN is ambiguous with a type code; a separate scan found no remaining I-got/I-am/my-type-is SLOAN disclosures.'}
    supplemental.write_text(json.dumps(record,indent=2)+'\n')
    return review


if __name__=='__main__':
    prepare_review(Path(__file__).resolve().parents[1])
