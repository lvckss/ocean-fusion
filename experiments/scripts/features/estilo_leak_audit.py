"""Review complete O/C/E/A/N score lists without reading author target labels."""

import csv
import json
from pathlib import Path
import re

import pandas as pd

from features.tfidf import fingerprint

SCORES = re.compile(r'\b([OCEAN])\s*[:=]\s*(?:100(?:\.0+)?|\d{1,2}(?:\.\d+)?)\s*%?', re.I)
OCEAN = re.compile(r'\bocean\b', re.I)
RESULT = re.compile(r'\b(?:scored?|results?|percentile)\b.{0,30}\b\d+(?:\.\d+)?\s*%', re.I)


def direct_flags(body):
    flags = []
    hits = list(SCORES.finditer(body))
    for i, match in enumerate(hits):
        near = [m for m in hits[i:] if m.end()-match.start() <= 500]
        if {m.group(1).upper() for m in near} == set('OCEAN'):
            flags.append('complete_five_letter_score_list'); break
    if OCEAN.search(body) and RESULT.search(body):
        flags.append('ocean_percentage_result')
    return flags


def audit(root):
    root = Path(root); path = root / 'data/processed_v2/posts_clean.csv'
    output = root / 'data/baselines_v2/estilo_ablation'; output.mkdir(exist_ok=True)
    candidates = []; counts = {}
    csv.field_size_limit(10**8)
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            flags = direct_flags(row['body'])
            if flags:
                candidates.append({'source_post_id': int(row['source_post_id']), 'username': row['username'],
                                   'flags': '|'.join(flags), 'body_for_local_review': row['body']})
                for flag in flags:
                    counts[flag] = counts.get(flag, 0)+1
    pd.DataFrame(candidates, columns=['source_post_id', 'username', 'flags', 'body_for_local_review']).to_csv(output / 'direct_result_candidates.csv', index=False)
    train = set(pd.read_csv(root / 'data/authors_train.csv', usecols=['username']).username)
    test = set(pd.read_csv(root / 'data/authors_test.csv', usecols=['username']).username)
    affected = {r['username'] for r in candidates}
    result = {'source': fingerprint(path), 'detector': fingerprint(Path(__file__)),
              'candidate_posts': len(candidates), 'candidate_authors_train': len(affected & train),
              'candidate_authors_test': len(affected & test), 'counts': counts,
              'author_target_labels_were_not_read_or_extracted': True,
              'existing_v2_filter_does_not_remove_all_direct_result_formats': bool(candidates),
              'v2_scores_are_not_certified_free_of_test_disclosures': True,
              'candidate_review_file': 'direct_result_candidates.csv',
              'corpus_and_original_feature_baselines_not_modified': True,
              'recommendation': 'Use a separately versioned corpus with these result formats excluded for all representations before claiming leakage-robust gains.'}
    (output / 'leakage_review.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    audit(Path(__file__).resolve().parents[1])
