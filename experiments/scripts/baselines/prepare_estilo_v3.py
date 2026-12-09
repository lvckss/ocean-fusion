"""Prepare/reuse the common v3 corpus and manual/TF-IDF representations."""

import json
from pathlib import Path

from baselines.common import load_dataset
from baselines.lexical import load_counts
from features.estilo_v3 import prepare as prepare_manual
from features.tfidf import build_features,fingerprint
from preprocessing.bigfive_results import prepare as prepare_corpus
from preprocessing.verify_bigfive_review import prepare_review


def prepare(root=None):
    root=Path(root or Path(__file__).resolve().parents[1])
    prepare_corpus(root); prepare_review(root)
    if not (root/'data/features_v2/estilo_original/manifest.json').exists():
        from features.estilo_dataset import prepare as prepare_original
        prepare_original()
    prepare_manual(root)
    folder=root/'data/features_v3/tfidf_full'
    sources=[root/'data/processed_v3/posts_clean.csv',root/'data/authors_train.csv',root/'data/authors_test.csv']
    if folder.exists():
        manifest=json.loads((folder/'manifest.json').read_text())
        assert manifest['sources']==[fingerprint(p) for p in sources]
    else:
        build_features(*sources,folder)
    data=load_dataset(root,posts_path=sources[0],stats_path=root/'data/processed_v3/authors_summary.csv',features_dir=folder)
    for kind,name in [('words','raw_word_counts'),('chars','raw_char_counts')]:
        load_counts(data,root/'data/features_v3'/name,kind)


if __name__=='__main__': prepare()
