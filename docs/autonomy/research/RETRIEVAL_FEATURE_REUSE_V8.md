# Reutilización exacta de entradas P07

Preparación CPU de las seis selecciones ya aceptadas. No lee etiquetas ni cambia el ranking; conserva momentos originales, documentos exactos y cuentas de tokens sin filtros aprendidos globalmente. La selección de vocabulario, IDF, escalado y modelos permanecen dentro del entrenamiento de cada fold posterior. Comprueba equivalencia de Grams con el código original en outerfold0 para las doce vistas textuales; no se confunde con evaluar un modelo en nested CV ni completar P07. Usa el supervisor existente y los presupuestos medidos actuales.

```autonomy
{
  "enabled": true,
  "max_seconds": 43200,
  "max_codex_calls": 2,
  "codex_timeout": 600,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/jobs/retrieval_features.py",
    "experiments/research/jobs/count_documents.py",
    "experiments/research/diagnostics/test_retrieval_features.py",
    "experiments/research/selection.py",
    "experiments/research/auxiliary.py",
    "experiments/research/features.py",
    "experiments/research/methods.py",
    "experiments/research/tabular.py",
    "experiments/research/protocol.py",
    "experiments/research/native.py",
    "experiments/research/verify.py",
    "experiments/scripts/baselines/lexical.py",
    "bigfive/*.py",
    "docs/autonomy/research/PHASES.json",
    "data/features_v3/post_embeddings/inputs/manifest.json",
    "data/features_v3/post_embeddings/inputs/authors.csv",
    "data/features_v3/post_embeddings/inputs/body_offsets.npy",
    "data/features_v3/post_embeddings/inputs/post_index.npy",
    "data/features_v3/post_embeddings/inputs/bodies.utf8",
    "data/features_v3/post_embeddings/mpnet/manifest.json",
    "data/features_v3/post_embeddings/luar/manifest.json",
    "data/features_v3/tfidf_full/folds.csv",
    "experiments/results/semantic_mil_v1/author_moments/mpnet/manifest.json",
    "experiments/results/semantic_mil_v1/author_moments/luar/manifest.json",
    "experiments/results/research_bigfive_v1/items50/manifest.json",
    "experiments/results/research_bigfive_v1/items50/vectors.npy",
    "experiments/results/research_bigfive_v1/retrieval_independent_v9_certificate/state.json",
    "experiments/results/research_bigfive_v1/retrieval_independent_v9_certificate/manifest.json",
    "experiments/results/research_bigfive_v1/retrieval_independent_v9_certificate/retrieval.json",
    "experiments/results/research_bigfive_v1/retrieval_independent_v9_certificate/selections/*.json",
    "experiments/results/research_bigfive_v1/retrieval_independent_v9_certificate/experiments/*/fit_receipts.json",
    "pyproject.toml",
    "uv.lock"
  ],
  "tasks": [
    {
      "id": "retrieval-feature-reuse",
      "criterion": "Prepare exact original P07 label-free feature artifacts from native-accepted complete64case retrieval study. All six R1/R2/R3 selections at32/128posts, all1611originalauthors,12semantic selected-moment views acrossMPNet/LUAR,6selected-document views and12word/char unfiltered count/first-position stores. Read no target dataset; forbid traitcolumns in embedding authormetadata. Original signed rows reused, no new selection/ranking, item/postencoder/LLM calls. Rehash original source bodies/index/offsets/authormetadata against original inputmanifest; verify nativeaccepted6selectedfilehashes,9666author-selection pairs with exactcount/min(k,n),uniquein-bounds rows andownauthor forbothencoders sharedindex. Call original unchanged selected_moments once/view and exact original document separator/roworder. Each12semantic/6text component identity must equal its actual accepted original individual fitreceipt identity, without training/prediction. Existing CountDocumentView stores unfiltered token identity counts only: no vocabularyfrequency/pruning/IDF/standardizer fitted globally; all learned transforms remain exclusively downstreamfitlocal. Existing selected primitive models/Grams remain reusable only exact requested keys. Actually compare original DocumentView and cached counts on originalouterfold0 for all12word/charviews: fit-onlyvocabulary+IDF/trainGram/validationGram bitexact. This numerical equivalence check is ONE fold of raw feature transforms, not all5nested predictive evaluation; no BigFive model, RMSEor finalP07claim. Actual2synthetic tests run/exported: heldoutfrequency/vocabulary cannot alter learnedtrainingGram/IDF; first-positiontamperingrejected; foreign/duplicate/sourcechanged selectedrows rejected; selected moments directmatch. Verifier checks all6document/selectedrow/datafilehashes,12complete counts/firstpositions,all1611rows/view andsource; no CUDA initialized, originalGPUROME unaffected. Allnegativeerrorartifacts retained andexactdata stops enforced. CPUonly existing supervisor, no new infrastructure, human dependency, payments, sourcequalityrelaxation or externalOOFoptimization. Original measured P07/global budget/date/spending/resource/memory/disk stops unchanged. Supervisor time allowance derives from existingP07wallbudget. This data-only preprocessing does not replace full P07/hybrid individual/complementary5outer3innerCV, full P05 or finalresearch. No redundant reencoding or reranking.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.jobs.retrieval_features",
        "prepare",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.jobs.retrieval_features",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "features.json",
      "timeout": 43200,
      "attempts": 1
    }
  ]
}
```
