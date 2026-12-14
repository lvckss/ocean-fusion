# E1/E2: extracción original con contextos reutilizados

Contrato preparado, sin iniciar inferencia. Se conservan prompts, generador, backend Eager de un autor, esquema estricto, citas y único reintento originales. La preparación CPU comprueba los3222contextos contra el empaquetado original y no lee etiquetas. Esta comprobación completa tiene un coste CPU inicial y desplaza empaquetado fuera de la reserva GPU; no se afirma una aceleración total medida.

La selección R3-32 ya está aceptada y se reutiliza sin recomputar embeddings. La auditoría conserva200observaciones exclusivamente train,400votos y umbral.9. Fracaso de esquema/apoyo/presupuesto mantiene el fallbackE0 y todos los datos negativos. La comparación predictiva completa P08 sigue pendiente con nestedCV5x3.

```autonomy
{
  "enabled": true,
  "max_seconds": 86400,
  "max_codex_calls": 2,
  "codex_timeout": 600,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/inference/evidence.py",
    "experiments/research/inference/tests/test_evidence.py",
    "experiments/research/inference/inventories.py",
    "experiments/research/generation.py",
    "experiments/research/contexts.py",
    "experiments/research/selection.py",
    "experiments/research/questionnaires.py",
    "experiments/research/protocol.py",
    "experiments/research/features.py",
    "experiments/research/pipeline.py",
    "experiments/research/audits.py",
    "experiments/research/diagnostics/questionnaire_pilot.py",
    "bigfive/post_embeddings.py",
    "bigfive/mil.py",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/PROMPTS.md",
    "docs/autonomy/research/AUDIT_POLICY.md",
    "data/models/research/*/source.json",
    "data/features_v3/post_embeddings/mpnet/manifest.json",
    "data/features_v3/post_embeddings/inputs/manifest.json",
    "data/features_v3/post_embeddings/inputs/authors.csv",
    "data/features_v3/post_embeddings/inputs/post_index.npy",
    "experiments/results/research_bigfive_v1/retrieval_independent_v9_certificate/retrieval.json",
    "experiments/results/research_bigfive_v1/retrieval_independent_v9_certificate/state.json",
    "experiments/results/research_bigfive_v1/retrieval_independent_v9_certificate/selections/R3-32.json",
    "experiments/results/research_bigfive_v1/items50/manifest.json",
    "experiments/results/research_bigfive_v1/items50/vectors.npy",
    "experiments/results/research_bigfive_v1/evidence_contexts_v6/manifest.json",
    "pyproject.toml",
    "uv.lock"
  ],
  "tasks": [
    {
      "id": "evidence-generation",
      "criterion": "Materialize original preregistered E1 behavioral and E2 construct/facet evidence from all1611 original authors, with original pinned Qwen3 generator, unchanged original prompts, eager backend/batch1, greedy no-thinking,2400 total prompt/2048 post tokens,1024 output tokens,at most6 observations and exactly one format retry. No target-label reader: only original author metadata and native-accepted label-free R3-32 selected rows. Reuse original MPNet post embeddings and accepted selected rows, never recompute encoders or retrieval. Prepared CPU contexts must match original unmodified pack in all3222 author/kind cases, including exact fragments, prefixes, caps, prompt lengths and author IDs. Bounded per-author body/token caches change neither context nor signature; moving packing off GPU is not a measured whole-study speedup. Two real synthetic producer tests verify exact packing, no cross-author context, immutable token results and bounded format retry across interrupted runs; two formal reuse tests preserve native acceptance and negative-gate/raw-vote integrity. Keep original generator cache signatures, reuse exact responses, never repeat two exhausted failed attempts. Strict original schema/source-post/author/body SHA/offset/quote/subject/negation/time/facet validation for all accepted outputs. Actual verifier rechecks source ownership/substring/hash, prepared context hashes, literal prompts, exact generator signatures, actual token limits, schema, output files and original retry bounds. Do not repair or normalize unsupported citations, change prompts or force supported observations. If original bounded format or resource conditions fail, retain raw attempts and explicit blocked branch/E0 fallback; this is a scientific/technical outcome, not completed predictiveP08. If successful, every original1611 author and both E1/E2 outputs required. Original200 deterministic training-only observation support samples and400 actual independent-context pinned-model votes at threshold.9, with explicit counts/confidence exported, never human/psychological validation. Test texts/targets never enter the support audit; test labels completely inaccessible. No Big Five predictive metric or winner selection in this data-only job; downstream all-five-outer/three-inner nested CV, masks, fit-local transformations and complete retuned ensemble crossfits remain required. Original supervisor unchanged, no new infrastructure, human dependency, payments or post embeddings. Shared cumulative P08/global resources and original created/spending/limits retained; pilot32 original training authors forecasts remaining actual generation cost without target metrics, local tokens advisory as already authorized. Existing resource checks at bounded32-author intervals and before acceptance, actual compute charged per author, no lowered budgets or relaxed evaluation. Preserve every negative/failure. This completes only generation/source audit or its explicit blocked outcome, not full P08 modelling, final hybrid or research.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.inference.evidence",
        "run",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.inference.evidence",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "evidence_generation.json",
      "timeout": 85000,
      "attempts": 1
    }
  ]
}
```
