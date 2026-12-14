# E1/E2: espera global y cómputo P08

V8 conserva el método y los 3222 contextos originales. La espera GPU se contabiliza globalmente; la extracción y auditoría siguen en P08, con todos sus límites y paradas. Se conserva el contrato anterior detenido antes de generar. El lector posterior exige aceptación nativa real del productor.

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
    "uv.lock",
    "experiments/research/jobs/rome_bfi2.py",
    "experiments/research/rome/model.py",
    "experiments/research/rome/cv.py",
    "experiments/research/rome/training.py",
    "experiments/results/research_bigfive_v1/teacher_rome_mbti60_test_v8/attempts/teacher-inventory-01/worker.json"
  ],
  "tasks": [
    {
      "id": "evidence-generation",
      "criterion": "Materialize original preregistered E1 behavioral and E2 construct/facet evidence from all1611 original authors, with original pinned Qwen3 generator, unchanged original prompts, eager backend/batch1, greedy no-thinking,2400 total prompt/2048 post tokens,1024 output tokens,at most6 observations and exactly one format retry. No target-label reader: only original author metadata and native-accepted label-free R3-32 selected rows. Reuse original MPNet post embeddings and accepted selected rows, never recompute encoders or retrieval. Prepared CPU contexts must match original unmodified pack in all3222 author/kind cases, including exact fragments, prefixes, caps, prompt lengths and author IDs. Bounded per-author body/token caches change neither context nor signature; moving packing off GPU is not a measured whole-study speedup. Two real synthetic producer tests verify exact packing, no cross-author context, immutable token results and bounded format retry across interrupted runs; two formal reuse tests preserve native acceptance and negative-gate/raw-vote integrity. Keep original generator cache signatures, reuse exact responses, never repeat two exhausted failed attempts. Strict original schema/source-post/author/body SHA/offset/quote/subject/negation/time/facet validation for all accepted outputs. Actual verifier rechecks source ownership/substring/hash, prepared context hashes, literal prompts, exact generator signatures, actual token limits, schema, output files and original retry bounds. Do not repair or normalize unsupported citations, change prompts or force supported observations. If original bounded format or resource conditions fail, retain raw attempts and explicit blocked branch/E0 fallback; this is a scientific/technical outcome, not completed predictiveP08. If successful, every original1611 author and both E1/E2 outputs required. Original200 deterministic training-only observation support samples and400 actual independent-context pinned-model votes at threshold.9, with explicit counts/confidence exported, never human/psychological validation. Test texts/targets never enter the support audit; test labels completely inaccessible. No Big Five predictive metric or winner selection in this data-only job; downstream all-five-outer/three-inner nested CV, masks, fit-local transformations and complete retuned ensemble crossfits remain required. Original supervisor unchanged, no new infrastructure, human dependency, payments or post embeddings. Shared cumulative P08/global resources and original created/spending/limits retained; pilot32 original training authors forecasts remaining actual generation cost without target metrics, local tokens advisory as already authorized. Existing resource checks at bounded32-author intervals and before acceptance, actual compute charged per author, no lowered budgets or relaxed evaluation. Preserve every negative/failure. This completes only generation/source audit or its explicit blocked outcome, not full P08 modelling, final hybrid or research. Resource serialization only reuses original wait_for_gpu helper behind whole ROME-MBTI60 test worker, including generation/verifier. Both training inventories and remaining label-free test inventories precede this costly independent generation. Predecessor scientific success is not a gate: after actual worker death and GPU free, run original E1/E2 method and technical/schema/support stops. Do not initialize CUDA while any predecessor or other CUDA computation exists. CPU numerical studies continue independently. No sources, prompts, decoder, budgets or scientific protocol changed. Resource accounting revision V8: idle wait charges the existing GLOBAL active_wall limit with Budget(study), phase=None; unchanged evidence producer accounts effective CPU/GPU/activewall work to P08. Keep all earlier global/P08 charges, date and limits. Previous evidence_generation_v6 waiting-only worker was stopped before generation; preserve it and its technical receipt. New outputname evidence_generation_v8 is discovered later only through actual supervisor-native acceptance by existing evidence_reuse reader, with unchanged producer/body/context/quality checks and conflicting-generations rejection; no fabricated approval or regeneration. New resource-only whole-worker predecessor is original ROME-MBTI60 test V8 including verifier. Original3222CPUpreparedcontexts, prompts, model, eagerbatch1, source schema, oneformatretry, budget/supportstops andE0fallback unchanged.",
      "command": [
        "{python}",
        "-c",
        "import json,sys\nfrom pathlib import Path\nfrom experiments.research.jobs.rome_bfi2 import wait_for_gpu\nfrom experiments.research.inference.evidence import run\nfrom experiments.research.protocol import Budget\nout=Path(sys.argv[1]).resolve()\nwait_for_gpu(out,(2197640, ['9e024d10-4eb5-440f-9cf9-808e43f06ef1', '3856206']),Budget(out.parent))\nproof=run(out)\nprint(json.dumps({'complete':proof['complete'],'branch_blocked':proof['branch_blocked'],'scope':'original_E1_E2_generation_and_support_audit'}))\n",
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
