# Certificado del piloto con registros por salida

Contrato nuevo: el revisor nativo recibe solo JSON y necesita los registros
en línea. Se conservan ambos vetos, todas las respuestas y sus fuentes.

```autonomy
{
  "enabled": true,
  "max_seconds": 900,
  "max_codex_calls": 2,
  "codex_timeout": 180,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/diagnostics/questionnaire_certificate.py",
    "experiments/research/diagnostics/questionnaire_pilot.py",
    "experiments/research/generation.py",
    "experiments/research/questionnaires.py",
    "experiments/research/contexts.py",
    "experiments/research/structured.py",
    "experiments/research/protocol.py",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/PROMPTS.md",
    "data/models/research/qwen3_1_7b/source.json",
    "data/features_v3/post_embeddings/inputs/authors.csv",
    "experiments/results/research_bigfive_v1/inputs/*-60.json",
    "experiments/results/research_bigfive_v1/inputs/ipip50.json",
    "experiments/results/research_bigfive_v1/questionnaire_resource_pilot_v3_corrected/pilot.json",
    "experiments/results/research_bigfive_v1/questionnaire_resource_pilot_v3_corrected/calls.json",
    "experiments/results/research_bigfive_v1/questionnaire_resource_pilot_v3_corrected/contexts.json",
    "experiments/results/research_bigfive_v1/questionnaire_resource_pilot_v3_corrected/state.json",
    "experiments/results/research_bigfive_v1/questionnaire_resource_pilot_v3_corrected/attempts/questionnaire-resource-pilot-01/analysis.json",
    "docs/autonomy/research/revisions/20261210_llm_audit_v3/pilot_inline_evidence/change.json"
  ],
  "tasks": [
    {
      "id": "pilot-certificate",
      "criterion": "Exhaustive technical certification of the existing 96 outputs for the exact preregistered 32 training authors and three inventories, with ZERO regenerated generations. Preserve prior native veto for insufficient explicit evidence. Explicitly verify pinned model/revision/assets, literal prompt hashes, exact body/offset/author context and same fragments, strict parser all96 and six negative controls, positive grammar callbacks for EVERY output, <=2048 post token cap, recomputed actual chat inputs<=4096, recorded output tokens<=1024, at most2 attempts. Include per-output checks/cache hashes, min callbacks, max attempts and token counts. Report actual tokens and monotonic call elapsed time while GPU model loaded; distinguish existing Budget.measured(cuda) cumulative P09 GPU-job hours including earlier failed pilot from unmeasured CUDA kernel-busy time. Report original input/output/GPU caps and 1611-author forecasts as estimates, not guaranteed lower bounds. Input/GPU forecasts above caps are a negative feasibility finding to retain, not a reason to fake successful full execution. A successful certificate accepts ONLY truthful technical preparation; it DOES NOT authorize scientific work, Q1 comparison, ROME, psychological validation, budget increase, threshold or nested protocol relaxation. Existing fit-budget stop remains. No labels/test authors/regressors/post embedding generation/human intervention. The native reviewer must receive all96 per_output_checks, all32 author_fragment_checks with585 nontext source-body/fragment hashes and offsets, all pinned asset hashes and all6 negative-control records INLINE in the evidence JSON. Source verification checks actual bodies locally; raw posts/labels are intentionally absent from review payload. Each inventory context hash must equal the corresponding author context hash. Each input record includes both recomputed and saved counts. Preserve both older terminal vetoes; no scientific clearance.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.diagnostics.questionnaire_certificate",
        "certificate",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.diagnostics.questionnaire_certificate",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "pilot_certificate.json",
      "timeout": 600,
      "attempts": 1
    }
  ]
}
```
