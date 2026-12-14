# Certificado técnico de integración autónoma

Utiliza el supervisor existente, sin entrenamiento científico ni autorización para
superar la parada presupuestaria. Las fuentes del piloto activo no cambian.

```autonomy
{
  "enabled": true,
  "max_seconds": 600,
  "max_codex_calls": 2,
  "codex_timeout": 180,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/pipeline.py",
    "experiments/research/auxiliary.py",
    "experiments/research/methods.py",
    "experiments/research/protocol.py",
    "experiments/research/diagnostics/integration_certificate.py",
    "tests/test_budget_stop.py",
    "tests/test_pipeline.py",
    "tests/test_quality_dependencies.py",
    "tests/test_research_adapters.py",
    "tests/test_composition.py",
    "docs/autonomy/research/PHASES.json",
    "docs/autonomy/research/revisions/20261210_llm_audit_v3/native_budget_stop_propagation/change.json",
    "docs/autonomy/research/revisions/20261210_llm_audit_v3/auxiliary_budget_metering/change.json",
    "experiments/results/research_bigfive_v1/feasibility/kernel_fit_lower_bound.json",
    "experiments/results/research_bigfive_v1/fit_budget_gate_v3/manifest.json",
    "experiments/results/research_bigfive_v1/fit_budget_gate_v3/state.json",
    "experiments/results/research_bigfive_v1/fit_budget_gate_v3/budget_gate.json",
    "experiments/results/research_bigfive_v1/fit_budget_gate_v3/attempts/fit-budget-gate-01/analysis.json"
  ],
  "tasks": [
    {
      "id": "integration-certificate",
      "criterion": "Technical integration acceptance only. Exactly 18 actual passing synthetic tests covering P02 quality exclusion propagated to P04, full auxiliary nested fit metering (160 observed-axis fits with complete masks), rejection before the first over-budget estimator, and fresh numerical run/verifier rejection before data load for the reviewed native 42120-vs-25000 fit-budget stop. Verify real native stop evidence and frozen source/log hashes. No real targets, external scores, new post embeddings, Q1 comparison, ROME implementation, scientific phase acceptance, budget increase or protocol relaxation. Missing or altered native veto evidence must fail closed. Accepting this technical certificate cannot clear the budget stop. The independent label-free questionnaire pilot is unaffected.",
      "command": [
        "{python}",
        "-m",
        "experiments.research.diagnostics.integration_certificate",
        "certificate",
        "--output",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-m",
        "experiments.research.diagnostics.integration_certificate",
        "verify",
        "--output",
        "{run}"
      ],
      "evidence": "integration.json",
      "timeout": 180,
      "attempts": 1
    }
  ]
}
```
