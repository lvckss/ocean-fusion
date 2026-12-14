# Gate técnico de viabilidad del presupuesto

No relaja el protocolo ni incrementa límites; preserva la parada y los resultados parciales.

```autonomy
{
  "enabled": true,
  "max_seconds": 600,
  "max_codex_calls": 2,
  "codex_timeout": 180,
  "review_attempts": 2,
  "environment": {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1"
  },
  "protected": [
    "experiments/autonomy/*.py",
    "experiments/research/tabular.py",
    "experiments/research/methods.py",
    "experiments/research/protocol.py",
    "docs/autonomy/research/PHASES.json",
    "experiments/results/research_bigfive_v1/feasibility/kernel_fit_lower_bound.json",
    "experiments/results/research_bigfive_v1/feasibility/count_kernel_minimum.py"
  ],
  "tasks": [
    {
      "id": "fit-budget-gate",
      "criterion": "Stop if the deterministic mandatory-calibration lower bound for P03 alone exceeds the global original 25000-fit limit. Bound uses actual StackProcedure and TabularProcedure CV control flow with synthetic constant data, excluding all baseline fits, selected refits, F0, ablations and final joint fusion. No real labels, scores, models or encoder inference. Do not waive budgets or the nested protocol. A complete report certifies the infeasibility finding, not scientific study completion. decision=stop is required for this proven budget violation.",
      "command": [
        "{python}",
        "-c",
        "import json; from pathlib import Path; from experiments.research.protocol import file_hash; from experiments.autonomy.run import atomic; p=Path(\"experiments/results/research_bigfive_v1/feasibility/kernel_fit_lower_bound.json\"); d=json.loads(p.read_text()); assert all(file_hash(k)==v for k,v in d[\"source_hashes\"].items()); assert d[\"minimum_new_fits_P03_subset\"]==sum(v[\"mandatory_unique_calibration_fits\"] for v in d[\"families\"].values()); assert d[\"minimum_new_fits_P03_subset\"]==42120 and d[\"models_trained\"]==0 and not d[\"real_labels_used\"]; atomic(Path(__import__(\"sys\").argv[1])/\"budget_gate.json\",{**d,\"complete\":True,\"scope\":\"technical_budget_infeasibility\",\"research_complete\":False,\"budgets_changed\":False})",
        "{run}"
      ],
      "verify": [
        "{python}",
        "-c",
        "import json,sys; from pathlib import Path; d=json.loads((Path(sys.argv[1])/\"budget_gate.json\").read_text()); assert d[\"minimum_new_fits_P03_subset\"]>d[\"fits_budget_unchanged\"]; assert not d[\"fits_within_even_initial_global_budget\"]; print(\"Infeasibility evidence verified; do not accept this research contract\")",
        "{run}"
      ],
      "evidence": "budget_gate.json",
      "timeout": 300,
      "attempts": 1
    }
  ]
}
```
