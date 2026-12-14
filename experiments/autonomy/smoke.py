"""Synthetic CPU jobs for testing the supervisor, never the real corpus."""

import argparse
import json
from pathlib import Path
import runpy
import time
import unittest

from experiments.autonomy.run import ROOT, atomic, read, sha


def fixtures():
    # Reuse the repository's existing synthetic bags and reduced nested protocol.
    return runpy.run_path(str(ROOT / "tests/test_semantic_mil.py"))


def inventory(output):
    files = ["bigfive/models.py", "bigfive/mil.py", "experiments/semantic_mil/engine.py",
             "experiments/semantic_mil/launch.py", "experiments/joint_fusion/run.py"]
    atomic(output / "inventory.json", {"complete": True, "real_data_used": False,
                                       "components": {p: sha(ROOT / p) for p in files}})


def guards(output):
    case = fixtures()["SemanticTests"]
    names = ["test_normalization_ignores_heldout_and_test_moments",
             "test_epoch_checkpoint_resume_restores_rng_and_optimizer",
             "test_outer_labels_cannot_change_epochs_candidates_predictions_or_fusion"]
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(case(n) for n in names))
    atomic(output / "guards.json", {"complete": result.wasSuccessful(), "tests": names,
                                    "failures": len(result.failures), "errors": len(result.errors)})
    if not result.wasSuccessful():
        raise RuntimeError("Leakage/checkpoint guards failed")


def train(output, kind, fail_once=False, delay=0):
    import numpy as np
    from experiments.semantic_mil.engine import Trainer, semantic_fold
    fixture = fixtures()
    bags = fixture["ToyBags"]()
    protocol = fixture["quick_protocol"]()
    fit, valid = np.arange(18), np.arange(18, 24)
    entry = output / kind
    entry.mkdir(exist_ok=True)
    started = time.time()
    def interrupt(**fields):
        if fail_once and fields.get("epoch") == 1 and not (entry / "injected.json").exists():
            atomic(entry / "injected.json", {"checkpoint_saved": True, "at": time.time()})
            raise RuntimeError("DELIBERATE_SMOKE_FAILURE after atomic epoch checkpoint")
    trainer = Trainer(bags, bags.y, entry, protocol, "cpu", interrupt)
    record = semantic_fold(trainer, kind, fit, valid, 31, entry / "fold")
    # Evaluation score deliberately withheld until the FINAL report task.
    np.save(entry / "prediction.npy", record["predictions"])
    time.sleep(delay)  # Only to exercise interruption of a still-running job.
    atomic(output / f"{kind}.json", {
        "complete": True, "synthetic": True, "device": "cpu", "authors": 24,
        "kind": kind, "fit_authors": fit.tolist(), "evaluation_authors": valid.tolist(),
        "selection": "fixed-candidate inner OOF only; independent early stopping",
        "inner_rmse": record["search_scores"].mean(axis=1).tolist(),
        "selected_candidate": record["selected_candidate"], "selected_epochs": record["selected_epochs"],
        "prediction_shape": list(record["predictions"].shape),
        "finite_predictions": bool(np.isfinite(record["predictions"]).all()),
        "prediction_sha256": sha(entry / "prediction.npy"),
        "test_labels_used": False, "failure_injected": (entry / "injected.json").exists(),
        "checkpoint_count": len(list(entry.rglob("checkpoint.pt"))),
        "wall_seconds_this_attempt": time.time() - started,
    })


def report(output):
    import numpy as np
    from bigfive.models import metrics
    bags = fixtures()["ToyBags"]()
    rows = {}
    for kind in ["mean_ridge", "mean_mlp"]:
        rows[kind] = metrics(bags.y[18:24], np.load(output / kind / "prediction.npy"))
    atomic(output / "report.json", {"complete": True, "synthetic": True, "metrics": rows,
                                    "selection_from_outer_scores": False,
                                    "research_started": False})
    lines = ["# Autonomous smoke test", "", "Synthetic data only; CPU; no research results.", "",
             "Both models were preregistered. Outer scores are descriptive; no winner is selected.", ""]
    lines += [f"- {kind}: RMSE mean {value['RMSE_medio']:.6f}" for kind, value in rows.items()]
    lines += ["", "See attempts/ for every command, failure, verifier and Codex analysis."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


def verify(output, name):
    value = read(output / f"{name}.json")
    if value.get("complete") is not True:
        raise ValueError(f"Incomplete evidence: {name}")
    if name in {"mean_ridge", "mean_mlp"}:
        import numpy as np
        data = np.load(output / name / "prediction.npy")
        if data.shape != (6, 5) or not np.isfinite(data).all():
            raise ValueError("Invalid predictions")
        if set(value["fit_authors"]) & set(value["evaluation_authors"]):
            raise ValueError("Author leakage")
        if value["test_labels_used"] or sha(output / name / "prediction.npy") != value["prediction_sha256"]:
            raise ValueError("Evaluation policy/hash violation")
        if name == "mean_mlp" and (not value["failure_injected"] or not value["checkpoint_count"]):
            raise ValueError("Retry/checkpoint exercise not demonstrated")
    if name == "report" and (not (output / "REPORT.md").exists() or value["research_started"]):
        raise ValueError("Missing report or unauthorized research")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "guards", "train", "report", "verify"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name")
    parser.add_argument("--fail-once", action="store_true")
    parser.add_argument("--delay", type=float, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action == "train":
        if args.name not in {"mean_ridge", "mean_mlp"}:
            parser.error("Only tiny, predefined CPU models are allowed")
        train(args.output, args.name, args.fail_once, args.delay)
    elif args.action == "verify":
        verify(args.output, args.name)
    else:
        {"inventory": inventory, "guards": guards, "report": report}[args.action](args.output)


if __name__ == "__main__":
    main()
