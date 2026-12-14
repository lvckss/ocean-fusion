"""Real Codex CLI smoke run with an automatic controller crash and recovery."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from experiments.autonomy.run import ROOT, atomic, identity, read, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "state.json").exists():
        parser.error("Validation requires a NEW directory; run resumes existing directories")
    command = [sys.executable, "-u", "-m", "experiments.autonomy.run", "run", "--output", str(output)]
    def launch(logname):
        with (output / logname).open("ab") as log:
            return subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                    start_new_session=True)
    first = launch("before-crash.log")
    deadline = time.monotonic() + 700
    crash = None
    try:
        while time.monotonic() < deadline:
            if first.poll() is not None:
                raise RuntimeError(f"Controller ended before crash exercise: {first.returncode}; see logs")
            state_path = output / "state.json"
            state = read(state_path) if state_path.exists() else {}
            current = state.get("current") or ""
            directory = output / current
            worker_path = directory / "worker.json"
            if current == "attempts/ridge-01" and worker_path.exists() and not (directory / "result.json").exists():
                worker = read(worker_path)
                if identity(worker["pid"]) == worker["identity"]:
                    os.kill(first.pid, signal.SIGKILL)
                    first.wait()
                    crash = {"controller_pid": first.pid, "worker": worker,
                             "worker_survived": identity(worker["pid"]) == worker["identity"],
                             "job": current, "time": time.time()}
                    atomic(output / "crash-proof.json", crash)
                    break
            time.sleep(.1)
        if crash is None or not crash["worker_survived"]:
            raise RuntimeError("Did not demonstrate an independent training worker")
        second = launch("after-crash.log")
        try:
            code = second.wait(timeout=max(1, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            second.terminate();second.wait(timeout=10)
            raise
        state = read(output / "state.json")
        attempts = output / "attempts"
        reviews = list(attempts.glob("*/review-*/answer.json"))
        if code or state["status"] != "complete" or len(state["done"]) != 5:
            raise RuntimeError(f"Incomplete real CLI validation: {state}")
        failure = read(attempts / "mlp-01/result.json")
        success = read(attempts / "mlp-02/result.json")
        if state["attempts"] != {"inventory": 1, "guards": 1, "ridge": 1, "mlp": 2, "report": 1}:
            raise RuntimeError("Unexpected duplicated or missing experiment")
        if not failure["returncode"] or success["returncode"] or len(reviews) != 6:
            raise RuntimeError("Failed/recovered attempts or real reviews missing")
        # A completed run is idempotent and does not spend another Codex call.
        before = sha(output / "events.jsonl")
        subprocess.run(command, cwd=ROOT, stdout=subprocess.DEVNULL, check=True, timeout=20)
        if before != sha(output / "events.jsonl"):
            raise RuntimeError("Completed run was executed again")
        proof = {"complete": True, "real_codex_exec": True, "tasks_completed": 5,
                 "experiment_attempts": 6, "codex_reviews": len(reviews),
                 "failed_attempts_retained": True, "checkpoint_recovered": True,
                 "supervisor_sigkill_recovered": crash, "ridge_attempts": 1,
                 "completed_run_idempotent": True, "expensive_training_started": False,
                 "state_sha256": sha(output / "state.json")}
        atomic(output / "validation.json", proof)
        print(f"VALIDATED: {output / 'validation.json'}", flush=True)
    finally:
        if first.poll() is None:
            first.terminate();first.wait(timeout=10)


if __name__ == "__main__":
    main()
