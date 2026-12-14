"""Small Linux supervisor: frozen Markdown plan -> jobs -> checks -> Codex review.

No API client, model-generated shell, Git reset, or training inside an LLM turn.
Only the Python standard library is needed by this supervisor.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "decision": {"type": "string", "enum": ["continue", "stop"]},
        "analysis": {"type": "string"},
    },
    "required": ["decision", "analysis"],
}


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] == "Z":
            return None
        return [Path("/proc/sys/kernel/random/boot_id").read_text().strip(), stat[19]]
    except (OSError, IndexError):
        return None


def lock(path):
    handle = Path(path).open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f"Already running: {path}") from None
    return handle


def event(output, kind, **fields):
    value = {"time": time.time(), "event": kind, **fields}
    with (output / "events.jsonl").open("a") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps(value, ensure_ascii=False), flush=True)


def load_plan(path):
    text = Path(path).read_text()
    blocks = re.findall(r"```autonomy\n(.*?)\n```", text, re.S)
    if len(blocks) != 1:
        raise ValueError("Plan must contain exactly one fenced autonomy JSON block")
    plan = json.loads(blocks[0])
    if plan.get("enabled") is not True:
        raise ValueError("Plan is disabled; research has not been authorized")
    for key in ["max_seconds", "max_codex_calls", "codex_timeout", "review_attempts"]:
        if type(plan[key]) is not int or plan[key] <= 0:
            raise ValueError(f"Invalid positive limit: {key}")
    ids = set()
    for task in plan["tasks"]:
        if not re.fullmatch(r"[a-z0-9_-]+", task["id"]) or task["id"] in ids:
            raise ValueError("Invalid or duplicated task id")
        ids.add(task["id"])
        for key in ["timeout", "attempts"]:
            if type(task[key]) is not int or task[key] <= 0:
                raise ValueError(f"Invalid task limit: {key}")
        for key in ["command", "verify"]:
            if not task[key] or not all(isinstance(v, str) for v in task[key]):
                raise ValueError("Commands must be nonempty argv arrays")
        if Path(task["evidence"]).is_absolute() or ".." in Path(task["evidence"]).parts:
            raise ValueError("Evidence must be relative to the run directory")
    if not ids:
        raise ValueError("Empty plan")
    return plan


def frozen(plan_path, plan):
    paths = {str(Path(plan_path).resolve()), str(Path(__file__).resolve())}
    for pattern in plan["protected"]:
        matches = list(ROOT.glob(pattern))
        if not matches:
            raise ValueError(f"Missing protected input: {pattern}")
        paths.update(str(p.resolve()) for p in matches if p.is_file())
    return {p: sha(p) for p in sorted(paths)}


def check_frozen(manifest):
    for path, digest in manifest["protected"].items():
        if not Path(path).is_file() or sha(path) != digest:
            raise ValueError(f"Frozen plan/code/protocol changed: {path}; use a NEW run")


def save(output, state):
    state["updated"] = time.time()
    atomic(output / "state.json", state)
    lines = [f"# Progress: {state['status']}", "", f"Codex calls: {state['codex_calls']}", ""]
    for task in read(output / "manifest.json")["plan"]["tasks"]:
        mark = "x" if task["id"] in state["done"] else " "
        lines.append(f"- [{mark}] {task['id']}: {task['criterion']}")
    (output / "PROGRESS.md").write_text("\n".join(lines) + "\n")


def expand(argv, output):
    return [v.replace("{python}", sys.executable).replace("{run}", str(output)) for v in argv]


def worker(directory):
    """Detached job owns timeout and receipt even if its controller disappears."""
    directory = Path(directory)
    with lock(directory / "worker.lock"):
        atomic(directory / "worker.json", {"pid": os.getpid(), "identity": identity(os.getpid())})
        spec = read(directory / "job.json")
        result = {"started": time.time(), "steps": [], "returncode": 1}
        child = None
        def terminate(signum, frame):
            raise InterruptedError(f"Worker interrupted by signal {signum}")
        signal.signal(signal.SIGTERM, terminate)
        signal.signal(signal.SIGINT, terminate)
        try:
            environment = dict(os.environ)
            environment.update(spec.get("env", {}))
            for index, argv in enumerate(spec["commands"]):
                step = {"argv": argv, "started": time.time()}
                with (directory / f"step-{index}.log").open("ab") as log:
                    child = subprocess.Popen(argv, cwd=spec["cwd"], env=environment,
                                             stdin=subprocess.PIPE, stdout=log, stderr=log,
                                             start_new_session=True)
                    atomic(directory / "command.json", {"pid": child.pid, "identity": identity(child.pid),
                                                         "started": time.time(), "step": index})
                    try:
                        child.communicate(spec.get("stdin", "").encode(), timeout=spec["timeout"])
                        code = child.returncode
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                        code = 124
                step.update(returncode=code, ended=time.time())
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                result["steps"].append(step)
                result["returncode"] = code
                if code:
                    break
        except BaseException as error:
            result["error"] = repr(error)
            result["returncode"] = 1
        finally:
            if child is not None:
                # Clean up descendants too, including a timed-out shell's children.
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
            result["ended"] = time.time()
            atomic(directory / "result.json", result)


def spawn(output, directory, spec, state):
    directory.mkdir(parents=True, exist_ok=True)
    atomic(directory / "job.json", spec)
    state["current"] = str(directory.relative_to(output))
    save(output, state)  # Reserve BEFORE spawning: interruption cannot erase an attempt.
    with (directory / "worker.log").open("ab") as log:
        child = subprocess.Popen([sys.executable, "-m", "experiments.autonomy.run", "_worker",
                                  "--output", str(directory)], cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=log, start_new_session=True)
    event(output, "spawned", job=state["current"], pid=child.pid)
    # Worker writes its own PID/start token, so recovery doesn't trust a reused PID.
    return child


def wait_job(output, state, stopping, deadline):
    directory = output / state["current"]
    missing_since = time.monotonic()
    while not (directory / "result.json").exists():
        if stopping() or (output / "STOP").exists():
            return None
        if (directory / "worker.json").exists():
            record = read(directory / "worker.json")
            if identity(record["pid"]) != record["identity"]:
                # The wrapper may die while its actual training command survives.
                # Never start a concurrent retry. Adopt its wait/timeout instead.
                command_path = directory / "command.json"
                if not command_path.exists():
                    raise RuntimeError("Worker lost before command identity was saved; inspect before retrying")
                command = read(command_path)
                if command["identity"] is not None and identity(command["pid"]) == command["identity"]:
                    limit = min(deadline, command["started"] + read(directory / "job.json")["timeout"])
                    if time.time() > limit:
                        os.killpg(command["pid"], signal.SIGKILL)
                    time.sleep(.2)
                    continue
                # No receipt means interrupted/unknown, NEVER successful.
                atomic(directory / "result.json", {"returncode": 125, "error": "Worker lost without receipt"})
                break
        elif time.monotonic() - missing_since > 10:
            atomic(directory / "result.json", {"returncode": 125, "error": "Worker never started"})
            break
        if time.time() > deadline:
            raise TimeoutError("Total run budget exhausted; worker retains its own timeout")
        time.sleep(.2)
    return read(directory / "result.json")


def review_spec(output, task, attempt, state, manifest):
    review_dir = output / state["current"]
    evidence_path = output / task["evidence"]
    # Do not expose raw data, labels, model pickles, or arbitrary training logs.
    evidence = read(evidence_path) if attempt["result"]["returncode"] == 0 else None
    payload = {"task": task["id"], "criterion": task["criterion"],
               "result": attempt["result"], "evidence": evidence,
               "prior_reviews": [v["analysis"] for v in state["done"].values()]}
    prompt = ("Eres el analista de un plan Big Five fijo, ya autorizado. No uses herramientas, "
              "no leas archivos ni pidas intervención humana. Analiza SOLO la evidencia JSON adjunta. "
              "No propongas cambiar folds, métrica, candidatos o evaluación. "
              "Un fallo de entrenamiento con reintento disponible se registra y permite continuar; "
              "el controlador limita los intentos. decision=stop solo ante una violación científica "
              "o evidencia insuficiente/inconsistente. Da un análisis breve en español, incluyendo "
              "el fallo si lo hubo. El RMSE externo es descriptivo, nunca una señal de selección.\n" +
              json.dumps(payload, ensure_ascii=False, allow_nan=False))
    atomic(review_dir / "schema.json", SCHEMA)
    argv = [manifest["codex"], "exec", "--ephemeral", "--ignore-user-config",
            "-c", 'approval_policy="never"', "--sandbox", "read-only", "--skip-git-repo-check",
            "--json", "-C", str(review_dir), "--output-schema", str(review_dir / "schema.json"),
            "-o", str(review_dir / "answer.json"), "-"]
    return {"commands": [argv], "cwd": str(review_dir), "stdin": prompt,
            "timeout": manifest["plan"]["codex_timeout"]}


def supervise(plan_path, output, codex):
    output.mkdir(parents=True, exist_ok=True)
    with lock(output / "controller.lock"):
        plan = load_plan(plan_path)
        if not (output / "manifest.json").exists():
            if (output / "state.json").exists():
                raise ValueError("Missing manifest for existing state")
            atomic(output / "manifest.json", {"plan": plan, "protected": frozen(plan_path, plan),
                                               "codex": codex, "created": time.time(),
                                               "python": sys.executable})
            state = {"status": "running", "done": {}, "attempts": {}, "codex_calls": 0,
                     "current": None, "stage": "execute", "reviews": 0}
            save(output, state)
        manifest = read(output / "manifest.json")
        check_frozen(manifest)
        if plan != manifest["plan"] or sys.executable != manifest["python"] or codex != manifest["codex"]:
            raise ValueError("Run contract changed; use a NEW output directory")
        state = read(output / "state.json")  # Missing/corrupt state stops; never guesses success.
        for task in plan["tasks"]:
            if task["id"] in state["done"]:
                if sha(output / task["evidence"]) != state["done"][task["id"]]["evidence_sha256"]:
                    raise ValueError(f"Completed evidence changed: {task['id']}")
        if state["status"] in {"complete", "failed", "blocked", "budget_exhausted"}:
            print(json.dumps(state, ensure_ascii=False));return
        stopping = [False]
        def stop(signum, frame):
            stopping[0] = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        state.update(status="running", controller_pid=os.getpid(), controller_identity=identity(os.getpid()))
        save(output, state)
        deadline = manifest["created"] + plan["max_seconds"]
        try:
            for task in plan["tasks"]:
                key = task["id"]
                if key in state["done"]:
                    done = state["done"][key]
                    if sha(output / task["evidence"]) != done["evidence_sha256"]:
                        raise ValueError(f"Completed evidence changed: {key}")
                    continue
                while key not in state["done"]:
                    check_frozen(manifest)
                    if stopping[0] or (output / "STOP").exists():
                        state["status"] = "stopped";save(output, state);return
                    if time.time() > deadline:
                        raise TimeoutError("Total run budget exhausted")
                    if state["current"] is None:
                        number = state["attempts"].get(key, 0) + 1
                        if number > task["attempts"]:
                            state["status"] = "failed";save(output, state);return
                        state["attempts"][key] = number
                        directory = output / "attempts" / f"{key}-{number:02d}"
                        state.update(stage="execute", reviews=0)
                        spec = {"commands": [expand(task["command"], output), expand(task["verify"], output)],
                                "cwd": str(ROOT), "timeout": task["timeout"],
                                "env": {"OMP_NUM_THREADS": "1",
                                        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                        **plan.get("environment", {})}}
                        spawn(output, directory, spec, state)
                    result = wait_job(output, state, lambda: stopping[0], deadline)
                    if result is None:
                        state["status"] = "stopped";save(output, state);return
                    check_frozen(manifest)
                    directory = output / "attempts" / f"{key}-{state['attempts'][key]:02d}"
                    if state["stage"] == "execute":
                        event(output, "experiment_finished", task=key, attempt=state["attempts"][key], result=result)
                        state["job_result"] = result
                        state["stage"] = "review_pending"
                        save(output, state)
                    if state["stage"] in {"review_pending", "review"}:
                        if state["stage"] == "review":
                            answer_path = output / state["current"] / "answer.json"
                            try:
                                answer = read(answer_path)
                                if result["returncode"] or set(answer) != {"decision", "analysis"}:
                                    raise ValueError("Invalid Codex receipt")
                                if answer["decision"] not in {"continue", "stop"} or not isinstance(answer["analysis"], str) or not answer["analysis"].strip():
                                    raise ValueError("Invalid Codex analysis")
                            except (OSError, ValueError, TypeError) as error:
                                event(output, "review_failed", task=key, result=result, error=str(error))
                                state["stage"] = "review_pending"
                                save(output, state)
                            else:
                                atomic(directory / "analysis.json", answer)
                                event(output, "reviewed", task=key, attempt=state["attempts"][key], **answer)
                                if answer["decision"] == "stop":
                                    state["status"] = "blocked";save(output, state);return
                                if state["job_result"]["returncode"] == 0:
                                    state["done"][key] = {**answer, "evidence_sha256": sha(output / task["evidence"])}
                                state.update(current=None, stage="execute")
                                save(output, state)
                                continue
                        if state["reviews"] >= plan["review_attempts"] or state["codex_calls"] >= plan["max_codex_calls"]:
                            state["status"] = "budget_exhausted";save(output, state);return
                        state["reviews"] += 1
                        state["codex_calls"] += 1
                        state["stage"] = "review"
                        review_dir = directory / f"review-{state['reviews']:02d}"
                        review_dir.mkdir(parents=True, exist_ok=True)
                        state["current"] = str(review_dir.relative_to(output))
                        spec = review_spec(output, task, {"result": state["job_result"]}, state, manifest)
                        spawn(output, review_dir, spec, state)
            state["status"] = "complete"
            save(output, state)
            event(output, "complete", tasks=len(state["done"]), codex_calls=state["codex_calls"])
        except TimeoutError as error:
            state.update(status="budget_exhausted", error=str(error));save(output, state)
            event(output, "budget_exhausted", error=str(error))
        except Exception as error:
            state.update(status="blocked", error=repr(error));save(output, state)
            event(output, "blocked", error=repr(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "launch", "status", "stop", "_worker"])
    parser.add_argument("--plan", type=Path, default=ROOT / "docs/autonomy/SMOKE_PLAN.md")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/results/autonomy/smoke")
    parser.add_argument("--codex", default="codex")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "_worker":
        worker(output)
    elif args.action == "status":
        state = read(output / "state.json")
        state["controller_alive"] = (state.get("controller_identity") is not None and
                                     identity(state.get("controller_pid")) == state["controller_identity"])
        if state.get("current"):
            directory = output / state["current"]
            for name in ["worker", "command"]:
                if (directory / f"{name}.json").exists():
                    record = read(directory / f"{name}.json")
                    state[name] = {**record, "alive": record["identity"] is not None and
                                   identity(record["pid"]) == record["identity"]}
            state["receipt_available"] = (directory / "result.json").exists()
        print(json.dumps(state, indent=2, ensure_ascii=False))
    elif args.action == "stop":
        (output / "STOP").touch()
        print("Stop requested. Current job keeps its checkpoint/receipt; resume with run after removing STOP.")
    elif args.action == "launch":
        output.mkdir(parents=True, exist_ok=True)
        with (output / "controller.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, "-u", "-m", "experiments.autonomy.run", "run",
                                        "--plan", str(args.plan.resolve()), "--output", str(output),
                                        "--codex", args.codex], cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=log, start_new_session=True)
        print(json.dumps({"controller_pid": process.pid, "output": str(output),
                          "log": str(output / "controller.log")}))
    else:
        supervise(args.plan.resolve(), output, args.codex)
        state = read(output / "state.json")
        if state["status"] not in {"complete", "stopped"}:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
