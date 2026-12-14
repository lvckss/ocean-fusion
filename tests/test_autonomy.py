"""Process-level checks for bounded failure, immutable protocol and resume."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from experiments.autonomy.run import ROOT, atomic, read, sha


class AutonomyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.output = self.root / "results"
        self.plan = self.root / "PLAN.md"
        self.fake = self.root / "codex-fixture"
        self.fake.write_text("#!/usr/bin/env python3\nimport sys,json\nfrom pathlib import Path\n"
                             "sys.stdin.read()\n"
                             "Path(sys.argv[sys.argv.index('-o')+1]).write_text(json.dumps({"
                             "'decision':'continue','analysis':'Fixture analysis'}))\n")
        self.fake.chmod(0o755)

    def plan_for(self, program, attempts=1, timeout=5):
        task = {"id": "first", "command": ["{python}", "-c", program, "{run}"],
                "verify": ["{python}", "-c", "import json,sys; assert json.load(open(sys.argv[1]+'/evidence.json'))['complete']", "{run}"],
                "criterion": "Evidence is complete", "evidence": "evidence.json",
                "attempts": attempts, "timeout": timeout}
        plan = {"enabled": True, "max_seconds": 120, "max_codex_calls": 4,
                "codex_timeout": 5, "review_attempts": 2,
                "protected": ["experiments/autonomy/run.py"], "tasks": [task]}
        self.plan.write_text("# Test\n\n```autonomy\n" + json.dumps(plan) + "\n```\n")

    def run_command(self):
        return [sys.executable, "-m", "experiments.autonomy.run", "run", "--plan", str(self.plan),
                "--output", str(self.output), "--codex", str(self.fake)]

    def execute(self):
        return subprocess.run(self.run_command(), cwd=ROOT, capture_output=True, timeout=30)

    def test_failed_attempt_is_analyzed_retained_and_retry_is_bounded(self):
        self.plan_for("raise RuntimeError('deliberate')", attempts=2)
        self.assertEqual(self.execute().returncode, 1)
        state = read(self.output / "state.json")
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["attempts"]["first"], 2)
        self.assertEqual(state["codex_calls"], 2)
        self.assertEqual(len(list((self.output / "attempts").glob("*/analysis.json"))), 2)
        self.assertEqual(len(list((self.output / "attempts").glob("*/result.json"))), 2)
        calls = sha(self.output / "events.jsonl")
        self.execute()
        self.assertEqual(sha(self.output / "events.jsonl"), calls)

    def test_timeout_and_child_process_cleanup(self):
        program = "import subprocess,sys,time; from pathlib import Path; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']);Path(sys.argv[1]+'/child.pid').write_text(str(p.pid));time.sleep(30)"
        self.plan_for(program, timeout=1)
        self.assertEqual(self.execute().returncode, 1)
        result = read(self.output / "attempts/first-01/result.json")
        self.assertEqual(result["returncode"], 124)
        pid = int((self.output / "child.pid").read_text())
        from experiments.autonomy.run import identity
        self.assertIsNone(identity(pid))

    def test_no_codex_response_never_counts_as_success(self):
        self.fake.write_text("#!/usr/bin/env python3\nimport sys\nsys.stdin.read()\n")
        self.plan_for("import json,sys;from pathlib import Path;Path(sys.argv[1]+'/evidence.json').write_text(json.dumps({'complete':True}))")
        self.assertEqual(self.execute().returncode, 1)
        state = read(self.output / "state.json")
        self.assertEqual(state["status"], "budget_exhausted")
        self.assertFalse(state["done"])
        self.assertEqual(state["codex_calls"], 2)

    def test_protocol_change_blocks_resume_and_preserves_history(self):
        self.plan_for("raise RuntimeError('planned')")
        self.execute()
        before = sha(self.output / "events.jsonl")
        self.plan.write_text(self.plan.read_text() + "Changed protocol\n")
        self.assertNotEqual(self.execute().returncode, 0)
        self.assertEqual(sha(self.output / "events.jsonl"), before)

    def test_sigkill_controller_resume_does_not_duplicate_live_job(self):
        program = "import json,sys,time;from pathlib import Path;p=Path(sys.argv[1]);(p/'started').write_text('yes');time.sleep(2);(p/'evidence.json').write_text(json.dumps({'complete':True}))"
        self.plan_for(program)
        with (self.root / "controller.log").open("w") as log:
            first = subprocess.Popen(self.run_command(), cwd=ROOT, stdout=log, stderr=log)
            try:
                deadline = time.monotonic() + 10
                while not (self.output / "started").exists():
                    if first.poll() is not None or time.monotonic() > deadline:
                        self.fail("Worker did not start")
                    time.sleep(.05)
                duplicate = self.execute()
                self.assertNotEqual(duplicate.returncode, 0)
                os.kill(first.pid, signal.SIGKILL)
                first.wait()
            finally:
                if first.poll() is None:
                    first.terminate();first.wait()
        resumed = self.execute()
        self.assertEqual(resumed.returncode, 0, resumed.stderr.decode())
        state = read(self.output / "state.json")
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["attempts"]["first"], 1)
        self.assertEqual(state["codex_calls"], 1)
        before = sha(self.output / "events.jsonl")
        self.assertEqual(self.execute().returncode, 0)
        self.assertEqual(sha(self.output / "events.jsonl"), before)

    def test_stop_and_resume_collect_same_worker_receipt(self):
        program = "import json,sys,time;from pathlib import Path;p=Path(sys.argv[1]);(p/'started').touch();time.sleep(2);(p/'evidence.json').write_text(json.dumps({'complete':True}))"
        self.plan_for(program)
        first = subprocess.Popen(self.run_command(), cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10
            while not (self.output / "started").exists():
                if first.poll() is not None or time.monotonic() > deadline:
                    self.fail("Worker did not start")
                time.sleep(.05)
            (self.output / "STOP").touch()
            first.wait(timeout=5)
            self.assertEqual(read(self.output / "state.json")["status"], "stopped")
            (self.output / "STOP").unlink()
            self.assertEqual(self.execute().returncode, 0)
            state = read(self.output / "state.json")
            self.assertEqual(state["status"], "complete")
            self.assertEqual(state["attempts"]["first"], 1)
        finally:
            if first.poll() is None:
                first.terminate();first.wait()

    def test_lost_wrapper_waits_for_orphan_before_retry(self):
        program = "import json,sys,time,fcntl;from pathlib import Path;p=Path(sys.argv[1]);f=(p/'training.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(p/'started').touch();time.sleep(2);(p/'evidence.json').write_text(json.dumps({'complete':True}))"
        self.plan_for(program, attempts=2)
        first = subprocess.Popen(self.run_command(), cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10
            while not (self.output / "started").exists():
                if first.poll() is not None or time.monotonic() > deadline:
                    self.fail("Worker did not start")
                time.sleep(.05)
            directory = self.output / "attempts/first-01"
            worker = read(directory / "worker.json")
            os.kill(worker["pid"], signal.SIGKILL)
            self.assertEqual(first.wait(timeout=15), 0)
            state = read(self.output / "state.json")
            self.assertEqual(state["status"], "complete")
            self.assertEqual(state["attempts"]["first"], 2)
            result = read(directory / "result.json")
            self.assertEqual(result["returncode"], 125)
            self.assertEqual(read(self.output / "attempts/first-02/result.json")["returncode"], 0)
        finally:
            if first.poll() is None:
                first.terminate();first.wait()

    def test_completed_evidence_tampering_is_rejected(self):
        self.plan_for("import json,sys;from pathlib import Path;Path(sys.argv[1]+'/evidence.json').write_text(json.dumps({'complete':True}))")
        self.assertEqual(self.execute().returncode, 0)
        atomic(self.output / "evidence.json", {"complete": False})
        self.assertNotEqual(self.execute().returncode, 0)


if __name__ == "__main__":
    unittest.main()
