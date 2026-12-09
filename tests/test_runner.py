"""Exercise case routing and paid-run isolation with local stand-ins, never the service."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUB = """import json, os, sys
from pathlib import Path
with Path(os.environ['TRACE']).open('a') as stream:
    print(json.dumps([__file__, *sys.argv[1:]]), file=stream)
"""


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        shutil.copy2(ROOT / "run_all.sh", self.root)
        self.trace = self.root / "trace.jsonl"
        for case, modules in {
            "taxi": ["experiment", "slices"],
            "covertype": ["experiment", "report"],
        }.items():
            directory = self.root / "cases" / case
            (directory / "results").mkdir(parents=True)
            for module in modules:
                (directory / f"{module}.py").write_text(STUB)

    def invoke(self, *args, check=True, **settings):
        env = dict(
            PATH=os.environ["PATH"],
            PYTHON=sys.executable,
            TRACE=str(self.trace),
            **settings,
        )
        return subprocess.run(
            [self.root / "run_all.sh", *args],
            cwd=self.root,
            env=env,
            text=True,
            capture_output=True,
            check=check,
        )

    def calls(self):
        return [json.loads(line) for line in self.trace.read_text().splitlines()]

    def test_single_case_report_is_independent(self):
        for case, other in [("taxi", "covertype"), ("covertype", "taxi")]:
            with self.subTest(case=case):
                other_dir = self.root / "cases" / other
                hidden = other_dir.rename(self.root / other)
                self.invoke("report", case)
                expected = (
                    ["experiment.py", "slices.py"] if case == "taxi" else ["report.py"]
                )
                self.assertEqual(
                    [
                        Path(cmd[0]).relative_to(self.root / "cases" / case).as_posix()
                        for cmd in self.calls()
                    ],
                    expected,
                )
                self.trace.unlink()
                hidden.rename(other_dir)
        self.assertFalse((self.root / "reruns").exists())

    def test_paid_all_snapshots_code_and_separates_outputs(self):
        self.assertNotEqual(self.invoke("paid", "all", check=False).returncode, 0)
        self.assertFalse((self.root / "reruns").exists())
        self.invoke("paid", "all", TABPFN_TOKEN="stub")
        (run,) = (self.root / "reruns").iterdir()
        calls = self.calls()
        self.assertTrue(all(Path(c[0]).is_relative_to(run / "src") for c in calls))
        self.assertFalse(list((run / "src").rglob("results")))
        for cmd in calls:
            for flag in ["--output", "--results-dir", "--cache"]:
                if flag in cmd:
                    target = Path(cmd[cmd.index(flag) + 1])
                    case = Path(cmd[0]).parent.name
                    self.assertTrue(target.is_relative_to(run / case))
        self.assertEqual(
            [c[c.index("--tag") + 1] for c in calls if "--tag" in c],
            ["main", "baseline35"],
        )
        wrong = self.invoke(
            "paid", "taxi", check=False, RERUN_DIR=str(run), TABPFN_TOKEN="stub"
        )
        self.assertNotEqual(wrong.returncode, 0)
        self.trace.unlink()
        self.invoke("paid", "all", RERUN_DIR=str(run), TABPFN_TOKEN="stub")
        self.assertEqual(calls, self.calls())
        self.assertEqual(list((self.root / "reruns").iterdir()), [run])
