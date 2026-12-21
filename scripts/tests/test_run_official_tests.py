#
# Licensed to the Apache Software Foundation (ASF) under one or more
# contributor license agreements. See the NOTICE file distributed with
# this work for additional information regarding copyright ownership.
# The ASF licenses this file to You under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with
# the License. You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Preserve actionable pytest diagnostics without changing parity gate results."""

import contextlib
import importlib.util
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "run_official_tests", Path(__file__).resolve().parents[1] / "run_official_tests.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class ParityLogTests(unittest.TestCase):
    def test_collection_error_is_logged_and_still_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spark_py = root / "python"
            test_file = spark_py / "pyspark/sql/tests/connect/test_example.py"
            result = subprocess.CompletedProcess(
                [], 2, "collection traceback", "ImportError: dependency"
            )
            with (
                patch.dict(os.environ, {"RUST_PARITY_LOG_DIR": td, "RUST_PYSPARK_SO": "test.so"}),
                patch.object(runner.subprocess, "run", return_value=result),
            ):
                counts, failures = runner.run_ours(test_file, spark_py, "sc://localhost", [], 10)
            self.assertEqual(counts["rc"], 2)
            self.assertEqual(failures, [])
            logs = list(root.rglob("*.log"))
            self.assertEqual(len(logs), 1)
            self.assertIn("collection traceback", logs[0].read_text())
            self.assertIn("ImportError: dependency", logs[0].read_text())

    def test_retries_and_drift_logs_are_retained_separately(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(os.environ, {"RUST_PARITY_LOG_DIR": td}),
        ):
            spark_py = Path(td) / "python"
            test_file = spark_py / "tests/test_example.py"
            with patch.object(runner.time, "time_ns", side_effect=[1, 2, 3]):
                runner.write_test_log(test_file, spark_py, "first", False)
                runner.write_test_log(test_file, spark_py, "retry", False)
                runner.write_test_log(test_file, spark_py, "drift", True)
            self.assertEqual(
                {p.name: p.read_text() for p in Path(td).rglob("*.log")},
                {
                    "test_example.tests.1.log": "first",
                    "test_example.tests.2.log": "retry",
                    "test_example.drift.3.log": "drift",
                },
            )

    def test_timeout_preserves_partial_byte_output(self):
        with tempfile.TemporaryDirectory() as td:
            spark_py = Path(td) / "python"
            test_file = spark_py / "test_example.py"
            error = subprocess.TimeoutExpired(
                [], 10, output=b"partial output", stderr=b"partial error"
            )
            with (
                patch.dict(os.environ, {"RUST_PARITY_LOG_DIR": td, "RUST_PYSPARK_SO": "test.so"}),
                patch.object(runner.subprocess, "run", side_effect=error),
            ):
                counts, failures = runner.run_ours(test_file, spark_py, "sc://localhost", [], 10)
            self.assertTrue(counts["timeout"])
            self.assertEqual(counts["rc"], -1)
            self.assertEqual(failures, [])
            log = next(Path(td).rglob("*.log")).read_text()
            self.assertIn("partial output", log)
            self.assertIn("partial error", log)
            self.assertIn("TIMEOUT after 10s", log)


class DropinTests(unittest.TestCase):
    def _touch(self, root: Path, rel: str, text: str = "") -> Path:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_discovery_covers_the_connect_suites_minus_local_cluster_files(self):
        with tempfile.TemporaryDirectory() as td:
            spark_py = Path(td) / "python"
            for rel in (
                "pyspark/sql/tests/connect/test_parity_types.py",
                "pyspark/sql/tests/connect/arrow/test_parity_arrow_map.py",
                "pyspark/sql/tests/connect/client/test_client.py",
                "pyspark/sql/tests/connect/test_parity_resources.py",
                "pyspark/sql/tests/connect/client/test_artifact.py",
                "pyspark/sql/tests/connect/client/test_artifact_localcluster.py",
                "pyspark/ml/tests/connect/test_parity_als.py",
                "pyspark/errors/tests/connect/test_parity_traceback.py",
                "pyspark/logger/tests/connect/test_parity_logger.py",
                # Outside the scope: classic sql, resource, top-level and ml/pandas tests.
                "pyspark/sql/tests/test_dataframe.py",
                "pyspark/resource/tests/test_connect_resources.py",
                "pyspark/tests/test_context.py",
                "pyspark/pandas/tests/connect/test_parity_frame.py",
            ):
                self._touch(spark_py, rel)
            found = [p.relative_to(spark_py).as_posix() for p in runner.discover_dropin(spark_py)]
        self.assertEqual(
            found,
            [
                "pyspark/errors/tests/connect/test_parity_traceback.py",
                "pyspark/logger/tests/connect/test_parity_logger.py",
                "pyspark/ml/tests/connect/test_parity_als.py",
                "pyspark/sql/tests/connect/arrow/test_parity_arrow_map.py",
                "pyspark/sql/tests/connect/client/test_client.py",
                "pyspark/sql/tests/connect/test_parity_types.py",
            ],
        )

    def test_overlay_adds_official_files_and_never_overwrites_ours(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo_python = root / "repo" / "python"
            official = root / "spark" / "python"
            self._touch(repo_python, "pyspark/__init__.py", "ours")
            self._touch(repo_python, "pyspark/sql/tests/connect/test_own.py", "ours")
            self._touch(repo_python, "pyspark/__pycache__/x.pyc", "stale")
            self._touch(repo_python, "pyspark/_pyspark.so", "old")
            self._touch(official, "pyspark/sql/tests/connect/test_own.py", "official")
            self._touch(official, "pyspark/sql/tests/connect/test_official.py", "official")
            self._touch(official, "pyspark/sql/tests/connect/__pycache__/t.pyc", "stale")
            self._touch(official, "pyspark/ml/tests/connect/test_parity_als.py", "official")
            self._touch(official, "pyspark/tests/test_context.py", "official")
            self._touch(official, "pyspark/pandas/tests/test_frame.py", "not copied")
            so = self._touch(root, "built/_pyspark.so", "built")
            overlay = root / "overlay"
            overlay.mkdir()

            dst = runner.build_dropin_overlay(repo_python, official, so, overlay)

            self.assertEqual(dst, overlay / "python")
            self.assertEqual((dst / "pyspark/_pyspark.so").read_text(), "built")
            self.assertEqual((dst / "pyspark/__init__.py").read_text(), "ours")
            self.assertEqual((dst / "pyspark/sql/tests/connect/test_own.py").read_text(), "ours")
            self.assertEqual(
                (dst / "pyspark/sql/tests/connect/test_official.py").read_text(), "official"
            )
            self.assertEqual((dst / "pyspark/ml/tests/connect/test_parity_als.py").exists(), True)
            self.assertTrue((dst / "pyspark/tests/test_context.py").exists())
            self.assertFalse((dst / "pyspark/pandas").exists())
            self.assertFalse((dst / "pyspark/__pycache__").exists())
            self.assertFalse((dst / "pyspark/sql/tests/connect/__pycache__").exists())
            # The repo tree itself is untouched.
            self.assertEqual((repo_python / "pyspark/_pyspark.so").read_text(), "old")
            self.assertFalse((repo_python / "pyspark/sql/tests/connect/test_official.py").exists())

    def test_dropin_runs_without_the_transport_and_with_the_deselect_plugin(self):
        result = subprocess.CompletedProcess([], 0, "1 passed in 0.1s", "")
        with tempfile.TemporaryDirectory() as td:
            spark_py = Path(td) / "overlay" / "python"
            test_file = spark_py / "pyspark/sql/tests/connect/test_example.py"
            with (
                patch.dict(os.environ, {"RUST_PYSPARK_SO": "test.so"}),
                patch.object(runner.subprocess, "run", return_value=result) as run,
            ):
                runner.run_ours(
                    test_file, spark_py, "sc://localhost", ["Cls::test_a"], 10, dropin=True
                )
                runner.run_ours(
                    test_file,
                    spark_py,
                    "sc://localhost",
                    ["Cls::test_b"],
                    10,
                    select_only=True,
                    dropin=True,
                )
        deselect_call, drift_call = run.call_args_list
        argv, kwargs = deselect_call.args[0], deselect_call.kwargs
        env = kwargs["env"]
        self.assertIn("dropin_deselect_plugin", argv)
        self.assertNotIn("rust_transport_plugin", argv)
        self.assertEqual(kwargs["cwd"], str(spark_py))
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], str(spark_py))
        self.assertNotIn(str(runner.REPO / "python"), env["PYTHONPATH"].split(os.pathsep))
        self.assertEqual(env["RUST_PARITY_DESELECT"], "Cls::test_a")
        self.assertNotIn("RUST_PARITY_SELECT_ONLY", env)
        # The drift check selects only the listed tests.
        self.assertEqual(drift_call.kwargs["env"]["RUST_PARITY_SELECT_ONLY"], "Cls::test_b")

    def test_transport_mode_is_unchanged(self):
        result = subprocess.CompletedProcess([], 0, "1 passed in 0.1s", "")
        with tempfile.TemporaryDirectory() as td:
            spark_py = Path(td) / "python"
            test_file = spark_py / "pyspark/sql/tests/connect/test_example.py"
            with (
                patch.dict(os.environ, {"RUST_PYSPARK_SO": "test.so"}),
                patch.object(runner.subprocess, "run", return_value=result) as run,
            ):
                runner.run_ours(test_file, spark_py, "sc://localhost", [], 10)
        argv, kwargs = run.call_args.args[0], run.call_args.kwargs
        self.assertIn("rust_transport_plugin", argv)
        self.assertNotIn("dropin_deselect_plugin", argv)
        self.assertEqual(kwargs["env"]["RUST_PYSPARK_SO"], "test.so")

    def test_dropin_manifest_lists_no_open_gap(self):
        per_file, whole_file = runner.load_manifest(runner.DROPIN_MANIFEST)
        gaps = (
            "test_connect_session.py",
            "test_connect_context.py",
            "test_connect_error.py",
            "test_connect_column.py",
            "test_connect_cache.py",
            "test_connect_model_offloading.py",
        )
        # The one test of those files that is by design: the Rust core builds the plans.
        by_design = {
            "pyspark/sql/tests/connect/test_connect_error.py": [
                "SparkConnectErrorTests::test_recursion_handling_for_plan_logging"
            ],
        }
        for name in gaps:
            self.assertFalse(any(p.endswith(name) for p in whole_file), name)
            for path, tests in per_file.items():
                if path.endswith(name):
                    self.assertEqual(tests, by_design.get(path, []), path)
        listed = list(per_file) + list(whole_file)
        self.assertTrue(all(p.startswith(runner.DROPIN_SCOPE) for p in listed))


class Spark35LaneTests(unittest.TestCase):
    REL = "pyspark/sql/tests/connect/test_example.py"

    def _env(self, environ=None, **kwargs):
        """The environment that run_ours gives to pytest."""
        result = subprocess.CompletedProcess([], 0, "1 passed in 0.1s", "")
        with tempfile.TemporaryDirectory() as td:
            spark_py = Path(td) / "python"
            test_file = spark_py / self.REL
            environ = {"RUST_PYSPARK_SO": "test.so", **(environ or {})}
            with (
                patch.dict(os.environ, environ, clear=True),
                patch.object(runner.subprocess, "run", return_value=result) as run,
            ):
                runner.run_ours(test_file, spark_py, "sc://localhost:1", [], 10, **kwargs)
        self.assertIn(run.call_args.args[0][-1], (self.REL, f"python/{self.REL}"))
        self.assertEqual(
            Path(run.call_args.kwargs["cwd"], run.call_args.args[0][-1]).resolve(),
            test_file.resolve(),
        )
        return run.call_args.kwargs["env"]

    def test_compat_tests_are_skipped_by_default(self):
        env = self._env({"SPARK_REMOTE": "sc://other"})
        self.assertEqual(env["SPARK_SKIP_CONNECT_COMPAT_TESTS"], "1")
        self.assertEqual(env["SPARK_CONNECT_TESTING_REMOTE"], "sc://localhost:1")
        self.assertEqual(env["SPARK_REMOTE"], "sc://other")
        self.assertNotIn("PYSPARK_PYTHON", env)

    def test_run_compat_tests_removes_the_variable(self):
        env = self._env({"SPARK_SKIP_CONNECT_COMPAT_TESTS": "1"}, run_compat_tests=True)
        self.assertNotIn("SPARK_SKIP_CONNECT_COMPAT_TESTS", env)
        self.assertEqual(env["SPARK_CONNECT_TESTING_REMOTE"], "sc://localhost:1")

    def test_local_master_runs_a_server_in_the_test_process(self):
        environ = {
            "SPARK_SKIP_CONNECT_COMPAT_TESTS": "1",
            "SPARK_REMOTE": "sc://other",
            "SPARK_HOME": "/dist",
            "PYSPARK_SUBMIT_ARGS": "--jars x.jar pyspark-shell",
        }
        env = self._env(environ, local_master="local[4]")
        self.assertEqual(env["SPARK_CONNECT_TESTING_REMOTE"], "local[4]")
        self.assertNotIn("SPARK_SKIP_CONNECT_COMPAT_TESTS", env)
        self.assertNotIn("SPARK_REMOTE", env)
        self.assertEqual(env["SPARK_HOME"], "/dist")
        self.assertEqual(env["PYSPARK_SUBMIT_ARGS"], "--jars x.jar pyspark-shell")
        self.assertEqual(env["PYSPARK_PYTHON"], runner.sys.executable)

    def _main(self, *argv, counts=None, environ=None):
        """The exit code and output of main(), each file of the suite giving `counts`."""
        counts = counts or {"passed": 3, "failed": 0, "error": 0, "skipped": 1, "rc": 0}
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            for suite in ("sql", "pandas"):
                path = Path(td) / f"python/pyspark/{suite}/tests/connect/test_{suite}.py"
                path.parent.mkdir(parents=True)
                path.touch()
            with (
                patch.dict(os.environ, {"RUST_PYSPARK_SO": "x", **(environ or {})}, clear=True),
                patch.object(runner, "run_ours", return_value=(counts, [])),
                patch.object(runner.sys, "argv", ["runner", "--spark", td, *argv]),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(out),
            ):
                try:
                    code = runner.main()
                except SystemExit as e:
                    code = e.code
        return code, out.getvalue()

    def test_min_passed_fails_a_run_with_too_few_passed_tests(self):
        code, out = self._main("--min-passed", "3")
        self.assertEqual(code, 0)
        self.assertIn("Total: 3 passed, 1 skipped.", out)
        code, out = self._main("--min-passed", "4")
        self.assertEqual(code, 1)
        self.assertIn("fewer than --min-passed 4", out)

    def test_shard_and_summary_json(self):
        with tempfile.TemporaryDirectory() as out_dir:
            path = Path(out_dir) / "summary.json"
            code, out = self._main(
                "--suite", "pandas", "--shard", "1/1", "--summary-json", str(path)
            )
            self.assertEqual(code, 0)
            self.assertIn("Shard 1/1: 1 of 1 files.", out)
            summary = runner.json.loads(path.read_text())
        self.assertEqual(
            summary,
            {
                "shard": [1, 1],
                "discovered": 1,
                "files": 1,
                "passed": 3,
                "skipped": 1,
                "failures": [],
            },
        )

    def test_suite_selects_the_files(self):
        self.assertIn("test_sql.py", self._main()[1])
        out = self._main("--suite", "pandas")[1]
        self.assertIn("test_pandas.py", out)
        self.assertNotIn("test_sql.py", out)

    def test_local_master_needs_a_spark_home_and_no_remote(self):
        code, out = self._main("--local-master", "local[4]")
        self.assertEqual(code, 2)
        self.assertIn("SPARK_HOME", out)
        code, out = self._main("--local-master", "local[4]", "--remote", "sc://localhost")
        self.assertEqual(code, 2)
        self.assertIn("not allowed with", out)


AGG_SPEC = importlib.util.spec_from_file_location(
    "aggregate_parity_shards",
    Path(__file__).resolve().parents[1] / "aggregate_parity_shards.py",
)
aggregator = importlib.util.module_from_spec(AGG_SPEC)
AGG_SPEC.loader.exec_module(aggregator)


class ShardTests(unittest.TestCase):
    FILES = [
        Path(f"python/pyspark/pandas/tests/connect/{n}")
        for n in (*runner.SHARD_FILE_SECONDS, "test_a.py", "frame/test_a.py")
    ]

    def test_shards_do_not_overlap_and_cover_every_file(self):
        for n in (1, 2, 3, 4, 7):
            shards = [runner.shard_files(self.FILES, k, n) for k in range(1, n + 1)]
            ran = [f for shard in shards for f in shard]
            self.assertEqual(sorted(ran), sorted(self.FILES))
            self.assertEqual(len(ran), len(set(ran)))
            for shard in shards:
                self.assertEqual(shard, [f for f in self.FILES if f in shard])

    def test_shards_are_balanced_on_the_measured_times(self):
        cost = runner._shard_seconds
        self.assertEqual(cost(self.FILES[0]), max(runner.SHARD_FILE_SECONDS.values()))
        self.assertEqual(cost(self.FILES[-1]), runner.SHARD_DEFAULT_SECONDS)
        loads = [sum(map(cost, runner.shard_files(self.FILES, k, 4))) for k in range(1, 5)]
        self.assertLessEqual(max(loads) - min(loads), max(map(cost, self.FILES)))

    def test_parse_shard(self):
        self.assertEqual(runner.parse_shard("2/4"), (2, 4))
        for bad in ("0/4", "5/4", "1", "a/b"):
            with self.assertRaises(runner.argparse.ArgumentTypeError):
                runner.parse_shard(bad)

    def test_slow_pandas_files_get_a_larger_timeout(self):
        self.assertEqual(runner.DEFAULT_TIMEOUTS["pandas"], 600)
        for name in ("test_parity_ops_on_diff_frames.py", "test_parity_pivot.py"):
            self.assertGreater(runner.SLOW_FILE_TIMEOUTS[name], runner.DEFAULT_TIMEOUTS["pandas"])


class AggregateTests(unittest.TestCase):
    def summary(self, k, n=2, files=1, passed=3, failures=()):
        return {
            "shard": [k, n],
            "discovered": 2,
            "files": files,
            "passed": passed,
            "skipped": 1,
            "failures": list(failures),
        }

    def test_passing_shards(self):
        problems, totals = aggregator.aggregate([self.summary(1), self.summary(2)], 2, 6)
        self.assertEqual(problems, [])
        self.assertEqual(totals, {"files": 2, "passed": 6, "skipped": 2})

    def test_floor_is_over_all_shards(self):
        problems, _ = aggregator.aggregate([self.summary(1), self.summary(2)], 2, 7)
        self.assertEqual(len(problems), 1)
        self.assertIn("fewer than --min-passed 7", problems[0])

    def test_missing_shard_and_lost_files_fail(self):
        problems, _ = aggregator.aggregate([self.summary(1)], 2, 0)
        self.assertTrue(any("each shard 1..2" in p for p in problems))
        self.assertTrue(any("ran 1 files, but 2" in p for p in problems))

    def test_unexpected_failures_fail(self):
        summaries = [self.summary(1), self.summary(2, failures=["x.py::T::test"])]
        problems, _ = aggregator.aggregate(summaries, 2, 0)
        self.assertEqual(len(problems), 1)
        self.assertIn("x.py::T::test", problems[0])

    def test_main_reads_the_summaries(self):
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for k in (1, 2):
                paths.append(Path(td) / f"{k}.json")
                paths[-1].write_text(runner.json.dumps(self.summary(k)))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = aggregator.main(["--shards", "2", "--min-passed", "6", *map(str, paths)])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("2 files, 6 passed, 2 skipped", out.getvalue())


def _load_deselect_plugin():
    spec = importlib.util.spec_from_file_location(
        "dropin_deselect_plugin", Path(__file__).resolve().parents[1] / "dropin_deselect_plugin.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DropinDeselectPluginTests(unittest.TestCase):
    class _Item:
        def __init__(self, nodeid):
            self.nodeid = nodeid

    def _apply(self, env, nodeids):
        from unittest.mock import MagicMock

        plugin = _load_deselect_plugin()
        items = [self._Item(n) for n in nodeids]
        config = MagicMock()
        with patch.dict(os.environ, env, clear=False):
            for var in ("RUST_PARITY_DESELECT", "RUST_PARITY_SELECT_ONLY"):
                if var not in env:
                    os.environ.pop(var, None)
            plugin.pytest_collection_modifyitems(config, items)
        return [i.nodeid for i in items], config

    def test_deselects_suffix_and_parametrized_matches_only(self):
        nodeids = [
            "pyspark/x/test_a.py::A::test_one",
            "pyspark/x/test_a.py::A::test_one[param]",
            "pyspark/x/test_a.py::A::test_two",
            "pyspark/x/test_a.py::B::test_one_more",
        ]
        kept, config = self._apply({"RUST_PARITY_DESELECT": "A::test_one\n"}, nodeids)
        self.assertEqual(kept, [nodeids[2], nodeids[3]])
        config.hook.pytest_deselected.assert_called_once()

    def test_select_only_keeps_the_listed_tests(self):
        nodeids = ["pyspark/x/test_a.py::A::test_one", "pyspark/x/test_a.py::A::test_two"]
        kept, _ = self._apply({"RUST_PARITY_SELECT_ONLY": "A::test_two"}, nodeids)
        self.assertEqual(kept, [nodeids[1]])

    def test_no_env_keeps_everything(self):
        nodeids = ["pyspark/x/test_a.py::A::test_one"]
        kept, config = self._apply({}, nodeids)
        self.assertEqual(kept, nodeids)
        config.hook.pytest_deselected.assert_not_called()


class ParseCountsTests(unittest.TestCase):
    def counts(self, passed=0, failed=0, error=0, skipped=0):
        return {"passed": passed, "failed": failed, "error": error, "skipped": skipped}

    def test_the_summary_line_of_pytest_is_read_and_not_the_lines_after_it(self):
        # The warning of PySpark's listener bus, which its handler thread writes to stderr when
        # the session stops, after pytest's summary on stdout (connect/streaming/query.py).
        warning = (
            "/spark/python/pyspark/sql/connect/streaming/query.py:380: UserWarning: "
            "StreamingQueryListenerBus Handler thread received exception, all client side "
            "listeners are removed and handler thread is terminated. The error is: "
            "[NO_ACTIVE_SESSION] No active Spark session found. 1 error"
        )
        stdout = "..s.F\nFAILED pyspark/x/test_a.py::A::test_b - assert 1 failed\n"
        stdout += "1 failed, 3 passed, 1 skipped, 2 warnings in 12.34s\n"
        text = stdout + "\n" + warning + "\n  warnings.warn(\n"
        self.assertEqual(runner.parse_counts(text), self.counts(passed=3, failed=1, skipped=1))

    def test_the_forms_of_the_summary_line(self):
        for line, expected in [
            ("3 passed in 0.12s", self.counts(passed=3)),
            (
                "===== 1 failed, 2 passed, 3 errors in 61.00s (0:01:01) =====",
                self.counts(passed=2, failed=1, error=3),
            ),
            ("\x1b[32m1 error\x1b[0m\x1b[32m in 0.50s\x1b[0m", self.counts(error=1)),
            (
                "320 passed, 14 warnings, 5 subtests passed in 473.69s (0:07:53)",
                self.counts(passed=320),
            ),
            ("2 xfailed, 1 xpassed, 4 deselected in 0.01s", self.counts()),
            ("no tests ran in 0.01s", self.counts()),
        ]:
            with self.subTest(line=line):
                self.assertEqual(runner.parse_counts("collected\n" + line + "\n"), expected)

    def test_output_without_a_summary_line_has_no_counts(self):
        text = "ImportError while importing test module\nE   1 failed import\nThe error is: x\n"
        self.assertEqual(runner.parse_counts(text), self.counts())


if __name__ == "__main__":
    unittest.main()
