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
import json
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


class ServerTests(unittest.TestCase):
    def touch(self, root, relative, content=""):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def test_discovery_includes_every_connect_package_and_local_cluster_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            expected = [
                "pyspark/sql/tests/connect/test_parity_dataframe.py",
                "pyspark/sql/tests/connect/client/test_artifact_localcluster.py",
                "pyspark/sql/tests/connect/streaming/test_parity_streaming.py",
                "pyspark/sql/tests/connect/arrow/test_parity_arrow.py",
                "pyspark/ml/tests/connect/test_parity_pipeline.py",
                "pyspark/pandas/tests/connect/slow/test_parity_frame.py",
                "pyspark/pipelines/tests/test_spark_connect.py",
                "pyspark/pipelines/tests/test_decorators.py",
                "pyspark/errors/tests/test_connect_errors_conversion.py",
                "pyspark/sql/tests/test_connect_compatibility.py",
                "pyspark/errors/tests/connect/test_parity_traceback.py",
                "pyspark/logger/tests/connect/test_parity_logger.py",
                "pyspark/resource/tests/test_connect_resources.py",
                "pyspark/new_package/tests/connect/test_future_api.py",
            ]
            for name in expected + ["pyspark/sql/tests/test_classic.py"]:
                self.touch(root, name)
            self.assertEqual(
                [p.relative_to(root).as_posix() for p in runner.discover_server(root)],
                sorted(expected),
            )

    def test_server_uses_only_upstream_client_and_clears_inherited_selection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            test_file = root / "pyspark/sql/tests/connect/test_example.py"
            polluted = {
                "RUST_PYSPARK_SO": "wrong.so",
                "RUST_PARITY_DESELECT": "test_a",
                "RUST_PARITY_SELECT_ONLY": "test_b",
                "PYTEST_PLUGINS": "rust_transport_plugin",
                "PYTEST_ADDOPTS": "-k nothing",
                "SPARK_REMOTE": "sc://wrong:1",
                "PYTHONPATH": str(runner.REPO / "python"),
                "SPARK_CONNECT_MODE": "0",
            }
            with (
                patch.dict(os.environ, polluted),
                patch.object(
                    runner.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0, "1 passed in 0.1s", ""),
                ) as run,
            ):
                runner.run_ours(test_file, root, "sc://127.0.0.1:12345", [], 10, server=True)
            argv = run.call_args.args[0]
            env = run.call_args.kwargs["env"]
            self.assertNotIn("rust_transport_plugin", argv)
            self.assertNotIn("dropin_deselect_plugin", argv)
            self.assertEqual(env["PYTHONPATH"], str(root))
            self.assertEqual(env["SPARK_CONNECT_TESTING_REMOTE"], "sc://127.0.0.1:12345")
            self.assertEqual(env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"], "1")
            for key in polluted.keys() - {"PYTHONPATH"}:
                self.assertNotIn(key, env)

    def test_empty_collection_does_not_pass_server_compatibility(self):
        result = subprocess.CompletedProcess([], 5, "no tests ran in 0.1s", "")
        with (
            patch.object(runner.subprocess, "run", return_value=result),
            patch.dict(os.environ, {"RUST_PARITY_LOG_DIR": ""}),
        ):
            counts, _ = runner.run_ours(
                Path("/s/python/test_empty.py"),
                Path("/s/python"),
                "sc://localhost",
                [],
                10,
                server=True,
            )
        self.assertEqual(counts["rc"], 5)

    def test_server_rejects_client_manifest(self):
        with (
            patch("sys.argv", ["runner", "--server", "--spark", "/s", "--manifest", "skip.txt"]),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            runner.main()
        self.assertEqual(error.exception.code, 2)

    def test_real_pytest_failures_skips_and_collection_errors_survive_in_report(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spark = root / "spark"
            files = {
                "pyspark/sql/tests/connect/test_shared.py": "import os\ndef test_pass():\n"
                "    assert os.environ['SPARK_CONNECT_TESTING_REMOTE'] == 'sc://127.0.0.1:12345'\n"
                "    assert 'RUST_PYSPARK_SO' not in os.environ\n",
                "pyspark/ml/tests/connect/test_shared.py": "def test_fail(): assert False\n",
                "pyspark/logger/tests/connect/test_import.py": "raise ImportError('missing dependency')\n",
                "pyspark/pandas/tests/connect/test_skip.py": "import pytest\n@pytest.mark.skip(reason='upstream skip')\ndef test_skip(): pass\n",
                "pyspark/sql/tests/connect/test_parity_streaming.py": "def test_stream(): assert False\n",
            }
            for name, content in files.items():
                self.touch(spark / "python", name, content)
            report_path = root / "results.json"
            argv = [
                "runner",
                "--server",
                "--spark",
                str(spark),
                "--remote",
                "sc://127.0.0.1:12345",
                "--report",
                str(report_path),
                "--timeout",
                "20",
            ]
            with (
                patch("sys.argv", argv),
                patch.dict(
                    os.environ, {"RUST_PYSPARK_SO": "", "RUST_PARITY_LOG_DIR": str(root / "logs")}
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(runner.main(), 1)
            report = json.loads(report_path.read_text())
            self.assertEqual(report["mode"], "server")
            self.assertFalse(report["passed"])
            self.assertEqual(report["failed_files"], 3)
            self.assertEqual(report["totals"], {"passed": 1, "failed": 2, "error": 1, "skipped": 1})
            self.assertEqual({item["file"] for item in report["files"]}, set(files))
            self.assertTrue(all(item["attempts"] == 1 for item in report["files"]))
            self.assertTrue(all(not item["manifest_skipped"] for item in report["files"]))
            self.assertEqual(len(list((root / "logs").rglob("*.log"))), 5)


if __name__ == "__main__":
    unittest.main()
