#!/usr/bin/env python3
"""Parity gate: run the official Spark Connect test suite through OUR Rust client.

Now that the client is at full parity, we no longer run the reference client on every
file to compute a per-file baseline (that doubled CI time). Instead we run ONLY our
client (via the Rust transport-injection plugin, scripts/rust_transport_plugin.py) and
require every test to pass, except a checked-in manifest of *known environmental
failures* (scripts/parity_known_failures.txt) - tests the reference client also fails
in this single-node pure-Connect CI environment. Those are deselected for our run too.

Any test that fails and is NOT in the manifest is a genuine problem: either a client
regression, or a new environmental failure. Regenerate the manifest with
scripts/gen_parity_skiplist.py (which runs the reference client) to reclassify, and
commit the update if it is environmental.

Set ``RUST_PARITY_LOG_DIR`` to retain each pytest attempt (including tracebacks,
retries, drift checks, and partial output on timeout). CI uploads these logs.

Drop-in mode (``--dropin``) runs the same official files against OUR drop-in instead of
through the transport: an overlay copy of our python/ tree (with the built extension) plus
the official test packages that our tree lacks is put on PYTHONPATH, and the files run
with our own ``pyspark`` classes (DataFrame, Column, functions, readers, ...). The local
manifest is scripts/dropin_known_failures.txt. Discovery covers the Connect suites of sql,
ml, errors and logger, minus the local-cluster-only files.

Spark 3.5 (transport mode only) needs two lanes. ``--run-compat-tests`` runs the tests that
``SPARK_SKIP_CONNECT_COMPAT_TESTS`` would silently skip, against ``--remote``. ``--local-master``
is for the files that compare Connect with the classic session in the same JVM: each test process
starts its own Connect server there, of the distribution in ``SPARK_HOME`` with the jars of
``PYSPARK_SUBMIT_ARGS``. ``--min-passed`` fails the run when fewer tests than that passed, so that
new skips cannot hide a gap.

Usage:
    RUST_PYSPARK_SO=/repo/python/pyspark/_pyspark.so \
    SPARK_CONNECT_TESTING_REMOTE=sc://localhost:15002 \
    python3 scripts/run_official_tests.py --spark ~/spark-source [--jobs 1]

    RUST_PYSPARK_SO=/repo/python/pyspark/_pyspark.so \
    SPARK_CONNECT_TESTING_REMOTE=sc://localhost:15002 \
    python3 scripts/run_official_tests.py --dropin --spark ~/spark-source

    RUST_PYSPARK_SO=/repo/python/pyspark/_pyspark.so SPARK_HOME=~/spark-3.5.10-bin-hadoop3 \
    PYSPARK_SUBMIT_ARGS="--jars spark-connect_2.12-3.5.10.jar pyspark-shell" \
    python3 scripts/run_official_tests.py --spark ~/spark-3.5.10-source \
        --local-master "local[4]" --only pyspark.sql.tests.connect.test_connect_basic
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO / "scripts" / "parity_known_failures.txt"
DROPIN_MANIFEST = REPO / "scripts" / "dropin_known_failures.txt"

# Drop-in mode: the official packages copied into the overlay (only the files our tree
# lacks; ours are never overwritten), the Connect suites discovered, and the files that
# need a real multi-executor cluster (run by the local-cluster phase, not here).
DROPIN_TEST_PACKAGES = (
    "pyspark/sql/tests",
    "pyspark/ml/tests",
    "pyspark/errors/tests",
    "pyspark/logger/tests",
    "pyspark/resource/tests",
    "pyspark/tests",
)
DROPIN_SCOPE = (
    "pyspark/sql/tests/connect/",
    "pyspark/ml/tests/connect/",
    "pyspark/errors/tests/connect/",
    "pyspark/logger/tests/connect/",
)
DROPIN_LOCAL_CLUSTER_ONLY = {
    "test_artifact.py",
    "test_artifact_localcluster.py",
    "test_parity_resources.py",
}

# The only files whose failures are genuinely event-timing-driven: they wait on
# real server-pushed events (streaming query progress/listener callbacks, observed
# metrics) and can transiently exceed the per-file cap late in a long serial run on
# a resource-starved single-node server, yet pass reliably in isolation. ONLY these
# get retried; every other file is expected to be deterministic, so a
# non-deterministic client bug there fails the gate on its first occurrence instead
# of having to reproduce on every one of N attempts (which would let a 50%-flaky bug
# through most runs). Basenames, matched exactly.
FLAKY_FILES = {
    "test_parity_streaming.py",
    "test_parity_foreach_batch.py",
    "test_parity_foreach.py",
    "test_parity_listener.py",
    "test_parity_observation.py",
    # Stateful structured-streaming (transformWithState) - also event-driven.
    "test_parity_transform_with_state.py",
    "test_parity_pandas_transform_with_state.py",
}

# Files that are deterministic and pass, but are legitimately SLOW: they run many
# tests that each spawn a Python/pyarrow worker on the server, so the whole file takes
# far longer than a normal one. They are not flaky (retrying at the same cap can't help
# a file that simply needs more wall-clock), so instead of retrying them we give them a
# larger per-file timeout. Reference point: the reference client runs the full
# arrow-python-udf file (320 passed, 64 skipped) in ~120s and our client matches that
# locally; a shared CI runner is several times slower, hence the generous cap. The
# earlier whole-file TIMEOUT (p=0) was this file exceeding the 360s default, not a hang.
SLOW_FILE_TIMEOUTS = {
    "test_parity_arrow_python_udf.py": 1200,
    # 387 tests, most with a Python worker on the server: 145-204 s on CI runners, 466 s on a
    # loaded machine, so the 360 s default leaves little margin.
    "test_parity_udtf.py": 1200,
    # Spark 3.5.10 pandas-on-Spark (--suite pandas): 345-360 s each on CI runners, at the 360 s
    # default, where ops_on_diff_frames timed out (whole file p=0).
    "test_parity_ops_on_diff_frames.py": 1200,
    "test_parity_ops_on_diff_frames_groupby.py": 1200,
    "test_parity_pivot.py": 1200,
}

# The per-file timeout when --timeout is not given, by suite: the pandas files are slower
# (many take 1-4 min on a CI runner).
DEFAULT_TIMEOUTS = {"sql": 360, "pandas": 600}

# Measured seconds per file of the Spark 3.5.10 pandas suite on a CI runner (run 50647500739),
# for the files of 60 s or more, by path under tests/connect/ (basenames repeat across its
# subdirectories); --shard balances on them, with SHARD_DEFAULT_SECONDS for every
# other file. Only balance depends on them: a missing or stale entry never drops a file.
SHARD_FILE_SECONDS = {
    "test_parity_ops_on_diff_frames.py": 360,
    "test_parity_ops_on_diff_frames_groupby.py": 351,
    "computation/test_parity_pivot.py": 345,
    "indexes/test_parity_datetime.py": 235,
    "indexes/test_parity_base.py": 209,
    "test_parity_resample.py": 190,
    "test_parity_reshape.py": 184,
    "data_type_ops/test_parity_num_arithmetic.py": 175,
    "test_parity_stats.py": 116,
    "test_parity_ewm.py": 115,
    "test_parity_expanding.py": 102,
    "groupby/test_parity_describe.py": 100,
    "diff_frames_ops/test_parity_dot_series.py": 99,
    "diff_frames_ops/test_parity_dot_frame.py": 99,
    "frame/test_parity_take.py": 97,
    "test_parity_rolling.py": 93,
    "test_parity_ops_on_diff_frames_groupby_expanding.py": 91,
    "data_type_ops/test_parity_boolean_ops.py": 91,
    "computation/test_parity_missing_data.py": 86,
    "groupby/test_parity_stat.py": 77,
    "frame/test_parity_reshaping.py": 74,
    "series/test_parity_arg_ops.py": 71,
    "computation/test_parity_corrwith.py": 70,
    "groupby/test_parity_head_tail.py": 68,
    "groupby/test_parity_apply_func.py": 68,
    "test_parity_namespace.py": 65,
    "groupby/test_parity_groupby.py": 63,
    "diff_frames_ops/test_parity_index.py": 60,
}
SHARD_DEFAULT_SECONDS = 20


def parse_shard(text: str) -> tuple[int, int]:
    """Parse ``K/N`` (1 <= K <= N) into ``(K, N)``."""
    m = re.fullmatch(r"(\d+)/(\d+)", text.strip())
    if not m or not 1 <= int(m.group(1)) <= int(m.group(2)):
        raise argparse.ArgumentTypeError(f"--shard must be K/N with 1 <= K <= N, not {text!r}")
    return int(m.group(1)), int(m.group(2))


def _shard_seconds(f: Path) -> int:
    """The measured seconds of a test file, by its path under tests/connect/."""
    path = f.as_posix()
    i = path.rfind("/tests/connect/")
    key = path[i + len("/tests/connect/") :] if i >= 0 else f.name
    return SHARD_FILE_SECONDS.get(key, SHARD_DEFAULT_SECONDS)


def shard_files(files: list[Path], k: int, n: int) -> list[Path]:
    """The files of shard ``k`` of ``n``: longest first, each to the least-loaded shard.

    Deterministic for the same file list, so the shards of one run never overlap and together
    hold every file. The result keeps discovery order.
    """
    loads = [0] * n
    owner: dict[Path, int] = {}
    for f in sorted(files, key=lambda f: (-_shard_seconds(f), str(f))):
        i = min(range(n), key=lambda j: (loads[j], j))
        owner[f] = i
        loads[i] += _shard_seconds(f)
    return [f for f in files if owner[f] == k - 1]


_FAIL_RE = re.compile(r"^(?:FAILED|ERROR)\s+(\S+)")
# NB: pytest pluralizes "error" -> "errors" in the summary; `error\b` would miss it
# (no word boundary between "r" and "s"), so match an optional trailing "s".
_COUNT_RE = {
    k: re.compile(rf"(\d+) {k}{'s?' if k == 'error' else ''}\b")
    for k in ("passed", "failed", "error", "skipped")
}
# pytest's summary line: its counts ("1 failed, 2 passed, 3 warnings", "5 subtests passed") or
# "no tests ran", the duration, and the "=" rule around it unless -q drops it.
_SUMMARY_RE = re.compile(
    r"^=*\s*((?:\d+ [a-z ]+?)(?:, \d+ [a-z ]+?)*|no tests ran)"
    r" in \d+(?:\.\d+)?s(?: \(\d+:\d{2}:\d{2}\))?\s*=*$"
)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


# The test files that --suite discovers.
SUITE_SCOPE = {
    "sql": "/sql/tests/connect/",
    "pandas": "/pandas/tests/connect/",
}


def discover(spark_py: Path, suite: str = "sql"):
    # By default scoped to sql/tests/connect (mirrors gen_parity_skiplist and the old gate): the
    # ml/pandas connect suites need extra deps (torch, sklearn, ...) CI does not install.
    out = []
    for p in sorted(spark_py.rglob("test_*.py")):
        if SUITE_SCOPE[suite] in str(p).replace(os.sep, "/"):
            out.append(p)
    return out


def discover_dropin(spark_py: Path):
    """The official Connect suites of sql, ml, errors and logger, for the drop-in run."""
    out = []
    for p in sorted(spark_py.rglob("test_*.py")):
        rel = p.relative_to(spark_py).as_posix()
        if not rel.startswith(DROPIN_SCOPE):
            continue
        if p.name in DROPIN_LOCAL_CLUSTER_ONLY:
            continue
        out.append(p)
    return out


def build_dropin_overlay(repo_python: Path, spark_py: Path, so: Path, root: Path) -> Path:
    """Build ``root/python``: our python/ tree, the built extension, and the official test packages.

    Official files are copied only where our tree has no file of that path, so none of our
    own files are overwritten. Returns the overlay's ``python`` dir (the new spark_py).
    """
    dst = root / "python"
    shutil.copytree(
        repo_python,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )
    shutil.copy2(so, dst / "pyspark" / "_pyspark.so")
    for pkg in DROPIN_TEST_PACKAGES:
        for src in sorted((spark_py / pkg).rglob("*")):
            if src.is_dir() or "__pycache__" in src.parts or src.suffix == ".pyc":
                continue
            target = dst / src.relative_to(spark_py)
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
    return dst


def resolve_only(spec: str, spark_py: Path):
    """Resolve a comma-separated `--only` list to explicit test-file Paths under spark_py.

    Accepts either a dotted module name the way Apache's `./python/run-tests --testnames`
    does (`pyspark.resource.tests.test_connect_resources`) or a file path relative to
    spark_py (`pyspark/sql/tests/connect/client/test_artifact.py`). This is how the
    local-cluster phase runs a fixed set of resource/artifact tests, including
    `pyspark.resource.tests.test_connect_resources`, which lives outside the
    `sql/tests/connect/` scope `discover()` walks.
    """
    out = []
    for name in spec.split(","):
        name = name.strip()
        if not name:
            continue
        if name.endswith(".py"):
            out.append(spark_py / name)
        else:
            out.append(spark_py.joinpath(*name.split(".")).with_suffix(".py"))
    return out


def load_manifest(path: Path):
    """Return (per_file_deselect, whole_file_skip).

    per_file_deselect maps a file-relative path -> list of "Class::test" suffixes to
    deselect; whole_file_skip is the set of file-relative paths to skip entirely
    (manifest entries with no "::", i.e. the reference could not even run the file).
    """
    per_file, whole_file = {}, set()
    if not path.exists():
        return per_file, whole_file
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "::" in line:
            relpath, suffix = line.split("::", 1)
            per_file.setdefault(relpath, []).append(suffix)
        else:
            whole_file.add(line)
    return per_file, whole_file


def parse_counts(text: str):
    """The counts of pytest's last summary line in `text`, such as "3 passed, 1 skipped in
    0.12s" (of -q) or "==== 1 failed, 2 passed in 61.00s (0:01:01) ====", or zeros without
    one. Only that line is read: the output also has other lines with these words, such as
    the warning of PySpark's listener bus ("... The error is: ...") on stderr after it."""
    c = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    for line in reversed(text.strip().splitlines()):
        summary = _SUMMARY_RE.match(_ANSI_RE.sub("", line).strip())
        if summary:
            for k, rx in _COUNT_RE.items():
                m = rx.search(summary.group(1))
                if m:
                    c[k] = int(m.group(1))
            break
    return c


def write_test_log(test_file: Path, spark_py: Path, text: str, select_only: bool):
    """Keep pytest diagnostics, including each retry and manifest drift attempt."""
    root = os.environ.get("RUST_PARITY_LOG_DIR")
    if not root:
        return
    relative = test_file.relative_to(spark_py)
    mode = "drift" if select_only else "tests"
    path = Path(root) / relative.parent / f"{relative.stem}.{mode}.{time.time_ns()}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run_ours(
    test_file: Path,
    spark_py: Path,
    remote: str,
    deselect,
    timeout: int,
    select_only=False,
    dropin=False,
    run_compat_tests=False,
    local_master=None,
):
    env = dict(os.environ)
    # A fixed hash seed, as the default seed of a pyspark.ml estimator is
    # hash(type(self).__name__) (HasSeed): with a random one, the random k-fold split of
    # CrossValidator differs per run, and in about 7% of the runs the official
    # test_crossvalidator_with_random_forest_classifier trains a fold on one label and fails,
    # for the reference client as for ours.
    env["PYTHONHASHSEED"] = "0"
    env["SPARK_CONNECT_TESTING_REMOTE"] = local_master or remote
    env["SPARK_TESTING"] = "1"
    if dropin:
        # The drop-in itself: no transport. scripts/ is on the path only for the deselect
        # plugin; spark_py (the overlay) comes first, so our pyspark is the one imported.
        # The variable is removed, not set: the drop-in's is_remote_only() is True without
        # it (python/pyspark/util.py), and the official test_parity_udtf.py skips its Arrow
        # UDTF suite whenever it is set. The workflow sets it for the Spark server process.
        env.pop("SPARK_SKIP_CONNECT_COMPAT_TESTS", None)
        env["PYTHONPATH"] = os.pathsep.join([str(spark_py), str(REPO / "scripts")])
        plugin = "dropin_deselect_plugin"
    else:
        # Transport mode runs the reference pyspark (its tree has pyspark/core/). The base
        # classes of the official connect tests (pyspark/testing/connectutils.py, setUpClass)
        # build a classic session unless is_remote_only() is True, which this variable forces;
        # without it they error at setup.
        # --run-compat-tests removes it instead, for Spark 3.5: its base classes do not need it,
        # and hundreds of its tests skip themselves whenever it is set.
        if run_compat_tests or local_master:
            env.pop("SPARK_SKIP_CONNECT_COMPAT_TESTS", None)
        else:
            env["SPARK_SKIP_CONNECT_COMPAT_TESTS"] = "1"
        if local_master:
            # The test process starts a classic session with the Connect plugin, which these
            # would turn into a client of another server; its workers run this interpreter.
            env.pop("SPARK_REMOTE", None)
            env.pop("SPARK_CONNECT_MODE_ENABLED", None)
            env.setdefault("PYSPARK_PYTHON", sys.executable)
            env.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        env["PYTHONPATH"] = os.pathsep.join([str(REPO / "scripts"), str(spark_py)])
        env["RUST_PYSPARK_SO"] = os.environ["RUST_PYSPARK_SO"]
        plugin = "rust_transport_plugin"
    # Deselection is done by the transport plugin (pytest_collection_modifyitems) via
    # this env var - matching node-id *suffixes* - rather than pytest's own --deselect.
    # --deselect compares against a node id relative to pytest's rootdir, which differs
    # between a Spark *dist* (rootdir = python/, id = `pyspark/...`) and a *source clone*
    # (rootdir may be the repo root, id = `python/pyspark/...`); an absolute or wrong-
    # prefix path silently matches nothing and voids the whole manifest. Suffix matching
    # in the plugin is rootdir-independent. Run from spark_py (as Apache's ./python/
    # run-tests does) with the file passed relative to it.
    # With a local server, run from the root of the Spark tree, as Apache's script does: there
    # `python/test_support/...`, which the tests give to open() and to the server, exists.
    cwd = spark_py.parent if local_master else spark_py
    rel_file = test_file.relative_to(cwd).as_posix()
    # select_only: run ONLY the listed tests (the drift check); otherwise deselect them.
    env["RUST_PARITY_SELECT_ONLY" if select_only else "RUST_PARITY_DESELECT"] = "\n".join(deselect)
    args = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rfE",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        "-p",
        plugin,
    ]
    args.append(rel_file)
    try:
        r = subprocess.run(
            args, env=env, cwd=str(cwd), capture_output=True, text=True, timeout=timeout
        )
        text = r.stdout + "\n" + r.stderr
    except subprocess.TimeoutExpired as exc:

        def decoded(value):
            return (
                value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""
            )

        text = decoded(exc.stdout) + "\n" + decoded(exc.stderr) + f"\nTIMEOUT after {timeout}s\n"
        write_test_log(test_file, spark_py, text, select_only)
        return {"passed": 0, "failed": 0, "error": 0, "skipped": 0, "timeout": True, "rc": -1}, []
    write_test_log(test_file, spark_py, text, select_only)
    counts = parse_counts(text)
    # Gate on pytest's exit code, NOT just the scraped summary: a plugin/extension load
    # failure, collection/import error, or mid-file crash exits nonzero with NO summary
    # line, which would otherwise parse as all-zeros and score the file (and the whole
    # gate) a vacuous "ok" while testing nothing. pytest exit codes: 0=all passed,
    # 1=tests failed, 2=interrupted, 3=internal error, 4=usage error, 5=no tests
    # collected. 5 is fine here (a fully-deselected file legitimately collects nothing).
    counts["rc"] = 0 if r.returncode == 5 else r.returncode
    failed_ids = [
        m.group(1) for m in map(_FAIL_RE.match, (ln.strip() for ln in text.splitlines())) if m
    ]
    return counts, failed_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spark", required=True, help="Spark source tree (has python/)")
    server = ap.add_mutually_exclusive_group()
    server.add_argument(
        "--remote", default=os.environ.get("SPARK_CONNECT_TESTING_REMOTE", "sc://localhost:15002")
    )
    server.add_argument(
        "--local-master",
        default=None,
        metavar="MASTER",
        help="Run without a server: each test process starts its own Connect server, with this "
        'Spark master (e.g. "local[4]"), in its own JVM. Takes the distribution from SPARK_HOME '
        "and the spark-connect jar from PYSPARK_SUBMIT_ARGS. Implies --run-compat-tests.",
    )
    ap.add_argument(
        "--run-compat-tests",
        action="store_true",
        help="Do not set SPARK_SKIP_CONNECT_COMPAT_TESTS (and remove it from the environment): "
        "in Spark 3.5 hundreds of Connect tests skip themselves when it is set.",
    )
    ap.add_argument(
        "--suite",
        choices=sorted(SUITE_SCOPE),
        default="sql",
        help="The official Connect suite to discover: sql/tests/connect (default) or "
        "pandas/tests/connect.",
    )
    ap.add_argument(
        "--min-passed",
        type=int,
        default=0,
        metavar="N",
        help="Fail if fewer than N tests passed in total, so that tests that are skipped or no "
        "longer discovered cannot go unnoticed.",
    )
    ap.add_argument(
        "--dropin",
        action="store_true",
        help="Run the official Connect suites (sql, ml, errors, logger) against OUR drop-in "
        "(an overlay of our python/ tree with the built extension and the official test "
        "files) instead of through the Rust transport. Uses scripts/dropin_known_failures.txt "
        "unless --manifest is given.",
    )
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Per-file timeout in seconds (default: 360, or 600 with --suite pandas); "
        "SLOW_FILE_TIMEOUTS raises it for known slow files.",
    )
    ap.add_argument(
        "--shard",
        type=parse_shard,
        default=None,
        metavar="K/N",
        help="Run only shard K of N of the discovered files (balanced on SHARD_FILE_SECONDS), "
        "for running the suite on N machines at once. Combine with --summary-json and "
        "scripts/aggregate_parity_shards.py, which checks the floor over every shard.",
    )
    ap.add_argument(
        "--summary-json",
        default=None,
        metavar="PATH",
        help="Write the run's counts and unexpected failures to PATH as JSON.",
    )
    ap.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Max extra attempts for the event-timing-driven files ONLY (see "
        "FLAKY_FILES): the streaming-query-listener/observation tests wait on real "
        "server-pushed events and can transiently exceed the per-file cap late in a "
        "long serial run on a resource-starved single-node server, yet pass reliably "
        "in isolation. All other files are treated as deterministic and get zero "
        "retries, so a non-deterministic client bug there is not masked by re-running.",
    )
    ap.add_argument(
        "--no-drift-check",
        action="store_true",
        help="Skip the post-run check that re-runs skiplisted tests to report any that "
        "now pass (candidates to remove from the manifest).",
    )
    ap.add_argument(
        "--only",
        default="",
        help="Run ONLY this comma-separated list of tests instead of discovering the "
        "whole sql/tests/connect suite. Each entry is a dotted module name (like "
        "Apache's run-tests --testnames, e.g. "
        "pyspark.resource.tests.test_connect_resources) or a spark_py-relative .py path. "
        "Used by the local-cluster phase to run the resource/artifact tests, which need "
        "a real multi-executor cluster.",
    )
    ap.add_argument(
        "--exclude",
        default="",
        help="Comma-separated test-file basenames to drop from discovery (e.g. the "
        "resource/artifact files that only run in the local-cluster phase). Ignored "
        "when --only is set.",
    )
    args = ap.parse_args()
    if args.timeout is None:
        args.timeout = DEFAULT_TIMEOUTS[args.suite]
    if args.dropin and (args.local_master or args.suite != "sql"):
        ap.error("--dropin cannot be combined with --local-master or --suite")
    if args.local_master and not os.path.isfile(
        os.path.join(os.environ.get("SPARK_HOME", ""), "bin", "spark-submit")
    ):
        ap.error(
            "--local-master needs SPARK_HOME to be a Spark distribution (with bin/spark-submit)"
        )

    if not os.environ.get("RUST_PYSPARK_SO"):
        print("!! set RUST_PYSPARK_SO to the built extension")
        return 2
    official_py = Path(os.path.expanduser(args.spark)) / "python"
    manifest = (
        Path(args.manifest)
        if args.manifest
        else (DROPIN_MANIFEST if args.dropin else DEFAULT_MANIFEST)
    )
    overlay = None
    if args.dropin:
        # The drop-in runs from an overlay (a scratch copy), so the repo tree is never
        # touched by the official test files. Removed when the run ends.
        overlay = Path(tempfile.mkdtemp(prefix="dropin-overlay-"))
        spark_py = build_dropin_overlay(
            REPO / "python", official_py, Path(os.environ["RUST_PYSPARK_SO"]), overlay
        )
        print(f"Drop-in overlay: {spark_py}", flush=True)
    else:
        spark_py = official_py
    try:
        return _run(args, spark_py, manifest)
    finally:
        if overlay is not None:
            shutil.rmtree(overlay, ignore_errors=True)


def _run(args, spark_py: Path, manifest: Path):
    if args.only:
        files = resolve_only(args.only, spark_py)
        missing = [f for f in files if not f.exists()]
        if missing:
            print("!! --only test file(s) not found:", *(str(m) for m in missing))
            return 2
    elif args.dropin:
        files = discover_dropin(spark_py)
        if args.exclude:
            drop = {x.strip() for x in args.exclude.split(",") if x.strip()}
            files = [f for f in files if f.name not in drop]
    else:
        files = discover(spark_py, args.suite)
        if args.exclude:
            drop = {x.strip() for x in args.exclude.split(",") if x.strip()}
            files = [f for f in files if f.name not in drop]
    if not files:
        print("!! no connect test files found under", spark_py)
        return 2
    discovered = len(files)
    if args.shard:
        k, n = args.shard
        files = shard_files(files, k, n)
        print(f"Shard {k}/{n}: {len(files)} of {discovered} files.", flush=True)

    # Every run (tests, retries, drift check) goes through the same runner, in the mode.
    run = functools.partial(
        run_ours,
        dropin=args.dropin,
        run_compat_tests=args.run_compat_tests,
        local_master=args.local_master,
    )

    per_file, whole_file = load_manifest(manifest)
    n_skip = sum(len(v) for v in per_file.values())
    print(
        f"Discovered {len(files)} connect test files; manifest skips "
        f"{n_skip} tests + {len(whole_file)} whole files.\n",
        flush=True,
    )

    def is_bad(counts):
        # A file failed if pytest exited nonzero (covers failures, errors, collection/
        # plugin/usage errors, crashes - even when no summary line is printed), it timed
        # out, or the scraped counts show failures/errors (defense in depth).
        return bool(
            counts.get("rc", 0)
            or counts.get("timeout")
            or counts.get("failed", 0)
            or counts.get("error", 0)
        )

    def work(tf: Path):
        rel = tf.relative_to(spark_py).as_posix()
        if rel in whole_file:
            return tf.name, None, [], True, 1  # skipped whole file
        deselect = per_file.get(rel, [])
        # Slow-but-deterministic files get a larger per-file timeout (see
        # SLOW_FILE_TIMEOUTS); everything else uses the default cap.
        file_timeout = max(SLOW_FILE_TIMEOUTS.get(tf.name, 0), args.timeout)
        counts, failed_ids = run(tf, spark_py, args.remote, deselect, file_timeout)
        # Retry ONLY the event-timing-driven files (see FLAKY_FILES): for them a flake
        # clears on a fresh run while a genuine failure persists. Deterministic files
        # are NOT retried, so a non-deterministic bug there surfaces immediately rather
        # than needing to reproduce on every attempt.
        retries = args.retries if tf.name in FLAKY_FILES else 0
        attempts = 1
        while is_bad(counts) and attempts <= retries:
            attempts += 1
            counts, failed_ids = run(tf, spark_py, args.remote, deselect, file_timeout)
        return tf.name, counts, failed_ids, False, attempts

    failures = []  # (file, [nodeids])
    done = 0
    total_passed = total_skipped = 0
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs))
    for name, counts, failed_ids, skipped_file, attempts in ex.map(work, files):
        done += 1
        if skipped_file:
            print(f"[{done}/{len(files)}] skip(env)  {name}", flush=True)
            continue
        total_passed += counts["passed"]
        total_skipped += counts["skipped"]
        bad = is_bad(counts)
        tag = "FAIL" if bad else "ok"
        retry_note = f" (after {attempts} attempts)" if attempts > 1 else ""
        rc = counts.get("rc", 0)
        # Surface a nonzero exit with no failures/errors (e.g. plugin load / collection
        # error, exit 4/2/3) so a vacuous "no summary line" run is not mistaken for ok.
        rc_note = f" rc={rc}" if rc and not (counts.get("failed") or counts.get("error")) else ""
        print(
            f"[{done}/{len(files)}] {tag:<10} {name:<48} "
            f"p={counts['passed']} f={counts['failed']} e={counts['error']} "
            f"skip={counts['skipped']}"
            + (" TIMEOUT" if counts.get("timeout") else "")
            + rc_note
            + retry_note,
            flush=True,
        )
        if bad:
            failures.append((name, failed_ids or [f"<no summary; pytest rc={rc}>"]))
    ex.shutdown()

    # Drift check: re-run the skiplisted tests (selecting ONLY them) and report any
    # that now PASS. Without this the manifest can only rot toward less coverage - a
    # test stays skipped forever and a later regression in a skiplisted area is
    # invisible. This never fails the gate (a genuine environmental skip keeps
    # failing here); it only surfaces entries to remove so the list stays honest.
    if not args.no_drift_check:
        now_passing = []
        files_by_rel = {tf.relative_to(spark_py).as_posix(): tf for tf in files}
        for rel, suffixes in sorted(per_file.items()):
            tf = files_by_rel.get(rel)
            if tf is None:
                continue
            counts, _ = run(tf, spark_py, args.remote, suffixes, args.timeout, select_only=True)
            # All selected tests passed (some ran, and pytest exited clean).
            if counts.get("passed", 0) and not is_bad(counts):
                now_passing.append((rel, counts.get("passed", 0), counts.get("skipped", 0)))
        if now_passing:
            print(
                "\nDrift check: skiplisted tests that now PASS (candidates to remove "
                f"from\nscripts/{manifest.name} so the gate exercises them):"
            )
            for rel, npass, nskip in now_passing:
                print(f"  {rel}: {npass} passed, {nskip} skipped")

    print(f"\nTotal: {total_passed} passed, {total_skipped} skipped.")
    too_few = total_passed < args.min_passed
    if too_few:
        print(
            f"!! only {total_passed} tests passed, fewer than --min-passed {args.min_passed}: "
            "tests fail, are skipped, or are no longer discovered."
        )
    print(f"{len(failures)} file(s) with unexpected failures out of {len(files)}.")
    if failures:
        print(
            "\nUnexpected failures (a regression, or a new environmental failure to add\n"
            f"to scripts/{manifest.name} via scripts/gen_parity_skiplist.py):"
        )
        for _name, ids in failures:
            for nid in ids:
                print(f"  {nid}")
    if args.summary_json:
        summary = {
            "shard": list(args.shard) if args.shard else None,
            "discovered": discovered,
            "files": len(files),
            "passed": total_passed,
            "skipped": total_skipped,
            "failures": [nid for _name, ids in failures for nid in ids],
        }
        Path(args.summary_json).write_text(json.dumps(summary, indent=2) + "\n")
    return 1 if failures or too_few else 0


if __name__ == "__main__":
    raise SystemExit(main())
