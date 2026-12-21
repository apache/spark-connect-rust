<!-- SPDX-License-Identifier: Apache-2.0 -->

# CI/CD Strategy

This document describes the GitHub Actions CI pipeline for the Spark Connect Rust Client, a
Rust-backed drop-in replacement for the PySpark Spark Connect client.

## Overview

The CI consists of these main workflows:

1. **Rust CI** (`.github/workflows/rust.yml`) - Build and test the pure-Rust crates
2. **Python Connect Parity** (`.github/workflows/build_python_connect.yml`) - Build the Rust
   extension and run the official Spark 4.3.0 Connect test suites through it against a live server
3. **Release wheel build checks** (`.github/workflows/wheel-build-checks.yml`) - Build Linux aarch64
   and macOS universal2 wheels using the release recipe
4. **Coverage** (`.github/workflows/coverage.yml`) - Rust and Python coverage, with regression
   floors
5. **Experimental server frontend** (`.github/workflows/server-frontend.yml`) - Test the
   optional Rust protocol frontend with stable Rust and MSRV 1.88
6. **Experimental JVM server** (`.github/workflows/native-server.yml`) - Test and package
   the JNI adapter on native Linux and macOS runners, with a pinned Spark JNI smoke test

The other workflows are `lint.yml` (rustfmt, clippy, rustdoc, ruff), `generated-drift.yml`,
`vendor-drift.yml`, `docs.yml`, `pandas-parity.yml`,
`pipelines-parity.yml` and `release.yml`.

Most workflows run on pushes and pull requests targeting `master` and `branch-*`. Several also
accept manual dispatch. `docs.yml`, `native-server.yml`, `wheel-build-checks.yml` and
`server-frontend.yml` filter push and pull-request runs to matching paths. The release wheel
build checks cover packaged Python sources, protocol definitions, dependencies and build
configuration. `release.yml` runs on a schedule and on
manual dispatch.

## Rust CI (`rust.yml`)

**Status**: Expected to be fully green.

This workflow validates the pure-Rust implementation:

- **Build**: `cargo build --release` builds the workspace `default-members`
  (`apache-spark-connect-proto`, `apache-spark-connect-core`, `apache-spark-connect`,
  `apache-spark-connect-macros` and `apache-spark-connect-build`). `pyspark-rs` is not a
  default member, so the Python workflows build it separately.
- **Test**: Runs `cargo test` on `apache-spark-connect` and `apache-spark-connect-core`, then on
  `apache-spark-connect-proto` on its own, whose prost has its limit of 100 nested messages there
  (the tests of the crates before lift it), then builds and tests `apache-spark-connect` with the
  `datafusion,polars` features
- **No-stub audit**: Runs `scripts/audit_no_stubs.sh` to enforce the "100% coverage, zero stubs"
  rule (see [Design notes](architecture.md))
- **Warnings**: The workflow sets `RUSTFLAGS` to `-D warnings`

### Key steps

1. Checkout
2. Install Rust (stable channel, minimal profile) with caching
3. Install system dependencies (protobuf-compiler)
4. Build the default members
5. Test `apache-spark-connect` and `apache-spark-connect-core`, then build and test with
   `datafusion,polars`
6. Audit for placeholder/deferred markers

The same workflow has four more jobs:

- **pyspark-rs unit tests**: `cargo test -p pyspark-rs --lib`, with Python 3.11. The extension is
  not a default member, and its `pyo3` has the `extension-module` feature, which leaves libpython
  unlinked, so the step links the test binary with the libpython of that Python.
- **Core transport tests (aarch64 Linux)** (`ubuntu-24.04-arm`, 20-minute limit): runs
  `cargo test --locked -p apache-spark-connect-core --release --lib` for `aarch64-unknown-linux-gnu`
- **WASM UDF feature**: installs the `wasm32-unknown-unknown` and `wasm32-wasip1` targets and the
  Python packages `cloudpickle`, `pyspark`, `wasmtime` and `pyarrow`. It runs the `wasm-udf` feature
  tests, builds the WASM examples, and runs the ignored tests that pack a UDF (`packer_produces` and
  `to_expression_takes_any_columns`) and the WASM runner tests of `tests/wasm-udf` and
  `tests/wasm-udf-wasi`.
- **Minimum supported Rust**: `cargo +1.88 check --locked` on the published crates, with
  `RUSTFLAGS` cleared

This job should always pass; failures indicate incomplete implementation or test regressions.

## Experimental server frontend (`server-frontend.yml`)

This focused workflow runs on frontend, protocol, client and core crate changes,
as well as workspace manifest, lockfile, Cargo configuration, toolchain and
workflow changes. Each stable Rust and Rust 1.88.0 job has a 45-minute limit,
runs `cargo test --locked -p spark-connect-server`,
and checks the protocol crate with its `server` feature both off and on.
The existing workspace lint job covers the frontend with its pinned Rust toolchain;
test jobs do not promote warnings from a floating or older compiler to errors.
Ubuntu 24.04 supplies a protobuf compiler with
proto3 optional support. Tests use injected engine fixtures and require no execution backend;
they cover frontend protocol behavior rather than Spark execution compatibility.

## Python Connect Parity (`build_python_connect.yml`)

**Status**: Gating. The parity and drop-in jobs pass only when every test that runs passes, except
the entries in their known-failures manifests.

This workflow builds the Rust extension (`pyspark-rs`, a PyO3 module) and runs the official Apache
Spark 4.3.0 Connect test suites against it. Its four jobs are:

- `connect-parity` ("Connect parity"): the official `sql/tests/connect` files, run through our Rust
  transport against a Spark 4.3.0 server
- `connect-dropin` ("Connect drop-in"): the official Connect suites of `sql`, `ml`, `errors` and
  `logger`, run against our drop-in package
- `connect-e2e` ("Rust behavioral e2e"): the Rust `e2e_*` tests and the WASM UDF tests, against a
  second server with reattach settings
- `connect-benchmark` ("E2E benchmark vs reference"): `scripts/benchmark_e2e.py`, comparing our
  client with the pip-installed `pyspark==4.3.0`

### Strategy

Every job runs Python 3.11 and JDK 17 (Temurin). The parity job is a matrix with that single entry.
The Spark version is pinned by `SPARK_VERSION: "4.3.0"`, and the test files come from the `v4.3.0`
tag.

**Expected behavior**:
- Each failure outside the manifest is a gap in parity or a regression. Fix the client. If the
  failure is environmental, add it to `scripts/parity_known_failures.txt`, regenerated with
  `scripts/gen_parity_skiplist.py`.
- `scripts/dropin_known_failures.txt` holds only by-design and environmental entries
- Only the event-timing-driven streaming files are retried (see
  [official-tests.md](official-tests.md)). A failure elsewhere fails on its first occurrence.
- The parity run reports manifest entries that now pass, so the manifest can shrink

### Key steps

#### 1. Setup
- Check out the repository
- Set up Python 3.11 (pip cache) and JDK 17 (Temurin)
- Install Rust (stable, minimal profile) and cache cargo
- Install system dependencies (protobuf-compiler)

#### 2. Build the extension
```bash
cargo build -p pyspark-rs --release
cp target/release/lib_pyspark.so python/pyspark/_pyspark.so
```
The extension is copied into `python/pyspark/`, so `./python` is a working package. No wheel is
built or installed, because the reference `pyspark` and ours both own the `pyspark` namespace.

#### 3. Install dependencies
```bash
python -m pip install pytest 'pandas>=2.2,<3.0' pyarrow numpy grpcio grpcio-status \
  googleapis-common-protos cloudpickle zstandard py4j 'plotly<6.0.0' graphviz==0.20.3
```
The drop-in job installs the same list. The workflow comments give the reason for the
pandas 2.x pin: Spark 4.3's tests and Python workers do not fully support pandas 3.x yet, as
PySpark 4.3.0 warns.

#### 4. Download & start Spark Connect server (4.3.0)
- Downloads the official Spark 4.3.0 binary distribution with the Connect server bundled
  (`spark-4.3.0-bin-hadoop3-connect.tgz`) into `~/spark-dist`, cached under the key of
  `SPARK_VERSION`, with `scripts/download_spark_dist.sh`: from the Apache CDN (`dlcdn.apache.org`),
  or else from archive.apache.org, which keeps every release but can be slow
- Starts the server with `--driver-memory 3g` and
  `spark.sql.session.localRelationSizeLimit=1073741824` on `sc://localhost:15002`
- Waits for readiness (a `/dev/tcp` port check, up to 90 seconds)

#### 5. Clone Apache Spark test suite
- Clones Apache Spark at tag `v4.3.0` (`--depth 1`) into `~/spark-source`, cached

#### 6. Run the parity gate
```bash
RUST_PYSPARK_SO=$PWD/python/pyspark/_pyspark.so \
python scripts/run_official_tests.py \
  --spark ~/spark-source \
  --remote sc://localhost:15002 \
  --jobs 1 \
  --exclude "test_artifact.py,test_artifact_localcluster.py,test_parity_resources.py"
```

The runner injects our Rust transport into the official test files (see
[official-tests.md](official-tests.md)). Its first step is a guard that fails when a
`python/tests/test_*_e2e.py` file is in no workflow's pytest list: it reads the pytest commands of
the workflows, and not their comments. The same job then:
- runs the drop-in-facing live-server pytest files under `python/tests`
  (`test_proto_rust_offline.py`, `test_arrow_e2e.py`, `test_dropin_e2e.py` and the ML e2e files)
  in a virtual environment of only the drop-in's dependencies (pandas, pyarrow, numpy, pyyaml),
  pytest and plotly, without protobuf, so that `pyspark.sql.connect.proto` is the Rust protobuf
  runtime; `-rs` lists each skipped test with its reason
- restarts the server in `local-cluster[2, 4, 1024]` mode and runs the resource and artifact
  files with `--only` and `--no-drift-check`

#### 7. Artifact upload
- Uploads the parity logs (`/tmp/parity-test-logs/`, `/tmp/parity_ours.log`,
  `/tmp/parity_localcluster.log`) and both server logs as the `parity-ours-py3.11` artifact

These logs are available in the workflow run artifacts for debugging failures.

### Other jobs

- **connect-dropin**: the same setup, without the transport. It runs
  `scripts/run_official_tests.py --dropin --jobs 1` against the server started from `SPARK_HOME`.
  Its known failures are in `scripts/dropin_known_failures.txt`. Its logs are uploaded as the
  `dropin-official-py3.11` artifact.
- **connect-e2e**: its first step is the guard of the Rust live tests (see Test selection). It
  starts a second server with `spark.connect.execute.reattachable.senderMaxStreamSize=1048576`,
  so that results over 1 MiB exercise the reattach path. It runs `cargo test -p
  apache-spark-connect` on the `e2e_*` tests and a set of other integration tests with
  `--test-threads=1`, then the ignored live tests of the core client
  (`cargo test -p apache-spark-connect-core --test integration_test -- --ignored`), the
  `e2e_wasm_udf` test of `tests/wasm-udf` and the `e2e_python_worker_env` test of
  `tests/wasm-udf-wasi`. The latter checks `spark.pythonWorkerEnv.*`, of Spark 4.4.0: against
  the job's 4.3.0 server it prints that it skips, and checks nothing.
- **connect-benchmark**: builds the extension and starts a server with default settings. It runs
  `scripts/benchmark_e2e.py --isolate` for the reference (pip-installed `pyspark==4.3.0`) and for
  ours (`PYTHONPATH=$(pwd)/python`), then `--compare`.

### Test selection

The parity job discovers every `test_*.py` under `<spark>/python` whose path contains
`/sql/tests/connect/`, minus the three local-cluster-only basenames, which it names in
`--exclude`. The drop-in job discovers the Connect suites of `pyspark/sql`, `pyspark/ml`,
`pyspark/errors` and `pyspark/logger`, minus the same three files, which
`scripts/run_official_tests.py` names in `DROPIN_LOCAL_CLUSTER_ONLY`. The local-cluster phase
names its four modules in `--only`. Outside the official-suite selection, the hand-named lists
are `FLAKY_FILES` (the files that get retries) and `SLOW_FILE_TIMEOUTS` (per-file timeouts) in
`scripts/run_official_tests.py`. The Python live-server files are named in the "Drop-in
live-server tests" step of the `connect-parity` job of `build_python_connect.yml`, which runs the
`tests/test_*_e2e.py` files of the drop-in and ML tests with `SPARK_REMOTE` set. The
`connect-dropin` job names no e2e file. The Rust live tests are named in the `--test` lists of the
`connect-e2e` job and of the live pass of `coverage.yml`, which differ: `e2e_streaming`,
`e2e_new_methods`, `e2e_ops_breadth` and `e2e_session_catalog` run only in `coverage.yml`, and
`e2e_reattach_drop` only in `connect-e2e`. A Rust live test returns early without `SPARK_REMOTE`, so the guard step at the
start of `connect-e2e` fails when a live test file is named by no workflow's `--test` list: an
`e2e_*.rs` file of a crate or of `tests/wasm-udf*`, and any other test file that reads
`SPARK_REMOTE`, itself or by the `should_run` or `live_session` of its common module (such as
`raw_relation`, `types_roundtrip` and the core's `integration_test`). That check is a name match
only. The ML live tests that `connect-e2e`
runs are also in the `--test` list of the live pass of `coverage.yml`'s Rust coverage report,
which has to be kept in sync by hand. The two lists are not the same otherwise: each also has
targets that the other does not run. See [official-tests.md](official-tests.md) for the
selection, skip and retry rules.

### Handling test failures

Each failing test is a **gap in parity**. The fix process:

1. **Identify the gap**: Read the test failure and corresponding official code. The job log
   lists the unexpected failures at the end of the run.
2. **Locate the ledger row**: Find the symbol in `dev/parity/inventory.csv`
3. **Implement the feature**: Code the missing functionality in the Rust crate
4. **Update ledger status**: Mark the row `done` (or `verified`; see Continuous improvement)
5. **Verify locally**: Run `scripts/run_official_tests.py --only <module>` (see
   [official-tests.md](official-tests.md))
6. **Push & verify CI**: The workflow will show the test passing on the next run

## Spark 3.5.10 parity (`spark35-connect-parity.yml`, `spark35-pandas-parity.yml`)

These workflows check the Spark 3.5 backport of the Rust client against a Spark 3.5.10 Connect
server. They have the triggers, concurrency group and caching of the 4.3.0 workflows, which they
leave unchanged, and they block from the start. Spark 3.5.10 has no declarative pipelines, so there
is no pipelines workflow.

**Server.** There is no `-connect` package of 3.5.10. The jobs download
`spark-3.5.10-bin-hadoop3` with `scripts/download_spark_dist.sh` and the
`spark-connect_2.12-3.5.10.jar` of Maven (checked against the `.sha1` beside it), and
`scripts/start_spark35_connect_server.sh` starts the server with `--jars`. The script waits up to
90 seconds for the port, probing `localhost`, `127.0.0.1` and `::1` (a server on macOS can listen
on IPv6 only), and prints the logs and exits 1 when the server does not come up. The caches have
their own keys (`spark35-dist-...`, `spark35-connect-jar-...`, `spark35-source-...`).

**Python environment.** Python 3.11 and JDK 17, with the pins of Apache's own Spark 3.5 client
tests: numpy 1.25.1, pyarrow 12.0.1, pandas 2.0.3, grpcio and grpcio-status 1.67.0, protobuf
5.29.1, googleapis-common-protos 1.65.0, py4j 0.10.9.7, matplotlib 3.7.2, graphviz 0.20.3, plotly
below 6, scipy and openpyxl. The server's UDF workers use the same environment.
`SPARK_SKIP_CONNECT_COMPAT_TESTS` is not set anywhere: in 3.5.10 it silently skips hundreds of
tests (most of `test_connect_basic`, all of `test_connect_function` and `test_connect_column`, the
artifact and UDTF tests). The runner is given `--run-compat-tests` instead.

**Jobs of `spark35-connect-parity.yml`.**

- **connect-e2e**: starts the server with the same extra confs as the 4.3.0 `connect-e2e` job
  (a small `senderMaxStreamSize`, `localRelationSizeLimit`), then runs `cargo test -p
  apache-spark-connect` on `e2e_columns`, `e2e_coverage`, `e2e_dataframe`, `e2e_functions`,
  `e2e_integration`, `e2e_new_methods`, `e2e_ops_breadth`, `e2e_session_catalog`, `e2e_streaming`,
  `e2e_reattach_drop`, `e2e_spark35`, `raw_relation`, `types_roundtrip`, `array_literal`,
  `arrow_map_input` and `execute_plan_hook` with `--test-threads=1 --nocapture` (so that a test that
  skips itself on a server version prints why), and the ignored live tests of
  `apache-spark-connect-core`. This is the only gate of the rewrites in
  `crates/spark-connect-core/src/legacy.rs`: the official-suite gates send the raw bytes that the
  official client built, which the rewrites never see.
- **connect-parity**: builds the extension and runs the official 3.5.10 `sql/tests/connect` suite
  through our transport in two lanes, with one manifest (`scripts/parity_known_failures_3.5.txt`).
  The remote lane runs against the server of the job over `sc://`. `test_connect_basic`,
  `test_connect_function`, `test_connect_column` and `test_artifact` need a Spark server inside the
  test process, so the local lane stops the server and runs them with `--local-master "local[4]"`,
  where the test process starts its own JVM (`SPARK_HOME` and
  `PYSPARK_SUBMIT_ARGS="--jars <connect jar> --driver-memory 3g pyspark-shell"`).
  Three settings matter to the results: `SPARK_HOME` is the short link `/tmp/s35`, as a 3.5 server
  cuts an error at 2048 characters and worker tracebacks repeat that path; the server has
  `--master "local[4]"`, as some tests depend on the number of cores; and it runs in a directory with
  a link to the `python` directory of the Spark sources, where the tests read `python/test_support`.
  Artifact uploads go over the official client's own grpcio channel, not through our transport.

**`spark35-pandas-parity.yml`** runs the pandas-on-Spark tests of `pyspark/pandas/tests/connect`
(`--suite pandas`, manifest `scripts/parity_known_failures_3.5_pandas.txt`), with UTC on the server
(`spark.sql.session.timeZone` and the JVM `user.timezone`) and on the client (`TZ=UTC`), as
`pandas-parity.yml` does. Its 117 files take about 86 minutes one after another, so they run as
4 shards at once (`--shard K/4`), each job on its own runner with its own 3.5.10 server, so no
state is shared between them. `--shard` balances the files on the times that a CI run measured
(`SHARD_FILE_SECONDS` in `scripts/run_official_tests.py`), about 22 minutes of tests a shard. Each
shard writes `--summary-json`, and the job "Pandas parity (official 3.5.10 suite via our client)"
checks them together with `scripts/aggregate_parity_shards.py`: every shard reported, the shards
ran every discovered file, none had an unexpected failure, and the floor holds over all of them.
The pandas suite's per-file timeout is 600 seconds, and its three slowest files (about 6 minutes
each on CI) get 1200.

**Floors.** Each run passes `--min-passed` with the `MIN_PASSED` of its step (for the pandas
shards, the aggregate job does), which fails the run
when fewer tests passed in total, so that tests that skip cannot hide a gap. The floors are the
numbers measured at the time they were set; raise them with the suite, and do not lower them to
make a run pass.

The official-suite gates prove the transport. Only `connect-e2e` reaches `legacy.rs`, so keep a
live test in `e2e_spark35.rs` for each rewrite. The Python drop-in, Rust UDFs, streaming listeners
and the ML suites are not run on 3.5.10 (the backport does not support them).

## Release wheel build checks (`wheel-build-checks.yml`)

These checks use the same reusable `build-wheel.yml` recipe as `release.yml`.
An x86_64 Linux runner cross-builds the Linux aarch64 wheel with Maturin and Zig.
A macOS runner builds a universal2 wheel containing both x86_64 and aarch64
slices. These are build-only checks; Rust CI separately executes the native ARM
core tests.

The workflow runs on pushes and pull requests targeting `master` or `branch-*`
when packaged sources under `python/pyspark/`, protocol definitions under
`crates/spark-connect-proto/proto/`, Cargo manifests or the lockfile, build scripts,
packaging/toolchain configuration, or the wheel workflows change.
Ordinary Rust source changes do not trigger these focused checks. The scheduled
`release.yml` dry run builds only `master`, so `branch-*` maintenance branches have
no scheduled backstop for Rust source changes. To validate a maintenance branch,
manually dispatch `release.yml` with `branch` set to that branch, empty
`release-version` and `rc-count` inputs, and `finalize: false`.

Wheel checks and release wheel builds pass `--locked` to Maturin. The selected
source branch must contain an up-to-date `Cargo.lock`; repair missing or stale
lockfiles before dispatching a release. Wheel and sdist recipes install Maturin
within the `>=1.0,<2.0` range declared in `pyproject.toml`. Wheel artifact uploads
fail if the build produces no wheel.

The shared recipe uses no dependency or build caches, so each run is a clean build
matching the release. Checks have a 45-minute timeout;
releases retain their six-hour limit. Check artifacts expire after one day;
release artifacts retain the repository default. Checkout credentials are not
persisted in either build.

## Coverage and the offline Python suite (`coverage.yml`)

This workflow runs on pushes and pull requests targeting `master` and `branch-*`. Its
one job does three things:

- **Rust coverage**: `cargo llvm-cov` over the unit and golden tests of
  `apache-spark-connect` and `apache-spark-connect-core`, plus the behavioral e2e test targets
  of the live pass (the `--test` list of its "Generate Rust coverage report" step: the non-ML
  `e2e_*` files, such as `e2e_functions` and `e2e_streaming`, and the `e2e_*` ML live tests, such
  as `e2e_kmeans` and `e2e_random_forest`) against a live Connect server, merged into one report.
- **Offline Python suite**: builds the extension and runs the offline test files that its step
  names under `coverage.py`: every `python/tests/test_*_offline.py` file (those of the drop-in,
  the Rust protobuf runtime, the ML suites, the exit hook, the settings of createDataFrame and
  the type stubs) and `test_arrow_handoff.py`. `test_type_stubs_offline.py` runs mypy and
  pyright, at the versions that the job pins, on a user's application and on probes of the names,
  the instance attributes and the class members of the stubbed modules, mypy on PySpark's
  vendored stub of `pyspark.sql.pandas.functions`, and compares the docstrings of the stubs with
  those of `pyspark-client` 4.3.0 (`tests/golden/stub_docstrings.json`). No
  other workflow runs these files, but `test_proto_rust_offline.py`, which connect-parity also
  runs without protobuf (see above), so this step is their gate: a failing test fails the job,
  and a guard step at the start of the job fails when one of the files is not in the step's list,
  of which it reads the lines but not the comments.
  `-rs` prints every skipped test with its reason. The scope of the Python number is the
  hand-written shim, as `python/.coveragerc` defines it.
- **Coverage floors**: the last step fails the job when a number is below its floor,
  `RUST_COVERAGE_FLOOR` (Rust line coverage) or `PYTHON_COVERAGE_FLOOR` (Python line and
  branch coverage), both set in the `env` block of the workflow. The step runs after the
  badge and the artifacts are published, so a run below a floor still reports the number
  it measured.

The floors are regression floors, set just below what `master` measures; the target
(above 90% on both sides) is in `AGENTS.md`. Raise a floor when coverage has grown and
stayed there. The Rust number moves by about 0.1 between runs of the same commit, since
the e2e tests run against a live server, so keep a floor a few tenths below the measured
value.

On a push to `master` the job also publishes both numbers to the `badges` branch, which
the README badges read.

## Experimental JVM server CI (`native-server.yml`)

The WIP `spark-connect-server` and `spark-connect-jni` crates are optional
workspace members, excluded from default Cargo builds. Their dedicated workflow
runs on changes to these crates, their protocol/client dependencies, workspace
dependencies and build configuration. Its path filters also include `LICENSE`,
`NOTICE`, both `scripts/gen_binary_licenses.py` and
`scripts/gen_native_binary_licenses.py`, and their generator tests. Existing client
workflows remain in place.

The workflow uses native Linux and macOS runners for x86-64 and ARM64. Each job
installs Rust 1.88, JDK 21 and the hash-locked `protoc-wheel-0==30.2` compiler,
then runs the server and JNI Rust tests, strict native Clippy, Python
acceptance/launcher and packaging tests, and the C bridge tests with
and without sanitizers. It also runs the license-generator tests and
`python3 -B scripts/gen_native_binary_licenses.py --check` for the four-target JNI
dependency license bundle. LeakSanitizer is enabled on Linux; macOS runs
AddressSanitizer and UndefinedBehaviorSanitizer without leak
detection. The Rust tests use deterministic engine fixtures, and the JDK provides
the C adapter's JNI headers. Workspace-wide lint also installs JDK 21 because its
`--workspace` Clippy command includes the JNI crate.

The license inventory records whole-file hashes for the `inputs` in
`crates/spark-connect-server/jvm/native-licenses/dependencies.json`. Run
`python3 scripts/gen_native_binary_licenses.py --check` before pushing. If it reports
stale assets, run `python3 scripts/gen_native_binary_licenses.py` and commit the
regenerated native-license assets, even when the JNI dependency closure is unchanged.
Both CI and packaging reject stale hashes.

Each platform job builds a release library, validates its binary architecture,
packages it in a platform JAR with ZIP DEFLATE compression, and runs the
dependency-free Java loader tests against a JNI fixture and the actual library. It
uploads the JAR and SHA-256 sidecar as development CI artifacts. Linux builds use
Ubuntu 22.04 and macOS builds set `MACOSX_DEPLOYMENT_TARGET=11.0`.

A dependent job validates and combines all four artifacts into an all-platform
native JAR and the two macOS artifacts into a macOS universal JAR. It checks
loading the matching library from the all-platform JAR on Linux and uploads both
JARs with checksum sidecars as separate artifacts. Two lightweight jobs then
download the same macOS universal JAR and test loading it on native x86-64 and
ARM64 macOS runners. The universal JAR retains both thin libraries under their
platform resource paths; the existing loader selects the JVM's architecture.
These jobs do not publish to Maven.

A separate Ubuntu 22.04 job checks out Apache Spark at
`250ccca3f2b5f043e20b415adf17bda5d202c60f`. It restores the built assembly JARs from
a cache keyed on that revision, platform and JDK 21, or builds the assembly with
Maven on a cache miss. The job compiles the full Spark-dependent Java adapter
and runs `jvm/test-jni-smoke.sh` against the Linux library from the platform JAR.
Under `-Xcheck:jni`, the smoke verifies real JNI start/query/stop, range schema and
Arrow values, negotiated 1 KiB byte chunks with reassembly, a whole row larger
than 3 MiB without chunking opt-in, `ResultComplete`, session release, listener
rebind and continued use of the shared SparkContext. Pull-request runs supersede
earlier runs for that PR; each push or manual run has its own concurrency group.

The smoke uses the unmodified pinned Spark snapshot and does not exercise Arrow
IPC input or replace the full `jvm/test-engine.sh` acceptance suite. The
[server guide](../../crates/spark-connect-server/README.md) records selected
assembly requirements and reproducible local commands. A passing native CI job
alone does not establish compatibility with other Spark versions or full
protocol support.

## Continuous improvement

The parity ledger (`dev/parity/inventory.csv`) is the source of truth. Its status values in use are:
- **todo**: Not started. `scripts/gen_parity_ledger.py` gives new rows this status.
- **done**: Implemented, test(s) passing but not yet officially verified
- **verified**: Backed by golden-proto match and/or all-green Connect test suite
- **n/a**: Not applicable to the client. The notes column gives the reason, for example
  `architecture-satisfied`.

The CI workflows gate progress:
- Rust CI ensures the core crates are always buildable and testable
- The Connect parity and drop-in jobs fail on any official test outside their known-failures
  manifests
- `audit_no_stubs.sh` (run in Rust CI) fails on placeholder markers such as `TODO` or `FIXME` in
  `crates/*/src`

## Running tests locally

To run the Connect test suite locally:

1. **Build the extension**:
   ```bash
   cargo build -p pyspark-rs --release
   cp target/release/lib_pyspark.so python/pyspark/_pyspark.so
   ```

2. **Start a Spark Connect server** (requires Java 17 and the Spark 4.3.0 bin-hadoop3-connect
   distribution):
   ```bash
   # In one terminal:
   export SPARK_HOME=~/spark-dist/spark-4.3.0-bin-hadoop3-connect
   ${SPARK_HOME}/sbin/start-connect-server.sh \
     --driver-memory 3g \
     --conf spark.sql.session.localRelationSizeLimit=1073741824
   ```

3. **Run a test module** (install the Python dependencies listed under Strategy first):
   ```bash
   RUST_PYSPARK_SO=$PWD/python/pyspark/_pyspark.so \
   python scripts/run_official_tests.py \
     --spark /path/to/spark \
     --remote sc://localhost:15002 \
     --only pyspark.sql.tests.connect.test_parity_dataframe
   ```

See [official-tests.md](official-tests.md) for the flags, the output format and the skip rules.

## References

- [Design notes](architecture.md) - System design, parity strategy, no-stub rule
- [Acceptance criteria](acceptance.md) - Acceptance criteria and definition of done
- [pyproject.toml](https://github.com/apache/spark-connect-rust/blob/master/pyproject.toml) - Maturin build configuration
- [Official tests](official-tests.md) - The official-test runner, its modes and its skip rules
- [scripts/run_official_tests.py](https://github.com/apache/spark-connect-rust/blob/master/scripts/run_official_tests.py) - Test runner utility
- [scripts/audit_no_stubs.sh](https://github.com/apache/spark-connect-rust/blob/master/scripts/audit_no_stubs.sh) - No-stub audit gate
- [Apache Spark Workflow](https://github.com/apache/spark/blob/master/.github/workflows/build_python_connect.yml) - Reference implementation
