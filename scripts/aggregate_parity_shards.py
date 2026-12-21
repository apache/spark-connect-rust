#!/usr/bin/env python3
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

"""Check the shards of a sharded parity run (run_official_tests.py --shard --summary-json).

Fails unless every shard 1..N reported, the shards ran every discovered file between them,
none had unexpected failures, and the passed tests of all shards reach --min-passed.

Usage:
    python3 scripts/aggregate_parity_shards.py --shards 4 --min-passed 1080 summaries/*.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def aggregate(summaries: list[dict], shards: int, min_passed: int) -> tuple[list[str], dict]:
    """The problems of a sharded run (empty when it passes) and its totals."""
    problems = []
    seen = sorted(s["shard"][0] for s in summaries if s.get("shard"))
    expected = list(range(1, shards + 1))
    if seen != expected or any(s["shard"][1] != shards for s in summaries):
        problems.append(f"expected one summary for each shard 1..{shards}, got shards {seen}")
    discovered = {s["discovered"] for s in summaries}
    files = sum(s["files"] for s in summaries)
    if len(discovered) != 1:
        problems.append(f"shards discovered different file counts: {sorted(discovered)}")
    elif files != next(iter(discovered)):
        problems.append(f"shards ran {files} files, but {next(iter(discovered))} were discovered")
    failures = [nid for s in summaries for nid in s["failures"]]
    if failures:
        problems.append(f"{len(failures)} unexpected failure(s):\n  " + "\n  ".join(failures))
    passed = sum(s["passed"] for s in summaries)
    skipped = sum(s["skipped"] for s in summaries)
    if passed < min_passed:
        problems.append(
            f"only {passed} tests passed, fewer than --min-passed {min_passed}: tests fail, "
            "are skipped, or are no longer discovered"
        )
    return problems, {"files": files, "passed": passed, "skipped": skipped}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--min-passed", type=int, default=0)
    ap.add_argument("summaries", nargs="*", type=Path)
    args = ap.parse_args(argv)
    summaries = [json.loads(p.read_text()) for p in args.summaries]
    problems, totals = aggregate(summaries, args.shards, args.min_passed)
    print(
        f"Total over {len(summaries)} shard(s): {totals['files']} files, "
        f"{totals['passed']} passed, {totals['skipped']} skipped."
    )
    for p in problems:
        print(f"!! {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
