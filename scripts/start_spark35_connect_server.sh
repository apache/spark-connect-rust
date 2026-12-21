#!/usr/bin/env bash
#
# Licensed to the Apache Software Foundation (ASF) under one or more
# contributor license agreements.  See the NOTICE file distributed with
# this work for additional information regarding copyright ownership.
# The ASF licenses this file to You under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with
# the License.  You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Starts a Spark Connect server of a Spark 3.5 distribution, which has no "-connect" package:
# the spark-connect jar of Maven is given with --jars.
#
#   SPARK_HOME=<dist> SPARK_CONNECT_JAR=<jar> scripts/start_spark35_connect_server.sh [spark-submit args...]
#
# Environment:
#   SPARK_HOME          the unpacked spark-3.5.x-bin-hadoop3 distribution (required)
#   SPARK_CONNECT_JAR   the spark-connect_2.12 jar (required)
#   SPARK_CONNECT_PORT  the port of the server (default 15002)
#   SPARK_LOG_DIR       where the server writes its log (default /tmp/spark35-server-logs)
#   SPARK35_START_LOG   where this script keeps the output of the start script
#                       (default /tmp/connect-server.log)
#   SPARK35_WAIT_SECONDS  how long to wait for the port (default 90)
#
# The arguments are passed on to start-connect-server.sh (for instance --driver-memory or
# --conf). On a failure the logs are printed and the exit status is 1. Works with bash 3.2
# (macOS): a server can listen on IPv6 only there, so the port is probed on every loopback name.
set -uo pipefail

: "${SPARK_HOME:?SPARK_HOME is not set}"
: "${SPARK_CONNECT_JAR:?SPARK_CONNECT_JAR is not set}"
port=${SPARK_CONNECT_PORT:-15002}
wait_seconds=${SPARK35_WAIT_SECONDS:-90}
start_log=${SPARK35_START_LOG:-/tmp/connect-server.log}
export SPARK_LOG_DIR=${SPARK_LOG_DIR:-/tmp/spark35-server-logs}
mkdir -p "$SPARK_LOG_DIR"

if [ ! -x "${SPARK_HOME}/sbin/start-connect-server.sh" ]; then
  echo "No sbin/start-connect-server.sh in SPARK_HOME=${SPARK_HOME}" >&2
  exit 1
fi
if [ ! -f "$SPARK_CONNECT_JAR" ]; then
  echo "No such jar: ${SPARK_CONNECT_JAR}" >&2
  exit 1
fi

listening() {
  local host
  for host in localhost 127.0.0.1 ::1; do
    if (echo > "/dev/tcp/${host}/${port}") 2>/dev/null; then
      return 0
    fi
  done
  return 1
}

if listening; then
  echo "Port ${port} is already in use; stop that server first." >&2
  exit 1
fi

echo "Starting the Spark Connect server of ${SPARK_HOME} on port ${port}"
"${SPARK_HOME}/sbin/start-connect-server.sh" \
  --jars "$SPARK_CONNECT_JAR" \
  --conf "spark.connect.grpc.binding.port=${port}" \
  "$@" \
  > "$start_log" 2>&1

i=1
while [ "$i" -le "$wait_seconds" ]; do
  if listening; then
    echo "Connect server is up (after ${i}s)."
    exit 0
  fi
  sleep 1
  i=$((i + 1))
done

echo "Server failed to start within ${wait_seconds}s. Output of the start script:" >&2
cat "$start_log" >&2
for f in "$SPARK_LOG_DIR"/*.out; do
  [ -f "$f" ] || continue
  echo "=== $f ===" >&2
  cat "$f" >&2
done
exit 1
