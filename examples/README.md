<!--
  ~ Licensed to the Apache Software Foundation (ASF) under one
  ~ or more contributor license agreements.  See the NOTICE file
  ~ distributed with this work for additional information
  ~ regarding copyright ownership.  The ASF licenses this file
  ~ to you under the Apache License, Version 2.0 (the
  ~ "License"); you may not use this file except in compliance
  ~ with the License.  You may obtain a copy of the License at
  ~
  ~   http://www.apache.org/licenses/LICENSE-2.0
  ~
  ~ Unless required by applicable law or agreed to in writing,
  ~ software distributed under the License is distributed on an
  ~ "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  ~ KIND, either express or implied.  See the License for the
  ~ specific language governing permissions and limitations
  ~ under the License.
-->

# Examples

Set of examples that show off different features provided by the Spark Connect Rust client.

In order to build these examples, you must have the `protoc` protocol buffers compiler
installed.

```bash
# Build and run an example from the repository root
cargo run -p examples --bin <name>
```

### sql

Write a simple SQL statement and save the dataframe as a parquet

```bash
cargo run --bin sql
```

### logistic_regression

Fit a binary classifier to a small inline dataset and display its predictions for two new rows.
Start a Spark Connect server on `sc://localhost:15002`, or set `SPARK_REMOTE` to a running server.

```bash
cargo run -p examples --bin logistic_regression
```

### reader

Read a CSV file, select specific columns, and display the results

```bash
cargo run --bin reader
```

### writer

Create a dataframe, and save the results to a file

```bash
cargo run --bin writer
```

### readstream

Create a streaming query, and monitor the progress of the stream

```bash
cargo run --bin readstream
```

### deltalake

Read a file into a dataframe, save the result as a deltalake table, and append a new record to the table.

**Prerequisite** the spark cluster must be started with the deltalake package.
The Delta Lake jars need to be added onto the server before it starts:

```bash
$ $SPARK_HOME/sbin/start-connect-server.sh --packages "io.delta:delta-spark_2.13:4.3.0" \
      --conf "spark.driver.extraJavaOptions=-Divy.cache.dir=/tmp -Divy.home=/tmp" \
      --conf "spark.sql.extensions=io.delta.sql.DeltaSparkSessionExtension" \
      --conf "spark.sql.catalog.spark_catalog=org.apache.spark.sql.delta.catalog.DeltaCatalog"
```

```bash
cargo run --bin deltalake
```

### databricks

Read a Unity Catalog table, perform an aggregation, and display the results.

**Prerequisite** must have access to a Databricks workspace, a personal access token, and cluster running >=13.3LTS.

```bash
cargo run --bin databricks --features=tls
```
