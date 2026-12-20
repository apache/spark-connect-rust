// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! What the client does for a Spark 3.5 server, on a live one: the results of each plan that it
//! rewrites, and the `UNSUPPORTED_BY_SERVER` error of each relation and command that 3.5 lacks
//! (see `legacy.rs` of the core crate). The tests run when SPARK_REMOTE is the URL of a 3.x
//! server, and skip themselves on any other.

mod common;

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, StringArray};
use arrow::record_batch::RecordBatch;
use spark_connect::column::{col, lit};
use spark_connect::expression::{Expression, LiteralExpression};
use spark_connect::functions as f;
use spark_connect::row::{Row, Value};
use spark_connect::types::{DataType, StructField};
use spark_connect::{DataFrame, SparkError, SparkSession};
use spark_connect_proto as proto;
use spark_connect_proto::command::CommandType;
use spark_connect_proto::relation::RelType;

/// A session of a client of its own, so that the test sees what the client does before it knows
/// the version of its server, or None when there is no 3.x server.
fn spark35(test: &str) -> Option<SparkSession> {
    if !common::should_run() {
        return None;
    }
    let version = common::session().version().expect("version");
    if !version.starts_with("3.") {
        println!("SKIP {test}: needs a Spark 3.x server, not {version}");
        return None;
    }
    Some(common::session())
}

fn int(value: i32) -> Expression {
    Expression::literal(LiteralExpression::Integer(value))
}

fn string(value: &str) -> Expression {
    Expression::literal(LiteralExpression::String(value.to_string()))
}

fn named(args: Vec<(&str, Expression)>) -> HashMap<String, Expression> {
    args.into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

fn rows(df: &DataFrame) -> Vec<Vec<Value>> {
    df.collect()
        .unwrap()
        .iter()
        .map(|row| row.values().to_vec())
        .collect()
}

/// Asserts that `error` is the client's, which names `feature`.
#[track_caller]
fn assert_unsupported(error: &SparkError, feature: &str) {
    let text = error.to_string();
    assert!(
        text.contains(&format!(
            "[UNSUPPORTED_BY_SERVER] {feature} is not supported"
        )),
        "{feature}: {text}"
    );
}

#[test]
fn sql_binds_its_arguments() {
    let Some(spark) = spark35("sql_binds_its_arguments") else {
        return;
    };
    let query = "SELECT id, :name AS name FROM range(5) WHERE id >= :low AND id < :high";
    let args = named(vec![
        ("name", string("it's")),
        ("low", int(1)),
        ("high", int(3)),
    ]);
    let expected: Vec<Vec<Value>> = (1..3)
        .map(|id| vec![Value::Long(id), Value::String("it's".into())])
        .collect();
    // As `sql()`, which runs a command, of the statement in its input relation, and as a relation
    // that is only a query, the first request of its client.
    let eager = spark.sql_with_args(query, vec![], args.clone()).unwrap();
    assert_eq!(rows(&eager), expected);
    assert_eq!(eager.filter(col("id").gt(lit(1))).count().unwrap(), 1);
    let fresh = common::session();
    let lazy = fresh.sql_without_running(query, vec![], args, vec![]);
    assert_eq!(rows(&lazy), expected);
    assert_eq!(lazy.columns().unwrap(), ["id", "name"]);

    // Positional arguments, in their order, also after a transformation.
    let query = "SELECT ? AS a, ? AS b, ? AS c";
    let args = vec![int(7), string("x"), int(-1)];
    let expected = vec![vec![
        Value::Integer(7),
        Value::String("x".into()),
        Value::Integer(-1),
    ]];
    let eager = spark
        .sql_with_args(query, args.clone(), HashMap::new())
        .unwrap();
    assert_eq!(rows(&eager), expected);
    let lazy = common::session().sql_without_running(query, args, HashMap::new(), vec![]);
    assert_eq!(rows(&lazy), expected);
    assert_eq!(
        rows(&lazy.select([col("c"), col("a")])),
        [[Value::Integer(-1), Value::Integer(7)]]
    );

    // An argument of another type than the ones above, and a NULL.
    let typed = spark
        .sql_with_args(
            "SELECT :d * 2 AS d, :b AS b, :n IS NULL AS n, DATE '1970-01-01' + 1 = :day AS day",
            vec![],
            named(vec![
                ("d", Expression::literal(LiteralExpression::Double(1.25))),
                ("b", Expression::literal(LiteralExpression::Boolean(true))),
                (
                    "n",
                    Expression::literal(LiteralExpression::Null(DataType::Long)),
                ),
                ("day", Expression::literal(LiteralExpression::Date(1))),
            ]),
        )
        .unwrap();
    assert_eq!(
        rows(&typed),
        [[
            Value::Double(2.5),
            Value::Bool(true),
            Value::Bool(true),
            Value::Bool(true)
        ]]
    );
}

#[test]
fn sql_binds_the_arguments_of_commands() {
    let Some(spark) = spark35("sql_binds_the_arguments_of_commands") else {
        return;
    };
    let table = format!("spark35_args_{}", std::process::id());
    let drop = || {
        spark
            .sql(&format!("DROP TABLE IF EXISTS {table}"))
            .expect("drop");
    };
    drop();
    // A command of a query of arguments, which runs at `sql()`, once.
    spark
        .sql_with_args(
            &format!("CREATE TABLE {table} USING parquet AS SELECT id + :add AS v FROM range(:n)"),
            vec![],
            named(vec![("add", int(10)), ("n", int(3))]),
        )
        .unwrap();
    spark
        .sql_with_args(
            &format!("INSERT INTO {table} SELECT ? + ?"),
            vec![int(40), int(2)],
            HashMap::new(),
        )
        .unwrap();
    assert_eq!(
        rows(&spark.table(&table).unwrap().order_by([col("v")])),
        [10, 11, 12, 42].map(|v| vec![Value::Long(v)])
    );
    // The result of a command is of the rows that it returned.
    let shown = spark.sql(&format!("SHOW TABLES LIKE '{table}'")).unwrap();
    assert!(shown.is_local());
    assert_eq!(rows(&shown)[0][1], Value::String(table.clone()));
    drop();
}

#[test]
fn a_sql_argument_that_is_not_a_literal_is_refused() {
    let Some(spark) = spark35("a_sql_argument_that_is_not_a_literal_is_refused") else {
        return;
    };
    let array = f::array(vec![lit(1), lit(2)]).expression().clone();
    let feature = "a SQL argument that is not a literal";
    // The first request of the client, and one that follows others.
    for spark in [spark.clone(), {
        assert_eq!(spark.range(1).unwrap().count().unwrap(), 1);
        spark
    }] {
        let error = spark
            .sql_with_args("SELECT ?", vec![array.clone()], HashMap::new())
            .map(drop)
            .unwrap_err();
        assert_unsupported(&error, feature);
        let error = spark
            .sql_with_args("SELECT :a", vec![], named(vec![("a", array.clone())]))
            .map(drop)
            .unwrap_err();
        assert_unsupported(&error, feature);
        let error = spark
            .sql_without_running("SELECT ?", vec![array.clone()], HashMap::new(), vec![])
            .collect()
            .unwrap_err();
        assert_unsupported(&error, feature);
    }
}

#[test]
fn columns_are_renamed_one_after_the_other() {
    let Some(spark) = spark35("columns_are_renamed_one_after_the_other") else {
        return;
    };
    let df = spark.sql("SELECT 1 AS a, 2 AS b, 3 AS c").unwrap();
    let renamed = |pairs: &[(&str, &str)]| {
        df.with_columns_renamed(
            pairs
                .iter()
                .map(|(old, new)| (old.to_string(), new.to_string()))
                .collect::<Vec<_>>(),
        )
    };
    let values = vec![vec![
        Value::Integer(1),
        Value::Integer(2),
        Value::Integer(3),
    ]];
    for (pairs, names) in [
        (vec![("a", "x")], ["x", "b", "c"]),
        (vec![("a", "x"), ("c", "z")], ["x", "b", "z"]),
        // A name that no column has is left.
        (vec![("nope", "x"), ("b", "y")], ["a", "y", "c"]),
        // A chain: `c` was made `y` first, so that the column `b` is the one renamed to `c`.
        (vec![("c", "y"), ("b", "c")], ["a", "c", "y"]),
        (vec![("a", "t"), ("t", "u"), ("u", "v")], ["v", "b", "c"]),
        // A swap, by a name between, and a rotation, in the case that the names are not in.
        (vec![("a", "t"), ("b", "a"), ("t", "b")], ["b", "a", "c"]),
        (
            vec![("A", "t"), ("B", "a"), ("C", "b"), ("T", "c")],
            ["c", "a", "b"],
        ),
    ] {
        // The order of a map of renames changes between runs of the same plan.
        for _ in 0..5 {
            let frame = renamed(&pairs);
            assert_eq!(frame.columns().unwrap(), names, "{pairs:?}");
            assert_eq!(rows(&frame), values, "{pairs:?}");
        }
    }
    // A chain through a name that a column has (a to b, b to c), and a swap without a name
    // between, give two columns of one name, an error of Spark 4.x too: each rename is of the
    // columns that the one before it left.
    for pairs in [[("a", "b"), ("b", "c")], [("a", "b"), ("b", "a")]] {
        let error = renamed(&pairs).collect().unwrap_err();
        assert!(
            error.to_string().contains("[COLUMN_ALREADY_EXISTS]"),
            "{pairs:?}: {error}"
        );
    }
    // That chain without the column `c` and without a column `b` of its own.
    let single = spark.sql("SELECT 1 AS a").unwrap();
    let chained = single.with_columns_renamed(vec![
        ("a".to_string(), "b".to_string()),
        ("b".to_string(), "c".to_string()),
    ]);
    assert_eq!(chained.columns().unwrap(), ["c"]);
    assert_eq!(rows(&chained), [[Value::Integer(1)]]);
    // Under other relations, in a view and in a write, as the input of a command.
    let nested = chained.join(
        &df.with_column_renamed("a", "z").select([col("z")]),
        Some(col("c").eq(col("z"))),
        spark_connect::plan::JoinType::LeftSemi,
    );
    assert_eq!(rows(&nested), [[Value::Integer(1)]]);
    chained
        .create_or_replace_temp_view("spark35_renamed")
        .unwrap();
    assert_eq!(
        spark.table("spark35_renamed").unwrap().columns().unwrap(),
        ["c"]
    );
}

/// A cached DataFrame of a rewritten plan is the one that its queries read.
#[test]
fn a_rewritten_plan_is_cached_as_it_is_queried() {
    let Some(spark) = spark35("a_rewritten_plan_is_cached_as_it_is_queried") else {
        return;
    };
    let df = spark
        .sql("SELECT id AS a FROM range(3)")
        .unwrap()
        .with_column_renamed("a", "spark35_cached");
    let before = df.storage_level().unwrap();
    assert!(!before.use_memory && !before.use_disk);
    df.cache().unwrap();
    assert!(df.storage_level().unwrap().use_memory);
    // The plan of a query of it, of the server, reads the cache.
    let explained = df.explain_string("simple").unwrap();
    assert!(explained.contains("InMemoryTableScan"), "{explained}");
    df.unpersist(true).unwrap();
    assert!(!df.storage_level().unwrap().use_memory);
}

fn field(name: &str, data_type: DataType) -> StructField {
    StructField {
        name: name.into(),
        data_type,
        nullable: true,
        metadata: Default::default(),
    }
}

fn text() -> DataType {
    DataType::String {
        collation: "UTF8_BINARY".into(),
    }
}

#[test]
fn create_dataframe_sends_every_row_inline_and_cached() {
    let Some(spark) = spark35("create_dataframe_sends_every_row_inline_and_cached") else {
        return;
    };
    let schema = DataType::Struct {
        fields: vec![field("a", DataType::Long), field("s", text())],
    };
    let data: Vec<Row> = (0..1000)
        .map(|i| {
            let s = match i % 7 {
                0 => Value::Null,
                _ => Value::String(format!("s{i}é")),
            };
            Row::new(vec!["a".into(), "s".into()], vec![Value::Long(i), s])
        })
        .collect();
    let batch = |start: i64, n: i64| {
        let a: ArrayRef = Arc::new(Int64Array::from_iter_values(start..start + n));
        RecordBatch::try_from_iter([("a", a)]).unwrap()
    };
    let longs = |range: std::ops::Range<i64>| -> Vec<Vec<Value>> {
        range.map(|a| vec![Value::Long(a)]).collect()
    };
    for (threshold, cached) in [("67108864", false), ("64", true)] {
        spark
            .conf()
            .set("spark.sql.session.localRelationCacheThreshold", threshold)
            .unwrap();
        let check_kind = |df: &DataFrame| match df.to_relation().unwrap().rel_type {
            Some(RelType::LocalRelation(_)) => assert!(!cached),
            Some(RelType::CachedLocalRelation(local)) => {
                assert!(cached);
                assert_eq!(local.hash.len(), 64, "the SHA-256 of the blob");
            }
            other => panic!("not a local relation of 3.5: {other:?}"),
        };
        let df = spark
            .create_dataframe(data.clone(), schema.clone())
            .unwrap();
        check_kind(&df);
        assert_eq!(df.schema().unwrap(), schema);
        assert_eq!(df.collect().unwrap(), data);
        assert_eq!(df.filter(col("s").is_null()).count().unwrap(), 143);

        // A 3.5 server reads the first record batch of a relation only: all the batches reach it,
        // also after one of no rows, with a schema and without.
        let batches = vec![batch(0, 0), batch(0, 5), batch(5, 10), batch(15, 1)];
        let df = spark
            .create_dataframe_from_arrow(batches.clone(), None)
            .unwrap();
        check_kind(&df);
        assert_eq!(rows(&df), longs(0..16));
        let named = DataType::Struct {
            fields: vec![field("renamed", DataType::Long)],
        };
        let df = spark.create_dataframe_from_arrow(batches, named).unwrap();
        assert_eq!(df.columns().unwrap(), ["renamed"]);
        assert_eq!(rows(&df), longs(0..16));
    }
    spark
        .conf()
        .unset("spark.sql.session.localRelationCacheThreshold")
        .unwrap();

    // No rows: the schema alone.
    let empty = spark.create_dataframe(vec![], schema.clone()).unwrap();
    assert_eq!(empty.schema().unwrap(), schema);
    assert!(empty.collect().unwrap().is_empty());
}

/// Data over the default threshold of 64 MiB, in many chunks of the upload.
#[test]
fn create_dataframe_caches_data_over_the_default_threshold() {
    let Some(spark) = spark35("create_dataframe_caches_data_over_the_default_threshold") else {
        return;
    };
    let mib = 1 << 20;
    let strings = |n: usize| -> ArrayRef {
        Arc::new(StringArray::from_iter_values((0..n).map(|i| {
            char::from(b'a' + (i % 26) as u8).to_string().repeat(mib)
        })))
    };
    let batches: Vec<RecordBatch> = [40, 30]
        .map(|n| RecordBatch::try_from_iter([("s", strings(n))]).unwrap())
        .into();
    let df = spark.create_dataframe_from_arrow(batches, None).unwrap();
    assert!(matches!(
        df.to_relation().unwrap().rel_type,
        Some(RelType::CachedLocalRelation(_))
    ));
    let summed = df
        .select([
            f::length(col("s")).alias("n"),
            f::substring(col("s"), lit(1), lit(1)).alias("c"),
        ])
        .agg(vec![
            f::count(lit(1)).expression().clone(),
            f::sum(col("n")).expression().clone(),
            f::count_distinct(col("c")).expression().clone(),
        ]);
    assert_eq!(
        rows(&summed),
        [[
            Value::Long(70),
            Value::Long(70 * mib as i64),
            Value::Long(26)
        ]]
    );
}

/// 3.5 has no `ReleaseSession`: `stop` is of the client alone, and succeeds.
#[test]
fn stop_succeeds_without_release_session() {
    let Some(spark) = spark35("stop_succeeds_without_release_session") else {
        return;
    };
    assert_eq!(spark.range(2).unwrap().count().unwrap(), 2);
    spark.stop().unwrap();
    assert!(spark.is_stopped());
    assert!(spark.range(2).and_then(|df| df.count()).is_err());
    // Of a session that sent nothing, and of one stopped already.
    let unused = common::session();
    unused.stop().unwrap();
    unused.stop().unwrap();
    // Another session of the same server goes on.
    assert_eq!(common::session().range(2).unwrap().count().unwrap(), 2);
}

/// 3.5 sends the values of observed metrics without their names.
#[test]
fn observed_metrics_have_the_default_names() {
    let Some(spark) = spark35("observed_metrics_have_the_default_names") else {
        return;
    };
    use spark_connect_proto::expression::literal::LiteralType;
    let observation = spark_connect::Observation::new("spark35");
    let df = spark.range(4).unwrap();
    df.observe_with(
        &observation,
        [f::count(lit(1)).alias("n"), f::max(col("id")).alias("top")],
    )
    .unwrap()
    .collect()
    .unwrap();
    let metrics: Vec<(String, Option<LiteralType>)> = observation
        .get()
        .unwrap()
        .into_iter()
        .map(|(name, value)| (name, value.literal_type))
        .collect();
    assert_eq!(
        metrics,
        [
            ("observed_metric_0".to_string(), Some(LiteralType::Long(4))),
            ("observed_metric_1".to_string(), Some(LiteralType::Long(3))),
        ]
    );
}

/// Each relation that 3.5 lacks, under another relation, as the first request of its client, and
/// again once the client knows its server: in a query, an analysis and a command that reads it.
#[test]
fn relations_that_spark_35_lacks_are_refused_by_name() {
    let Some(_) = spark35("relations_that_spark_35_lacks_are_refused_by_name") else {
        return;
    };
    let catalog = |cat_type| {
        RelType::Catalog(proto::Catalog {
            cat_type: Some(cat_type),
        })
    };
    use proto::catalog::CatType;
    let cases: Vec<(RelType, &str)> = vec![
        (
            RelType::MlRelation(Default::default()),
            "Spark ML over Connect",
        ),
        (RelType::AsOfJoin(Default::default()), "as-of joins"),
        (
            RelType::CommonInlineUserDefinedDataSource(Default::default()),
            "Python data sources",
        ),
        (
            RelType::WithRelations(Default::default()),
            "SQL statements that refer to DataFrames",
        ),
        (RelType::Transpose(Default::default()), "transpose"),
        (
            RelType::UnresolvedTableValuedFunction(Default::default()),
            "table-valued functions of the DataFrame API",
        ),
        (RelType::LateralJoin(Default::default()), "lateral joins"),
        (
            RelType::ChunkedCachedLocalRelation(Default::default()),
            "chunked local relations",
        ),
        (
            RelType::RelationChanges(Default::default()),
            "change data capture reads",
        ),
        (
            RelType::NearestByJoin(Default::default()),
            "nearest-by joins",
        ),
        (RelType::Zip(Default::default()), "zip"),
        (
            RelType::Aggregate(Box::new(proto::Aggregate {
                group_type: proto::aggregate::GroupType::GroupingSets as i32,
                ..Default::default()
            })),
            "an aggregation of grouping sets by the DataFrame API",
        ),
        (
            RelType::Parse(Box::new(proto::Parse {
                format: proto::parse::ParseFormat::Xml as i32,
                ..Default::default()
            })),
            "the XML format",
        ),
        (
            catalog(CatType::DropTable(Default::default())),
            "the catalog operation dropTable",
        ),
        (
            catalog(CatType::DropView(Default::default())),
            "the catalog operation dropView",
        ),
        (
            catalog(CatType::CreateDatabase(Default::default())),
            "the catalog operation createDatabase",
        ),
        (
            catalog(CatType::DropDatabase(Default::default())),
            "the catalog operation dropDatabase",
        ),
        (
            catalog(CatType::ListPartitions(Default::default())),
            "the catalog operation listPartitions",
        ),
        (
            catalog(CatType::ListViews(Default::default())),
            "the catalog operation listViews",
        ),
        (
            catalog(CatType::GetTableProperties(Default::default())),
            "the catalog operation getTableProperties",
        ),
        (
            catalog(CatType::GetCreateTableString(Default::default())),
            "the catalog operation getCreateTableString",
        ),
        (
            catalog(CatType::TruncateTable(Default::default())),
            "the catalog operation truncateTable",
        ),
        (
            catalog(CatType::AnalyzeTable(Default::default())),
            "the catalog operation analyzeTable",
        ),
    ];
    for (rel_type, feature) in cases {
        let spark = common::session();
        let relation = proto::Relation {
            common: None,
            rel_type: Some(rel_type),
        };
        let df = DataFrame::from_relation(spark.clone(), relation, None).unwrap();
        let df = df.limit(1);
        assert_unsupported(&df.collect().unwrap_err(), feature);
        assert_unsupported(&df.collect().unwrap_err(), feature);
        assert_unsupported(&df.schema().unwrap_err(), feature);
        let view = df.create_or_replace_temp_view("spark35_unsupported");
        assert_unsupported(&view.unwrap_err(), feature);
        // The client goes on.
        assert_eq!(spark.range(3).unwrap().count().unwrap(), 3);
    }
}

/// Each command that 3.5 lacks, as the first request of its client.
#[test]
fn commands_that_spark_35_lacks_are_refused_by_name() {
    let Some(_) = spark35("commands_that_spark_35_lacks_are_refused_by_name") else {
        return;
    };
    let cases: Vec<(CommandType, &str)> = vec![
        (
            CommandType::StreamingQueryListenerBusCommand(Default::default()),
            "the streaming query listener bus",
        ),
        (
            CommandType::RegisterDataSource(Default::default()),
            "Python data sources",
        ),
        (
            CommandType::CreateResourceProfileCommand(Default::default()),
            "resource profiles",
        ),
        (
            CommandType::CheckpointCommand(Default::default()),
            "DataFrame checkpoints",
        ),
        (
            CommandType::RemoveCachedRemoteRelationCommand(Default::default()),
            "cached remote relations",
        ),
        (
            CommandType::MergeIntoTableCommand(Default::default()),
            "MERGE INTO",
        ),
        (
            CommandType::MlCommand(Default::default()),
            "Spark ML over Connect",
        ),
        (
            CommandType::ExecuteExternalCommand(Default::default()),
            "external commands",
        ),
        (
            CommandType::PipelineCommand(Default::default()),
            "declarative pipelines",
        ),
    ];
    for (command_type, feature) in cases {
        let spark = common::session();
        let command = || proto::Command {
            command_type: Some(command_type.clone()),
        };
        for _ in 0..2 {
            let error = spark.execute_command_proto(command()).unwrap_err();
            assert_unsupported(&error, feature);
        }
        assert_eq!(spark.range(3).unwrap().count().unwrap(), 3);
    }
}

/// The features by their own API, each as the first request of its client.
#[test]
fn the_api_of_what_spark_35_lacks_raises_its_name() {
    let Some(_) = spark35("the_api_of_what_spark_35_lacks_raises_its_name") else {
        return;
    };
    use spark_connect::plan::JoinType;
    type Use = fn(&SparkSession) -> Result<(), SparkError>;
    let uses: Vec<(&str, Use)> = vec![
        ("DataFrame checkpoints", |s| {
            s.range(1)?.local_checkpoint().map(drop)
        }),
        ("MERGE INTO", |s| {
            s.range(1)?
                .merge_into("t", col("id").eq(lit(1)))
                .when_not_matched(None)
                .insert_all()
                .merge()
        }),
        ("declarative pipelines", |s| {
            spark_connect::pipelines::create_dataflow_graph(s, None, None, HashMap::new()).map(drop)
        }),
        ("declarative pipelines", |s| {
            spark_connect::pipelines::start_run(s, "g", vec![], false, vec![], true, None)?
                .next_response()
                .map(drop)
        }),
        ("Spark ML over Connect", |s| {
            use spark_connect::ml::StringIndexer;
            StringIndexer::new()
                .set_input_col("id")
                .set_output_col("i")
                .fit(&s.range(1)?)
                .map(drop)
        }),
        ("Spark ML over Connect", |s| {
            use spark_connect::ml::{Transformer, VectorAssembler};
            VectorAssembler::new()
                .set_input_cols(vec!["id"])
                .set_output_col("v")
                .transform(&s.range(1)?)?
                .collect()
                .map(drop)
        }),
        ("the streaming query listener bus", |s| {
            struct Quiet;
            impl spark_connect::streaming::StreamingQueryListener for Quiet {
                fn on_event(&self, _: &spark_connect::streaming::StreamingQueryListenerEvent) {}
            }
            s.streams().add_listener(Arc::new(Quiet)).map(drop)
        }),
        ("a SQL statement that refers to DataFrames", |s| {
            let ids = s.range(1)?;
            s.sql_with_references(
                "SELECT * FROM {ids}",
                vec![],
                HashMap::new(),
                vec![(ids, "ids".into())],
            )
            .map(drop)
        }),
        ("SQL statements that refer to DataFrames", |s| {
            let exists = s.range(1)?.exists();
            s.range(1)?.filter(exists).collect().map(drop)
        }),
        ("transpose", |s| {
            s.range(1)?.transpose()?.collect().map(drop)
        }),
        ("zip", |s| {
            s.range(1)?.zip(&s.range(1)?)?.collect().map(drop)
        }),
        ("lateral joins", |s| {
            s.range(1)?
                .lateral_join(&s.range(1)?, None, JoinType::Inner)
                .collect()
                .map(drop)
        }),
        ("nearest-by joins", |s| {
            s.range(1)?
                .nearest_by_join(&s.range(1)?, lit(1), 1, "exact", "distance", "inner")
                .collect()
                .map(drop)
        }),
        ("as-of joins", |s| {
            let options = spark_connect::dataframe::AsOfJoinOptions::new(col("id"), col("id"));
            s.range(1)?
                .as_of_join(&s.range(1)?, options)?
                .collect()
                .map(drop)
        }),
        ("table-valued functions of the DataFrame API", |s| {
            s.tvf()
                .explode(&f::array(vec![lit(1)]))?
                .collect()
                .map(drop)
        }),
        ("change data capture reads", |s| {
            s.read().changes("t").collect().map(drop)
        }),
    ];
    for (feature, run) in uses {
        let error = run(&common::session()).expect_err(feature);
        assert_unsupported(&error, feature);
    }

    // The DDL of a JSON schema is an analysis without a plan, for which the client does not ask
    // its server: it has the error once it knows it, and that of the server before.
    let spark = common::session();
    let json = r#"{"type":"struct","fields":[]}"#;
    assert!(spark.json_to_ddl(json).is_err());
    spark.sql("SELECT 1").unwrap();
    assert_unsupported(
        &spark.json_to_ddl(json).unwrap_err(),
        "the DDL of a JSON schema",
    );
}
