//! Server-gated end-to-end coverage of the DataFrame / StatFunctions / SparkSession
//! methods wired up for pyspark parity — temp views, checkpoints, corr/cov/sampleBy,
//! replace, to, withMetadata, randomSplit, inputFiles, isLocal/isCached, exists/scalar,
//! transpose, dropDuplicates, asTable, and session stop/is_stopped. These execute
//! against a live server, covering `dataframe.rs`/`group.rs`/`session.rs` paths that a
//! server-less run reads as 0%.
//!
//! Run with: `SPARK_REMOTE=sc://localhost:15002 cargo test --test e2e_new_methods`

mod common;

use std::collections::HashMap;

use common::{session, should_run};
use spark_connect::column::{col, lit};
use spark_connect::expression::LiteralExpression;
use spark_connect::row::Value;
use spark_connect::session::SparkSession;
use spark_connect::types::DataType;

fn numeric(s: &SparkSession) -> spark_connect::dataframe::DataFrame {
    s.sql("SELECT * FROM VALUES (0,1.0),(1,2.0),(1,3.0),(2,4.0),(3,5.0) AS t(g, v)")
        .expect("numeric df")
}

#[test]
fn temp_views_and_register() {
    if !should_run() {
        return;
    }
    let spark = session();
    let df = spark.range_full(0, 5, 1, None).expect("range");

    df.create_temp_view("e2e_tv").expect("create_temp_view");
    let n = spark
        .sql("SELECT count(*) AS c FROM e2e_tv")
        .expect("sql")
        .collect()
        .expect("collect");
    assert_eq!(n.len(), 1);

    df.create_or_replace_global_temp_view("e2e_gtv")
        .expect("create_or_replace_global_temp_view");
    let _ = spark
        .sql("SELECT count(*) FROM global_temp.e2e_gtv")
        .and_then(|d| d.collect());
    // create_global_temp_view again should error (already exists) — exercise the err path.
    let _ = df.create_global_temp_view("e2e_gtv");

    df.register_temp_table("e2e_rtt")
        .expect("register_temp_table");
    let _ = spark.sql("SELECT * FROM e2e_rtt").and_then(|d| d.collect());
}

#[test]
fn register_temp_table_replaces_existing_view() {
    if !should_run() {
        return;
    }
    let spark = session();
    spark
        .range_full(0, 5, 1, None)
        .expect("range")
        .create_temp_view("e2e_rtt_rep")
        .expect("create_temp_view");

    // registerTempTable is createOrReplaceTempView in PySpark, so it replaces the view.
    spark
        .range_full(0, 2, 1, None)
        .expect("range")
        .register_temp_table("e2e_rtt_rep")
        .expect("register_temp_table over an existing view");
    let rows = spark
        .sql("SELECT count(*) AS c FROM e2e_rtt_rep")
        .expect("sql")
        .collect()
        .expect("collect");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get(0), Some(&spark_connect::row::Value::Long(2)));
}

#[test]
fn checkpoints_and_input_files_local() {
    if !should_run() {
        return;
    }
    let spark = session();
    let df = spark.range_full(0, 10, 1, None).expect("range");

    if common::spark4(&spark, "checkpoints_and_input_files_local", "checkpoints") {
        let lc = df.local_checkpoint().expect("local_checkpoint");
        assert_eq!(lc.collect().expect("collect lc").len(), 10);
        // A local checkpoint that is not eager, kept on disk, as
        // localCheckpoint(False, DISK_ONLY).
        use spark_connect::storage::StorageLevelExt;
        let lazy = df
            .local_checkpoint_with(false, Some(spark_connect_proto::StorageLevel::disk_only()))
            .expect("local_checkpoint_with");
        assert_eq!(lazy.count().expect("count lazy"), 10);
    }
    // A reliable checkpoint needs a checkpoint directory, which this server has none of.
    assert!(df.checkpoint_with(false).is_err());

    // inputFiles on a computed relation is empty; is_local is false for a range.
    assert!(df.input_files().expect("input_files").is_empty());
    assert!(!df.is_local());
    let _ = df.is_cached().expect("is_cached");
}

#[test]
fn is_local_on_server_is_the_servers_answer() {
    if !should_run() {
        return;
    }
    let spark = session();
    // A VALUES relation is local on the server, whatever the plan the client built.
    let values = spark.sql("VALUES (1)").expect("sql");
    assert!(values.is_local_on_server().expect("isLocal"));
    assert!(values.is_local_on_server().expect("isLocal again"));
    assert!(!spark
        .range(1)
        .expect("range")
        .is_local_on_server()
        .expect("isLocal"));
}

#[test]
fn stat_corr_cov_sample_by() {
    if !should_run() {
        return;
    }
    let spark = session();
    let df = numeric(&spark);

    let c = df.stat().corr("g", "v", None).expect("corr");
    let v = df.stat().cov("g", "v").expect("cov");
    // As PySpark's `df.corr` and `df.cov`, which `df.stat` calls.
    assert_eq!(df.corr("g", "v", None).expect("corr"), c);
    assert_eq!(df.cov("g", "v").expect("cov"), v);
    let rows = |df: spark_connect::dataframe::DataFrame| df.collect().expect("collect");
    assert_eq!(
        rows(df.approx_quantile(["g"], vec![0.5], 0.0)),
        rows(df.stat().approx_quantile(["g"], vec![0.5], 0.0))
    );
    assert_eq!(rows(df.crosstab("g", "g")).len(), 4);
    assert_eq!(
        rows(df.freq_items(["g"], 0.5)),
        rows(df.stat().freq_items(["g"], 0.5))
    );

    let fractions = vec![
        (lit(0).expression().clone(), 1.0),
        (lit(1).expression().clone(), 0.5),
    ];
    let sampled = df
        .stat()
        .sample_by("g", fractions, Some(42))
        .expect("sample_by")
        .collect()
        .expect("sample_by collect");
    // Non-deterministic count, but the RPC must succeed and return rows-or-none.
    assert!(sampled.len() <= 5);
}

/// As PySpark's `sampleBy`, whose seed the client chooses when none is given: every execution of
/// a sample without a seed returns the same rows, where a server that drew a seed in each planning
/// would count other rows each time.
#[test]
fn sample_by_without_a_seed_returns_the_same_rows_in_every_execution_as_pyspark() {
    if !should_run() {
        return;
    }
    let spark = session();
    let df = spark
        .sql("SELECT id, id % 2 AS k FROM range(0, 200, 1, 2)")
        .expect("sql");
    let fractions = vec![
        (lit(0).expression().clone(), 0.5),
        (lit(1).expression().clone(), 0.5),
    ];
    let sampled = df
        .stat()
        .sample_by("k", fractions, None)
        .expect("sample_by");
    let counts: Vec<i64> = (0..3).map(|_| sampled.count().expect("count")).collect();
    let collected = sampled.collect().expect("collect").len() as i64;
    assert!(
        counts.iter().all(|&count| count == collected),
        "{counts:?} and {collected}"
    );
}

#[test]
fn replace_to_with_metadata_random_split() {
    if !should_run() {
        return;
    }
    let spark = session();
    let df = numeric(&spark);

    // Replace a number in the "g" column, of ints, as PySpark's `replace(0, 9, subset=["g"])`,
    // which sends doubles; the strings of `replace` replace strings only, as PySpark's
    // `replace("0", "9", subset=["g"])`, which leaves the ints as they are.
    let g = |df: spark_connect::dataframe::DataFrame| -> Vec<Value> {
        df.collect()
            .expect("replace collect")
            .iter()
            .map(|row| row.get(0).cloned().expect("g"))
            .collect()
    };
    let ints = |values: [i32; 5]| values.map(Value::Integer).to_vec();
    assert_eq!(
        g(df.replace_literals(
            vec![(LiteralExpression::Integer(0), LiteralExpression::Integer(9))],
            Some(vec!["g"])
        )),
        ints([9, 1, 1, 2, 3])
    );
    assert_eq!(
        g(df.replace(vec![("0".to_string(), "9".to_string())], Some(vec!["g"]))),
        ints([0, 1, 1, 2, 3])
    );

    // to(): reconcile to a target schema (g -> string).
    let schema = DataType::from_ddl("g string, v double").expect("ddl");
    let toed = df.to(schema).collect().expect("to collect");
    assert_eq!(toed.len(), 5);

    // withMetadata attaches column metadata (lazy; execute to exercise the plan).
    let mut md = HashMap::new();
    md.insert("comment".to_string(), "the group".to_string());
    let with_md = df.with_metadata("g", md);
    assert_eq!(with_md.collect().expect("with_metadata collect").len(), 5);

    // randomSplit returns multiple DataFrames whose row counts sum to the input.
    let parts = df.random_split(vec![0.5, 0.5], Some(1)).unwrap();
    let total: usize = parts
        .iter()
        .map(|p| p.clone().collect().expect("split collect").len())
        .sum();
    assert_eq!(total, 5);
}

#[test]
fn exists_scalar_transpose_dedup_astable() {
    if !should_run() {
        return;
    }
    let spark = session();

    // scalar()/exists() are the subqueries of a DataFrame, as PySpark's.
    let subqueries = "subqueries of the DataFrame API";
    if common::spark4(&spark, "exists_scalar_transpose_dedup_astable", subqueries) {
        let one = spark.sql("SELECT 1 AS x").expect("sql one");
        let answer = spark.sql("SELECT 42 AS x").expect("sql");
        let rows = spark
            .range(1)
            .expect("range")
            .select(vec![one.exists().alias("e"), answer.scalar().alias("v")])
            .collect()
            .expect("subqueries");
        assert_eq!(rows[0].get(0), Some(&spark_connect::row::Value::Bool(true)));
        assert_eq!(
            rows[0].get(1),
            Some(&spark_connect::row::Value::Integer(42))
        );
    }

    // dropDuplicates on a subset.
    let df = numeric(&spark);
    let deduped = df
        .drop_duplicates(Some(vec!["g"]))
        .collect()
        .expect("dedup collect");
    assert!(deduped.len() <= 5);

    // asTable produces a usable relation alias.
    let _ = df.as_table("t_alias");

    // transpose the small df (server-side pivot of rows/cols).
    let _ = spark
        .sql("SELECT * FROM VALUES ('a', 1), ('b', 2) AS t(k, n)")
        .expect("sql")
        .transpose();
}

#[test]
fn session_stop_marks_is_stopped() {
    if !should_run() {
        return;
    }
    // Use a fresh session so stopping it doesn't affect other tests.
    let url = std::env::var("SPARK_REMOTE").unwrap_or_else(|_| "sc://localhost:15002".to_string());
    let spark = SparkSession::builder()
        .remote(&url)
        .get_or_create()
        .expect("session");
    let side = spark.new_session();
    assert!(!side.is_stopped());
    side.stop().expect("stop");
    assert!(side.is_stopped());
}

#[test]
fn with_watermark_builds_plan() {
    if !should_run() {
        return;
    }
    let spark = session();
    // with_watermark is lazy; build a plan on a timestamp column (no execution needed
    // to cover the builder). Use a batch df with a timestamp column.
    let df = spark
        .sql("SELECT CAST(id AS TIMESTAMP) AS ts, id FROM range(3)")
        .expect("ts df");
    let _wm = df.with_watermark("ts", "10 minutes");
    let _ = col("ts"); // keep the import used
}
