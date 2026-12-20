//! Behavioral e2e coverage of the Column expression API: every operator is applied
//! against a live server and its results are asserted to match reference pyspark
//! semantics (arithmetic, comparison, string, casts, null handling, when/otherwise,
//! bitwise, membership, struct/array/map access, window). This both covers column.rs
//! and pins correct behavior. Run with SPARK_REMOTE set.

mod common;

use common::{session, should_run};
use spark_connect::column::{col, lit, lit_boolean, lit_double, lit_string, when, Column};
use spark_connect::dataframe::DataFrame;
use spark_connect::expression::{Expression, LiteralExpression};
use spark_connect::functions as f;
use spark_connect::row::Value;
use spark_connect::session::SparkSession;
use spark_connect::types::DataType;

fn base(s: &SparkSession) -> DataFrame {
    s.sql(
        "SELECT * FROM VALUES (1,'apple',10.0),(2,'banana',20.0),(3,NULL,30.0) \
         AS t(id, name, val)",
    )
    .expect("base df")
}
// Collect a single-column projection into typed option vectors (null -> None).
fn one(df: &DataFrame, c: Column) -> Vec<Value> {
    df.select(vec![c])
        .collect()
        .expect("collect")
        .into_iter()
        .map(|r| r.get(0).cloned().unwrap_or(Value::Null))
        .collect()
}
fn i64s(v: &[Value]) -> Vec<Option<i64>> {
    v.iter().map(|x| x.as_i64()).collect()
}
fn bools(v: &[Value]) -> Vec<Option<bool>> {
    v.iter().map(|x| x.as_bool()).collect()
}
fn strs(v: &[Value]) -> Vec<Option<String>> {
    v.iter()
        .map(|x| x.as_str().map(|s| s.to_string()))
        .collect()
}

#[test]
fn column_arithmetic_and_comparison() {
    if !should_run() {
        return;
    }
    let s = session();
    let df = base(&s);
    assert_eq!(
        i64s(&one(&df, col("id").add(lit(1)))),
        vec![Some(2), Some(3), Some(4)]
    );
    assert_eq!(
        i64s(&one(&df, col("id").sub(lit(1)))),
        vec![Some(0), Some(1), Some(2)]
    );
    assert_eq!(
        i64s(&one(&df, col("id").mul(lit(2)))),
        vec![Some(2), Some(4), Some(6)]
    );
    assert_eq!(
        i64s(&one(&df, col("id").modulo(lit(2)))),
        vec![Some(1), Some(0), Some(1)]
    );
    assert_eq!(
        i64s(&one(&df, col("id").neg())),
        vec![Some(-1), Some(-2), Some(-3)]
    );
    // comparisons
    assert_eq!(
        bools(&one(&df, col("id").gt(lit(1)))),
        vec![Some(false), Some(true), Some(true)]
    );
    assert_eq!(
        bools(&one(&df, col("id").ge(lit(2)))),
        vec![Some(false), Some(true), Some(true)]
    );
    assert_eq!(
        bools(&one(&df, col("id").lt(lit(2)))),
        vec![Some(true), Some(false), Some(false)]
    );
    assert_eq!(
        bools(&one(&df, col("id").le(lit(2)))),
        vec![Some(true), Some(true), Some(false)]
    );
    assert_eq!(
        bools(&one(&df, col("id").eq(lit(2)))),
        vec![Some(false), Some(true), Some(false)]
    );
    assert_eq!(
        bools(&one(&df, col("id").ne(lit(2)))),
        vec![Some(true), Some(false), Some(true)]
    );
    // boolean combinators
    let big_and_small = col("id").gt(lit(1)).and(col("id").lt(lit(3)));
    assert_eq!(
        bools(&one(&df, big_and_small)),
        vec![Some(false), Some(true), Some(false)]
    );
    let one_or_three = col("id").eq(lit(1)).or(col("id").eq(lit(3)));
    assert_eq!(
        bools(&one(&df, one_or_three)),
        vec![Some(true), Some(false), Some(true)]
    );
    assert_eq!(
        bools(&one(&df, col("id").gt(lit(1)).not())),
        vec![Some(true), Some(false), Some(false)]
    );
    // bitwise
    assert_eq!(
        i64s(&one(&df, col("id").bitwise_and(lit(1)))),
        vec![Some(1), Some(0), Some(1)]
    );
    assert_eq!(
        i64s(&one(&df, col("id").bitwise_or(lit(4)))),
        vec![Some(5), Some(6), Some(7)]
    );
    assert_eq!(
        i64s(&one(&df, col("id").bitwise_xor(lit(1)))),
        vec![Some(0), Some(3), Some(2)]
    );
}

#[test]
fn column_string_and_null_and_cast() {
    if !should_run() {
        return;
    }
    let s = session();
    let df = base(&s);
    // string predicates (null input -> null result)
    assert_eq!(
        bools(&one(&df, col("name").contains(lit_string("an")))),
        vec![Some(false), Some(true), None]
    );
    assert_eq!(
        bools(&one(&df, col("name").startswith(lit_string("a")))),
        vec![Some(true), Some(false), None]
    );
    assert_eq!(
        bools(&one(&df, col("name").endswith(lit_string("e")))),
        vec![Some(true), Some(false), None]
    );
    assert_eq!(
        bools(&one(&df, col("name").like("a%"))),
        vec![Some(true), Some(false), None]
    );
    assert_eq!(
        bools(&one(&df, col("name").rlike("^a"))),
        vec![Some(true), Some(false), None]
    );
    assert_eq!(
        bools(&one(&df, col("name").ilike("A%"))),
        vec![Some(true), Some(false), None]
    );
    // substr is 1-indexed
    assert_eq!(
        strs(&one(&df, col("name").substr(lit(1), lit(3)))),
        vec![Some("app".into()), Some("ban".into()), None]
    );
    assert_eq!(
        strs(&one(&df, f::upper(col("name")))),
        vec![Some("APPLE".into()), Some("BANANA".into()), None]
    );
    // null handling
    assert_eq!(
        bools(&one(&df, col("name").is_null())),
        vec![Some(false), Some(false), Some(true)]
    );
    assert_eq!(
        bools(&one(&df, col("name").is_not_null())),
        vec![Some(true), Some(true), Some(false)]
    );
    // eqNullSafe: null-safe equality
    assert_eq!(
        bools(&one(&df, col("name").eq_null_safe(lit_string("apple")))),
        vec![Some(true), Some(false), Some(false)]
    );
    // casts: double -> int
    assert_eq!(
        i64s(&one(
            &df,
            col("val").cast(spark_connect::types::DataType::Integer)
        )),
        vec![Some(10), Some(20), Some(30)]
    );
    assert_eq!(
        i64s(&one(&df, col("val").cast_str("int"))),
        vec![Some(10), Some(20), Some(30)]
    );
}

#[test]
fn column_membership_conditional_window() {
    if !should_run() {
        return;
    }
    use spark_connect::window::Window;
    let s = session();
    let df = base(&s);
    // between / isin
    assert_eq!(
        bools(&one(&df, col("id").between(lit(1), lit(2)))),
        vec![Some(true), Some(true), Some(false)]
    );
    assert_eq!(
        bools(&one(&df, col("id").isin(vec![lit(1), lit(3)]))),
        vec![Some(true), Some(false), Some(true)]
    );
    // when / otherwise
    let bucket = when(col("id").gt(lit(1)), lit_string("big")).otherwise(lit_string("small"));
    assert_eq!(
        strs(&one(&df, bucket)),
        vec![Some("small".into()), Some("big".into()), Some("big".into())]
    );
    // lit variants build valid columns
    let _ = one(&df, lit_double(1.5));
    let _ = one(&df, lit_boolean(true));
    // sort-order builders + window (over)
    let w =
        Window::partition_by(vec![col("id").expression().clone()]).order_by(Vec::<Column>::new());
    let _ = one(&df, f::sum(col("val")).over(w));
    // asc/desc builders exercised through order_by
    let _ = df
        .order_by(vec![
            col("id").asc().expression().clone(),
            col("val").desc_nulls_last().expression().clone(),
        ])
        .collect()
        .unwrap();
}

/// As PySpark's `rangeBetween(0, 0)` and `rowsBetween(-sys.maxsize, 0)`, whose frames are of the
/// current row and unbounded: the values of the official client.
#[test]
fn frames_of_the_current_row_and_unbounded_are_pysparks() {
    if !should_run() {
        return;
    }
    use spark_connect::window::{FrameBound, Window};
    let s = session();
    let df = s
        .sql("SELECT * FROM VALUES ('a', 1), ('b', 2), ('b', 3) AS t(s, v)")
        .unwrap();
    let range =
        Window::order_by(["s"]).range_between(FrameBound::Preceding(0), FrameBound::Following(0));
    assert_eq!(
        i64s(&one(&df, f::sum(col("v")).over(range))),
        vec![Some(1), Some(5), Some(5)]
    );
    let rows = Window::order_by(["s", "v"])
        .rows_between(FrameBound::Preceding(i64::MAX), FrameBound::Following(0));
    assert_eq!(
        i64s(&one(&df, f::sum(col("v")).over(rows))),
        vec![Some(1), Some(3), Some(6)]
    );
}

/// As PySpark's `F.col`, `col("*")`, and the name `*` where an API takes a column, is the star of
/// every column, and `t.*` that of the table `t`: a select, a count, a struct and its JSON read
/// the columns as PySpark's do, where a reference of a column named `*` does not resolve.
#[test]
fn a_star_of_col_or_of_a_name_reads_every_column_as_pyspark() {
    if !should_run() {
        return;
    }
    let s = session();
    let df = base(&s);
    let names = vec!["id".to_string(), "name".to_string(), "val".to_string()];
    assert_eq!(df.select(vec![col("*")]).columns().unwrap(), names);
    assert_eq!(df.select(["*"]).collect().unwrap().len(), 3);
    assert_eq!(i64s(&one(&df, f::count(col("*")))), vec![Some(3)]);
    let first = df.filter(col("id").eq(lit(1)));
    assert_eq!(
        strs(&one(&first, f::to_json(f::r#struct(["*"])))),
        vec![Some(r#"{"id":1,"name":"apple","val":10.0}"#.to_string())]
    );
    assert_eq!(df.alias("t").select(["t.*"]).columns().unwrap(), names);
    // As PySpark's `df["*"]`, the star of the DataFrame, by its plan ID: of each side of a join.
    assert_eq!(df.select(vec![df.col("*")]).columns().unwrap(), names);
    if !common::spark4(
        &s,
        "a_star_of_col",
        "the plan ID of a star, df[\"*\"] of a join",
    ) {
        return;
    }
    let other = s.range(1).unwrap();
    let joined = df
        .cross_join(&other)
        .select(vec![other.col("*"), df.col("id")]);
    assert_eq!(joined.columns().unwrap(), ["id", "id"]);
    assert_eq!(joined.collect().unwrap().len(), 3);
}

#[test]
fn column_struct_array_map_access() {
    if !should_run() {
        return;
    }
    let s = session();
    let df = s.range(1).expect("range");
    // struct field access + with/drop field
    let st = f::r#struct(vec![lit(1).alias("a"), lit(2).alias("b")]);
    assert_eq!(i64s(&one(&df, st.clone().get_field("a"))), vec![Some(1)]);
    let _ = one(&df, st.clone().with_field("c", lit(9)));
    let _ = one(&df, st.drop_fields(vec!["a"]));
    // array element access (get_item) - array is 0-indexed
    let arr = f::array(vec![lit(10), lit(20), lit(30)]);
    assert_eq!(i64s(&one(&df, arr.get_item(lit(1)))), vec![Some(20)]);
    // map value access
    let m = f::create_map(vec![lit_string("k"), lit(7)]);
    assert_eq!(i64s(&one(&df, m.get_item(lit_string("k")))), vec![Some(7)]);
}

/// `arr.getItem(None)` is declared non-nullable by the server, and its values are all null. The
/// rows, the local iterator and the Arrow batches read those nulls as PyArrow does, unchanged.
#[test]
fn null_get_item_reads_its_nulls_though_the_server_declares_it_non_nullable() {
    if !should_run() {
        return;
    }
    let s = session();
    let df = s.range(3).expect("range");
    let arr = f::array(vec![lit(10), lit(20)]);
    let null_key = Column::new(Expression::literal(LiteralExpression::null(DataType::Null)));
    let null_item = arr.get_item(null_key);

    let rows = df
        .select(vec![null_item.clone()])
        .collect()
        .expect("collect");
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|row| row.get(0) == Some(&Value::Null)));

    let iter = df
        .select(vec![null_item.clone()])
        .to_local_iterator(false)
        .expect("to_local_iterator");
    let streamed: Vec<_> = iter.collect::<Result<Vec<_>, _>>().expect("iterate");
    assert_eq!(streamed.len(), 3);
    assert!(streamed.iter().all(|row| row.get(0) == Some(&Value::Null)));

    let batches = df
        .select(vec![null_item.clone()])
        .collect_record_batches()
        .expect("collect_record_batches");
    let nulls: usize = batches.iter().map(|b| b.column(0).null_count()).sum();
    assert_eq!(nulls, 3);

    // A struct field of the same value is read with its nulls too.
    let st = f::r#struct(vec![null_item.alias("x")]);
    let rows = df.select(vec![st]).collect().expect("collect struct");
    assert_eq!(rows.len(), 3);
    let Some(Value::Struct(first)) = rows[0].get(0) else {
        panic!("a struct value, got {:?}", rows[0].get(0));
    };
    assert_eq!(first.values(), &[Value::Null]);
}
