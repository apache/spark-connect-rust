// SPDX-License-Identifier: Apache-2.0
//! Tests for shared ML operators and their interactions across algorithm families.

use super::*;

#[test]
fn java_string_hash_matches_java_hash_code() {
    // Values of `String.hashCode` in the JVM, including a negative one.
    assert_eq!(
        java_string_hash("org.apache.spark.ml.classification.RandomForestClassifier"),
        207_336_481
    );
    assert_eq!(java_string_hash("hello"), 99_162_322);
    assert_eq!(java_string_hash("polygenelubricants"), i64::from(i32::MIN));
}

// Used only by the tests below (the non-test build does not reference it).
use crate::session::SparkSession;

/// An evaluator outside this crate, which implements only the methods that were required
/// before `params_mut`: it must still compile, and it exposes no params to mutate.
struct ExternalEvaluator {
    operator: MlOperator,
    params: Params,
}

impl Evaluator for ExternalEvaluator {
    fn operator(&self) -> &MlOperator {
        &self.operator
    }

    fn params(&self) -> &Params {
        &self.params
    }

    fn evaluate(&self, _df: &DataFrame) -> spark_connect_core::error::Result<f64> {
        Ok(0.0)
    }
}

#[test]
fn evaluator_params_mut_is_optional_for_external_implementations() {
    let mut evaluator = ExternalEvaluator {
        operator: MlOperator::new("external.Evaluator", OperatorType::Evaluator),
        params: Params::new(),
    };
    assert!(evaluator.params_mut().is_none());
    assert!(evaluator.params().get_param("labelCol").is_none());
    let mut regression = RegressionEvaluator::new();
    assert!(Evaluator::params_mut(&mut regression).is_some());
}

#[test]
fn test_params_creation() {
    let params = Params::new()
        .set_param_string("inputCol", "features")
        .set_param_string("outputCol", "scaled")
        .set_param_double("mean", 0.5)
        .set_param_bool("withMean", true);

    assert!(params.get_param("inputCol").is_some());
    assert!(params.get_param("outputCol").is_some());
}

#[test]
fn test_params_null_and_empty_arrays() {
    let params = Params::new()
        .set_param_null("weightCol")
        .set_param_string_array("inputCols", &["a".to_string()]);
    let null = params.to_proto();
    assert!(matches!(
        null.params["weightCol"].literal_type,
        Some(proto::expression::literal::LiteralType::Null(_))
    ));
    assert!(!params.has_empty_array());

    let empty = Params::new().set_param_string_array("inputCols", Vec::<String>::new());
    assert!(empty.has_empty_array());
    let empty = Params::new().set_param_double_array("thresholds", []);
    assert!(empty.has_empty_array());
    assert!(!Params::new().set_param_null("x").has_empty_array());
}

#[test]
fn int_arrays_are_of_the_type_of_their_first_element_or_unsendable_as_pyspark() {
    // As PySpark's `LiteralExpression._from_value` of a list of ints: of the type of its first
    // element, an `Integer` when it fits 32 bits, else a `Long`, of every element. Of a first
    // element that fits 32 bits and another that does not, PySpark sends nothing: the `assert`
    // of the element's `LiteralExpression` fails. The list is kept for its getter, and a fit, a
    // transform and a save return the `AssertionError` (`sendable`), before any request.
    let array = |element_type: DataType, elements: Vec<LiteralExpression>| {
        LiteralExpression::Array {
            element_type: Box::new(element_type),
            elements,
        }
        .to_literal_proto()
    };
    let sent = |values: &[i64]| {
        Params::new()
            .set_param_int_array("indices", values.iter().copied())
            .sendable()
            .map(|params| params.params["indices"].clone())
    };
    let (min, max) = (i64::from(i32::MIN), i64::from(i32::MAX));
    assert_eq!(
        sent(&[min, max]).unwrap(),
        array(
            DataType::Integer,
            vec![
                LiteralExpression::Integer(i32::MIN),
                LiteralExpression::Integer(i32::MAX)
            ]
        )
    );
    assert_eq!(
        sent(&[1 << 33, 2]).unwrap(),
        array(
            DataType::Long,
            vec![LiteralExpression::Long(1 << 33), LiteralExpression::Long(2)]
        )
    );
    assert_eq!(sent(&[]).unwrap(), array(DataType::Integer, Vec::new()));
    for values in [[2, max + 1], [2, min - 1], [0, i64::MAX]] {
        let error = sent(&values).unwrap_err();
        assert_eq!(error.kind, SparkErrorKind::AssertionError, "{values:?}");
    }
    // The getter reads the list. Set again or cleared, the param is sent; a copy of the params
    // of the class keeps it unsendable.
    let slicer = VectorSlicer::new().set_indices([0, 1 << 33]);
    assert_eq!(slicer.indices(), Some(vec![0, 1 << 33]));
    assert!(slicer.params().sendable().is_err());
    assert!(slicer
        .clone()
        .set_indices([0, 2])
        .params()
        .sendable()
        .is_ok());
    let params = slicer.params().clone();
    assert!(params.clone().clear_param("indices").sendable().is_ok());
    assert!(params
        .retain_names(|name| name != "indices")
        .sendable()
        .is_ok());
    assert!(params.retain_names(|_| true).sendable().is_err());
    let mut merged = Params::new();
    merged.extend_from(&params);
    assert!(merged.sendable().is_err());
    merged.extend_from(&Params::new().set_param_int_array("indices", [0]));
    assert!(merged.sendable().is_ok());
    // A fit, a transform and a save of a session whose server is unreachable return it before
    // any request.
    let session = unreachable_session();
    let df = session.range(1).unwrap();
    let mut slicer = slicer;
    let errors = [
        Transformer::transform(&mut slicer, &df).map(|_| ()),
        QuantileDiscretizer::new()
            .set_num_buckets_array([2, 1 << 33])
            .fit(&df)
            .map(|_| ()),
        slicer.write().session(&session).save("/unsent"),
    ];
    for error in errors {
        assert_eq!(error.unwrap_err().kind, SparkErrorKind::AssertionError);
    }
}

#[test]
#[allow(deprecated)]
fn test_string_array_param_has_the_default_collation() {
    // As PySpark infers the type of a list of strings: a string of the UTF8_BINARY collation.
    let params = Params::new().set_param_string_array("inputCols", &["a".to_string()]);
    let literal = params.to_proto().params["inputCols"].clone();
    let Some(proto::expression::literal::LiteralType::Array(array)) = literal.literal_type else {
        panic!("expected an array literal");
    };
    let element_type = array.element_type.expect("element type");
    let Some(proto::data_type::Kind::String(string)) = element_type.kind else {
        panic!("expected a string element type");
    };
    assert_eq!(string.collation, "UTF8_BINARY");
}

#[test]
fn test_matrix_params_are_the_literals_of_pyspark() {
    // The bytes of `serialize_param` of PySpark 4.3.0 (`pyspark.ml.connect.serialize`) of
    // `DenseMatrix(1, 2, [0.0, -1.0])` and of
    // `SparseMatrix(2, 2, [0, 1, 2], [0, 1], [1.0, 2.0], True)`.
    use base64::{engine::general_purpose::STANDARD, Engine};
    use prost::Message;

    let dense = "wgFlCi66ASsKA3VkdBIkb3JnLmFwYWNoZS5zcGFyay5tbC5saW5hbGcuTWF0cml4VURUEgIgARICMA\
        ESAjACEgQKAgoAEgQKAgoAEhfKARQqEgoQAAAAAAAAAAAAAAAAAADwvxICGAA=";
    let sparse = "wgFwCi66ASsKA3VkdBIkb3JnLmFwYWNoZS5zcGFyay5tbC5saW5hbGcuTWF0cml4VURUEgIgABICM\
        AISAjACEgrKAQcSBQoDAAECEgnKAQYSBAoCAAESF8oBFCoSChAAAAAAAADwPwAAAAAAAABAEgIYAQ==";
    for (matrix, expected) in [
        (
            MlMatrix::Dense {
                num_rows: 1,
                num_cols: 2,
                values: vec![0.0, -1.0],
                is_transposed: false,
            },
            dense,
        ),
        (
            MlMatrix::Sparse {
                num_rows: 2,
                num_cols: 2,
                col_ptrs: vec![0, 1, 2],
                row_indices: vec![0, 1],
                values: vec![1.0, 2.0],
                is_transposed: true,
            },
            sparse,
        ),
    ] {
        let params = Params::new().set_param_matrix("lowerBoundsOnCoefficients", matrix);
        let literal = params.to_proto().params["lowerBoundsOnCoefficients"].clone();
        assert_eq!(STANDARD.encode(literal.encode_to_vec()), expected);
    }
}

#[test]
fn test_ml_operator_creation() {
    let op = MlOperator::new(
        "org.apache.spark.ml.feature.StandardScaler",
        OperatorType::Estimator,
    );
    assert_eq!(op.name, "org.apache.spark.ml.feature.StandardScaler");
    assert_eq!(op.op_type, OperatorType::Estimator);
    assert!(!op.uid.is_empty());
}

#[test]
fn test_operator_to_proto() {
    let op = MlOperator::new("test.Operator", OperatorType::Transformer);
    let proto = op.to_proto();
    assert_eq!(proto.name, "test.Operator");
    assert_eq!(proto.r#type, OperatorType::Transformer.to_proto() as i32);
}

#[test]
fn test_regression_evaluator_creation() {
    let eval = RegressionEvaluator::new()
        .set_label_col("true_label")
        .set_prediction_col("predicted")
        .set_metric_name("r2");

    assert_eq!(eval.label_col(), "true_label");
    assert_eq!(eval.prediction_col(), "predicted");
    assert_eq!(eval.metric_name(), "r2");
}

#[test]
fn test_regression_evaluator_operator_name() {
    let eval = RegressionEvaluator::new();
    let op = eval.operator();
    assert_eq!(
        op.name,
        "org.apache.spark.ml.evaluation.RegressionEvaluator"
    );
    assert_eq!(op.op_type, OperatorType::Evaluator);
}

#[test]
fn test_binary_classification_evaluator_creation() {
    let eval = BinaryClassificationEvaluator::new()
        .set_label_col("label")
        .set_raw_prediction_col("score")
        .set_metric_name("areaUnderPR");

    assert_eq!(eval.label_col(), "label");
    assert_eq!(eval.raw_prediction_col(), "score");
    assert_eq!(eval.metric_name(), "areaUnderPR");
}

#[test]
fn test_binary_classification_evaluator_operator_name() {
    let eval = BinaryClassificationEvaluator::new();
    let op = eval.operator();
    assert_eq!(
        op.name,
        "org.apache.spark.ml.evaluation.BinaryClassificationEvaluator"
    );
    assert_eq!(op.op_type, OperatorType::Evaluator);
}

#[test]
fn test_all_estimator_types() {
    let estimators: Vec<(&str, Box<dyn Estimator>)> = vec![
        ("StringIndexer", Box::new(StringIndexer::new())),
        ("MaxAbsScaler", Box::new(MaxAbsScaler::new())),
        ("LogisticRegression", Box::new(LogisticRegression::new())),
        ("Pipeline", Box::new(Pipeline::new())),
    ];

    for (name, estimator) in estimators {
        assert_eq!(
            estimator.operator().op_type,
            OperatorType::Estimator,
            "Failed for {}",
            name
        );
    }
}

#[test]
fn test_all_evaluator_types() {
    let evaluators: Vec<(&str, Box<dyn Evaluator>)> = vec![
        ("RegressionEvaluator", Box::new(RegressionEvaluator::new())),
        (
            "BinaryClassificationEvaluator",
            Box::new(BinaryClassificationEvaluator::new()),
        ),
    ];

    for (name, evaluator) in evaluators {
        assert_eq!(
            evaluator.operator().op_type,
            OperatorType::Evaluator,
            "Failed for {}",
            name
        );
    }
}

// gRPC connects lazily, so a session builds offline; fit/transform on the ML
// operators only build plans (no RPC until collect), so these run server-free.
pub(super) fn offline_session() -> SparkSession {
    SparkSession::builder()
        .remote("sc://localhost:15002")
        .get_or_create()
        .expect("session")
}

/// A session of an unreachable server, without retries: a request fails at once, of the
/// error of its connection, so the error of a check before any request is the check's.
fn unreachable_session() -> SparkSession {
    let builder = spark_connect_core::channel::ChannelBuilder::parse("sc://127.0.0.1:1")
        .expect("a valid URL");
    let mut client = spark_connect_core::runtime::block_on(
        spark_connect_core::client::SparkConnectClient::connect(&builder),
    )
    .expect("a client");
    client.set_retry_policy(spark_connect_core::retries::RetryPolicy::no_retries());
    SparkSession::new(client)
}

#[test]
fn list_and_int_params_use_the_jvm_literal_types() {
    use proto::expression::literal::LiteralType as L;
    // An Array[String] param (inputCols) is an array literal of string
    // elements, as PySpark sends a list; the server rejects a string ("not an array").
    let va = VectorAssembler::new().set_input_cols(vec!["a", "b"]);
    let (name, params, expected) = ("inputCols", va.params(), vec!["a", "b"]);
    let Some(L::Array(array)) = params.to_proto().params[name].literal_type.clone() else {
        panic!("{name} is not an array literal");
    };
    #[allow(deprecated)]
    let element_type = array.element_type.as_ref().and_then(|t| t.kind.clone());
    assert!(
        matches!(element_type, Some(proto::data_type::Kind::String(_))),
        "{name} element type"
    );
    let elements: Vec<_> = array
        .elements
        .iter()
        .map(|e| e.literal_type.clone())
        .collect();
    let expected: Vec<_> = expected
        .iter()
        .map(|s| Some(L::String(s.to_string())))
        .collect();
    assert_eq!(elements, expected, "{name}");

    // Int params are Integer literals when the value fits 32 bits, as PySpark sends a Python
    // int; the JVM param is an IntParam (maxIter).
    let lr = LogisticRegression::new().set_max_iter(5);
    let params = lr.params().to_proto().params;
    assert_eq!(params["maxIter"].literal_type, Some(L::Integer(5)));
}

#[test]
fn params_int_and_proto_roundtrip() {
    let p = Params::new()
        .set_param_int("maxIter", 7)
        .set_param_string("inputCol", "x");
    assert!(p.get_param("maxIter").is_some());
    assert!(p.get_param("missing").is_none());

    let proto_p = p.to_proto();
    assert!(proto_p.params.contains_key("maxIter"));
    let back = Params::from_proto(&proto_p);
    assert!(back.get_param("inputCol").is_some());
    assert!(back.get_param("maxIter").is_some());
}

#[test]
fn ml_operator_with_uid_and_proto_roundtrip() {
    let op = MlOperator::with_uid("test.Op", "uid-123", OperatorType::Model);
    assert_eq!(op.uid, "uid-123");
    let proto_op = op.to_proto();
    assert_eq!(proto_op.uid, "uid-123");
    let back = MlOperator::from_proto(&proto_op);
    assert_eq!(back.name, "test.Op");
    assert_eq!(back.op_type, OperatorType::Model);
}

#[test]
fn operator_type_proto_roundtrip_all_variants() {
    for t in [
        OperatorType::Estimator,
        OperatorType::Transformer,
        OperatorType::Evaluator,
        OperatorType::Model,
    ] {
        assert_eq!(OperatorType::from_proto(t.to_proto() as i32), t);
    }
}

#[test]
fn multiclass_evaluator_creation_and_getters() {
    let e = MulticlassClassificationEvaluator::new()
        .set_label_col("y")
        .set_prediction_col("p")
        .set_metric_name("accuracy");
    assert_eq!(e.label_col(), "y");
    assert_eq!(e.prediction_col(), "p");
    assert_eq!(e.metric_name(), "accuracy");
    assert_eq!(e.operator().op_type, OperatorType::Evaluator);
    assert_eq!(
        e.operator().name,
        "org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator"
    );
    assert_eq!(
        MulticlassClassificationEvaluator::default().metric_name(),
        "f1"
    );
}

#[test]
fn generated_uids_name_the_class_as_pyspark() {
    // As PySpark's `Identifiable._randomUID` and Spark's `Identifiable.randomUID`: the
    // simple name of the class and 12 hex digits, which the server's messages show.
    for (name, prefix) in [
        ("org.apache.spark.ml.clustering.KMeans", "KMeans_"),
        ("org.apache.spark.ml.Pipeline", "Pipeline_"),
        ("Unqualified", "Unqualified_"),
    ] {
        let uid = MlOperator::new(name, OperatorType::Estimator).uid;
        let hex = uid.strip_prefix(prefix).unwrap_or_else(|| panic!("{uid}"));
        assert_eq!(hex.len(), 12, "{uid}");
        assert!(
            hex.chars()
                .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)),
            "{uid}"
        );
    }
    assert_ne!(KMeans::new().operator().uid, KMeans::new().operator().uid);
    assert!(RandomForestClassifier::new()
        .operator()
        .uid
        .starts_with("RandomForestClassifier_"));
}

#[test]
fn seeds_are_sent_as_pyspark_sends_a_python_int() {
    // A seed, a JVM Long, is the narrowest integer literal that holds it, as PySpark sends
    // a Python int, for every estimator that has one.
    use proto::expression::literal::LiteralType as L;
    let sent = |params: &Params| params.to_proto().params["seed"].literal_type.clone();
    for (seed, expected) in [
        (7, L::Integer(7)),
        (i64::from(i32::MIN), L::Integer(i32::MIN)),
        (1 << 31, L::Long(1 << 31)),
    ] {
        let kmeans = KMeans::new().set_seed(seed);
        assert_eq!(sent(kmeans.params()), Some(expected.clone()));
        let gm = GaussianMixture::new().set_seed(seed);
        assert_eq!(sent(gm.params()), Some(expected.clone()));
        let bkm = BisectingKMeans::new().set_seed(seed);
        assert_eq!(sent(bkm.params()), Some(expected.clone()));
        let forest = RandomForestClassifier::new().set_seed(seed);
        assert_eq!(sent(forest.params()), Some(expected.clone()));
        let tree = DecisionTreeClassifier::new().set_seed(seed);
        assert_eq!(sent(tree.params()), Some(expected.clone()));
        let tree_regressor = DecisionTreeRegressor::new().set_seed(seed);
        assert_eq!(sent(tree_regressor.params()), Some(expected.clone()));
        let gbt = GBTClassifier::new().set_seed(seed);
        assert_eq!(sent(gbt.params()), Some(expected.clone()));
        let gbtr = GBTRegressor::new().set_seed(seed);
        assert_eq!(sent(gbtr.params()), Some(expected));
    }
}

#[test]
fn native_estimators_get_their_params_or_the_spark_defaults() {
    // Every native estimator has a getter of each param: the value that is set, else the
    // default of Spark (None for a param that has none).
    let km = KMeans::new();
    macro_rules! all {
        ($km:expr) => {{
            let km: &KMeans = &$km;
            (
                (
                    km.features_col(),
                    km.prediction_col(),
                    km.k(),
                    km.init_mode(),
                ),
                (km.init_steps(), km.tol(), km.max_iter(), km.seed()),
                (km.distance_measure(), km.weight_col(), km.solver()),
                km.max_block_size_in_mb(),
            )
        }};
    }
    assert_eq!(
        all!(km),
        (
            ("features", "prediction", 2, "k-means||"),
            (
                2,
                1e-4,
                20,
                java_string_hash("org.apache.spark.ml.clustering.KMeans")
            ),
            ("euclidean", None, "auto"),
            0.0
        )
    );
    let km = km
        .set_features_col("f")
        .set_prediction_col("p")
        .set_k(3)
        .set_init_mode("random")
        .set_init_steps(4)
        .set_tol(0.5)
        .set_max_iter(7)
        .set_seed(1 << 40)
        .set_distance_measure("cosine")
        .set_weight_col("w")
        .set_solver("row")
        .set_max_block_size_in_mb(1.5);
    assert_eq!(
        all!(km),
        (
            ("f", "p", 3, "random"),
            (4, 0.5, 7, 1 << 40),
            ("cosine", Some("w"), "row"),
            1.5
        )
    );

    let svc = LinearSVC::new();
    macro_rules! all {
        ($s:expr) => {{
            let s: &LinearSVC = &$s;
            (
                (s.features_col(), s.label_col(), s.prediction_col()),
                (s.raw_prediction_col(), s.max_iter(), s.reg_param(), s.tol()),
                (s.fit_intercept(), s.standardization(), s.threshold()),
                (
                    s.weight_col(),
                    s.aggregation_depth(),
                    s.max_block_size_in_mb(),
                ),
            )
        }};
    }
    assert_eq!(
        all!(svc),
        (
            ("features", "label", "prediction"),
            ("rawPrediction", 100, 0.0, 1e-6),
            (true, true, 0.0),
            (None, 2, 0.0)
        )
    );
    let svc = svc
        .set_features_col("f")
        .set_label_col("l")
        .set_prediction_col("p")
        .set_raw_prediction_col("r")
        .set_max_iter(5)
        .set_reg_param(0.1)
        .set_tol(0.2)
        .set_fit_intercept(false)
        .set_standardization(false)
        .set_threshold(0.3)
        .set_weight_col("w")
        .set_aggregation_depth(3)
        .set_max_block_size_in_mb(1.5);
    assert_eq!(
        all!(svc),
        (
            ("f", "l", "p"),
            ("r", 5, 0.1, 0.2),
            (false, false, 0.3),
            (Some("w"), 3, 1.5)
        )
    );

    let lr = LinearRegression::new();
    macro_rules! all {
        ($r:expr) => {{
            let r: &LinearRegression = &$r;
            (
                (
                    r.features_col(),
                    r.label_col(),
                    r.prediction_col(),
                    r.max_iter(),
                ),
                (
                    r.reg_param(),
                    r.elastic_net_param(),
                    r.tol(),
                    r.fit_intercept(),
                ),
                (r.standardization(), r.solver(), r.weight_col()),
                (r.aggregation_depth(), r.loss(), r.epsilon()),
                r.max_block_size_in_mb(),
            )
        }};
    }
    assert_eq!(
        all!(lr),
        (
            ("features", "label", "prediction", 100),
            (0.0, 0.0, 1e-6, true),
            (true, "auto", None),
            (2, "squaredError", 1.35),
            0.0
        )
    );
    let lr = lr
        .set_features_col("f")
        .set_label_col("l")
        .set_prediction_col("p")
        .set_max_iter(5)
        .set_reg_param(0.1)
        .set_elastic_net_param(0.2)
        .set_tol(0.3)
        .set_fit_intercept(false)
        .set_standardization(false)
        .set_solver("normal")
        .set_weight_col("w")
        .set_aggregation_depth(3)
        .set_loss("huber")
        .set_epsilon(1.5)
        .set_max_block_size_in_mb(2.5);
    assert_eq!(
        all!(lr),
        (
            ("f", "l", "p", 5),
            (0.1, 0.2, 0.3, false),
            (false, "normal", Some("w")),
            (3, "huber", 1.5),
            2.5
        )
    );

    let rf = RandomForestClassifier::new();
    macro_rules! all {
        ($f:expr) => {{
            let f: &RandomForestClassifier = &$f;
            (
                (f.features_col(), f.label_col(), f.prediction_col()),
                (f.probability_col(), f.raw_prediction_col(), f.max_depth()),
                (f.max_bins(), f.min_instances_per_node(), f.min_info_gain()),
                (f.prune_tree(), f.max_memory_in_mb(), f.cache_node_ids()),
                (f.checkpoint_interval(), f.impurity(), f.num_trees()),
                (f.feature_subset_strategy(), f.seed(), f.subsampling_rate()),
                (
                    f.leaf_col(),
                    f.min_weight_fraction_per_node(),
                    f.weight_col(),
                ),
                (f.bootstrap(), f.thresholds()),
            )
        }};
    }
    assert_eq!(
        all!(rf),
        (
            ("features", "label", "prediction"),
            ("probability", "rawPrediction", 5),
            (32, 1, 0.0),
            (true, 256, false),
            (10, "gini", 20),
            (
                "auto",
                java_string_hash("org.apache.spark.ml.classification.RandomForestClassifier"),
                1.0
            ),
            ("", 0.0, None),
            (true, None)
        )
    );
    let rf = rf
        .set_features_col("f")
        .set_label_col("l")
        .set_prediction_col("p")
        .set_probability_col("pr")
        .set_raw_prediction_col("r")
        .set_max_depth(3)
        .set_max_bins(16)
        .set_min_instances_per_node(2)
        .set_min_info_gain(0.1)
        .set_prune_tree(false)
        .set_max_memory_in_mb(64)
        .set_cache_node_ids(true)
        .set_checkpoint_interval(-1)
        .set_impurity("entropy")
        .set_num_trees(7)
        .set_feature_subset_strategy("all")
        .set_seed(5)
        .set_subsampling_rate(0.5)
        .set_leaf_col("leaves")
        .set_min_weight_fraction_per_node(0.2)
        .set_weight_col("w")
        .set_bootstrap(false)
        .set_thresholds([0.25, 0.75]);
    assert_eq!(
        all!(rf),
        (
            ("f", "l", "p"),
            ("pr", "r", 3),
            (16, 2, 0.1),
            (false, 64, true),
            (-1, "entropy", 7),
            ("all", 5, 0.5),
            ("leaves", 0.2, Some("w")),
            (false, Some(vec![0.25, 0.75]))
        )
    );

    let logistic = LogisticRegression::new();
    assert_eq!(
        (
            logistic.features_col(),
            logistic.label_col(),
            logistic.prediction_col(),
            logistic.max_iter()
        ),
        ("features", "label", "prediction", 100)
    );
    let cv = CrossValidator::new();
    assert_eq!((cv.num_folds(), cv.parallelism()), (3, 1));
    // The default seed is random of each validator, as PySpark's of the hash of the name of
    // its class differs between processes.
    assert_eq!(cv.seed(), cv.seed());
    let cv = cv.set_num_folds(5).set_parallelism(2).set_seed(9);
    assert_eq!((cv.num_folds(), cv.parallelism(), cv.seed()), (5, 2, 9));
}

#[test]
fn getters_read_the_params_that_are_sent() {
    // The getters read the params themselves, so that a change through `params_mut` is
    // the value of the getter too. A Long literal of an Int param wraps to 32 bits, as the
    // server's `intValue` reads it.
    let mut lr = LogisticRegression::new().set_label_col("y").set_max_iter(5);
    let params = std::mem::take(lr.params_mut());
    *lr.params_mut() = params
        .set_param_int("maxIter", (1 << 33) + 3)
        .clear_param("labelCol");
    assert_eq!((lr.max_iter(), lr.label_col()), (3, "label"));

    let mut evaluator = RegressionEvaluator::new().set_metric_name("r2");
    assert_eq!(evaluator.metric_name(), "r2");
    let params = std::mem::take(evaluator.params_mut());
    *evaluator.params_mut() = params.clear_param("metricName");
    assert_eq!(evaluator.metric_name(), "rmse");
    assert!(evaluator.params().to_proto().params.is_empty());

    let mut va = VectorAssembler::new().set_input_cols(vec!["a", "b"]);
    assert_eq!(va.input_cols(), ["a", "b"]);
    let params = std::mem::take(va.params_mut());
    *va.params_mut() = params.set_param_string_array("inputCols", ["c"]);
    assert_eq!(va.input_cols(), ["c"]);
}

#[test]
fn ml_string_array_reads_an_array_of_strings() {
    use proto::expression::literal::{Array, LiteralType as L};
    let string = |value: &str| proto::expression::Literal {
        literal_type: Some(L::String(value.into())),
        ..Default::default()
    };
    let array = |elements| proto::expression::Literal {
        literal_type: Some(L::Array(Array {
            elements,
            ..Default::default()
        })),
        ..Default::default()
    };
    assert_eq!(
        ml_string_array(array(vec![string("i"), string("me")])).unwrap(),
        ["i", "me"]
    );
    assert!(ml_string_array(string("i")).is_err());
    let long = proto::expression::Literal {
        literal_type: Some(L::Long(1)),
        ..Default::default()
    };
    assert!(ml_string_array(array(vec![long])).is_err());
}

/// The references that a model gives to the parts of the plans of the summary dataset of its
/// training summary, those of a OneVsRestModel, a PipelineModel and the validator models of
/// such models, and those that the owner of the DataFrame of a method of a summary gives, of
/// the summary dataset and of its arguments, are every reference to those parts, as a Python
/// wrapper counts them for the garbage collector (see `crate::gc`); a model cleared of them
/// gives none, and the others stay exact.
#[test]
fn held_parts_of_models_are_every_reference_to_the_parts_of_their_summary_datasets() {
    use crate::gc::tests::assert_exact;
    use crate::ml::object::{attribute_relation, FetchArg};
    let session = SparkSession::builder()
        .remote("sc://localhost:15002")
        .get_or_create()
        .expect("session");
    let relation = proto::Relation {
        common: None,
        rel_type: Some(proto::relation::RelType::Sql(proto::Sql {
            query: "SELECT 1 AS id".to_string(),
            ..Default::default()
        })),
    };
    let train = DataFrame::from_relation(session.clone(), relation, Some(Arc::new(7u8)))
        .expect("relation")
        .filter(crate::functions::col("id").gt(crate::column::lit(0)));
    let other = session.range(2).expect("range");
    let regression = LinearRegressionModel::with_test_summary(&train);
    let kmeans = KMeansModel::with_test_summary(&train);
    assert_eq!(regression.held_parts().len(), 1);
    let one_vs_rest =
        OneVsRestModel::new(&session, vec![regression.clone_box(), kmeans.clone_box()]);
    let pipeline = PipelineModel::of_stages(vec![PipelineStage::Model(kmeans.clone_box())]);
    let cross_validator = CrossValidatorModel::of_models(
        regression.clone_box(),
        Some(vec![vec![kmeans.clone_box(), regression.clone_box()]]),
    );
    let split = TrainValidationSplitModel::of_models(
        kmeans.clone_box(),
        Some(vec![regression.clone_box()]),
    );
    let summary = regression.training_summary().cloned().expect("a summary");
    let predictions = attribute_relation(&summary, "predictions", Vec::new()).expect("relation");
    let of_argument = attribute_relation(&summary, "roc", vec![FetchArg::Input(other.clone())])
        .expect("relation");
    let mut regression = regression;
    assert_exact(
        &[
            train.held_parts(),
            other.held_parts(),
            regression.held_parts(),
            kmeans.held_parts(),
            one_vs_rest.held_parts(),
            pipeline.held_parts(),
            cross_validator.held_parts(),
            split.held_parts(),
            summary.held_parts(),
            predictions.held_parts(),
            of_argument.held_parts(),
        ]
        .concat(),
    );
    regression.clear_held_parts();
    assert!(regression.held_parts().is_empty());
    assert!(!regression.has_summary());
    assert_exact(
        &[
            train.held_parts(),
            other.held_parts(),
            kmeans.held_parts(),
            one_vs_rest.held_parts(),
            pipeline.held_parts(),
            cross_validator.held_parts(),
            split.held_parts(),
            summary.held_parts(),
            predictions.held_parts(),
            of_argument.held_parts(),
        ]
        .concat(),
    );
    let mut one_vs_rest = one_vs_rest;
    one_vs_rest.clear_held_parts();
    assert!(one_vs_rest.held_parts().is_empty());
    let mut cross_validator = cross_validator;
    cross_validator.clear_held_parts();
    assert!(cross_validator.held_parts().is_empty());
    let mut split = split;
    split.clear_held_parts();
    assert!(split.held_parts().is_empty());
    // The objects of the models, which this test does not delete.
    std::mem::forget((regression, kmeans, one_vs_rest, pipeline, summary));
    std::mem::forget((cross_validator, split));
    std::mem::forget((predictions, of_argument));
}
