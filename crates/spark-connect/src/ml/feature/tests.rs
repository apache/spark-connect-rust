// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::ml::tests::offline_session;

fn model_info(id: &str) -> proto::ml_command_result::MlOperatorInfo {
    proto::ml_command_result::MlOperatorInfo {
        r#type: Some(proto::ml_command_result::ml_operator_info::Type::ObjRef(
            proto::ObjectRef { id: id.to_string() },
        )),
        uid: Some("uid".to_string()),
        ..Default::default()
    }
}

/// The object reference of the model that the transform of `df` refers to.
fn transform_model_ref(df: &DataFrame) -> String {
    let LogicalPlan::MlTransform { ml_relation, .. } = df.plan.as_ref() else {
        panic!("expected an ML transform plan");
    };
    let Some(proto::relation::RelType::MlRelation(ml)) = &ml_relation.rel_type else {
        panic!("expected an ML relation");
    };
    let Some(proto::ml_relation::MlType::Transform(transform)) = &ml.ml_type else {
        panic!("expected a transform");
    };
    match &transform.operator {
        Some(proto::ml_relation::transform::Operator::ObjRef(reference)) => reference.id.clone(),
        other => panic!("expected the model reference, found {other:?}"),
    }
}

#[test]
fn test_all_transformer_types() {
    let transformers: Vec<Box<dyn Transformer>> = vec![
        Box::new(VectorAssembler::new()),
        Box::new(
            StringIndexer::new()
                .model_from_info(model_info("indexer-1"), &offline_session())
                .unwrap(),
        ),
        Box::new(
            MaxAbsScaler::new()
                .model_from_info(model_info("max-abs-1"), &offline_session())
                .unwrap(),
        ),
    ];

    for transformer in transformers {
        assert!(transformer.params().params.is_empty());
    }
}

#[test]
fn transform_and_fit_build_ml_transform_plans() {
    let s = offline_session();
    let df = s.range(3).unwrap();

    // A Transformer builds an MlTransform relation plan (no RPC).
    let mut va = VectorAssembler::new()
        .set_input_cols(vec!["id"])
        .set_output_col("v");
    let out = va.transform(&df).unwrap();
    assert!(matches!(out.plan.as_ref(), LogicalPlan::MlTransform { .. }));

    // A fitted StandardScaler transforms through the model that the server cached: the
    // transform refers to its object reference, as PySpark's transform of a fitted
    // model does. The fit itself needs a server, so the cached model is built here.
    let ss = StandardScaler::new()
        .set_input_col("features")
        .set_output_col("scaled");
    let mut model = ss.model_from_info(model_info("scaler-1"), &s).unwrap();
    let scaled = model.transform(&df).unwrap();
    assert!(matches!(
        scaled.plan.as_ref(),
        LogicalPlan::MlTransform { .. }
    ));
    assert_eq!(transform_model_ref(&scaled), "scaler-1");
    let _cloned = model.clone_box();
}

#[test]
fn offline_estimators_fit_and_models_transform() {
    let s = offline_session();
    let df = s.range(3).unwrap();
    // The models of the server-fitted estimators transform through their cached model;
    // this exercises the offline model wrappers. The fits are tested against a server.
    let mas = MaxAbsScaler::new().set_input_col("f").set_output_col("o");
    assert_eq!(mas.input_col(), Some("f"));
    let mut m = mas.model_from_info(model_info("max-abs-1"), &s).unwrap();
    let out = m.transform(&df).unwrap();
    assert_eq!(transform_model_ref(&out), "max-abs-1");
    let _ = m.clone_box();

    let si = StringIndexer::new().set_input_col("s").set_output_col("si");
    assert_eq!(si.output_col(), "si");
    let mut m = si.model_from_info(model_info("indexer-1"), &s).unwrap();
    let out = m.transform(&df).unwrap();
    assert_eq!(transform_model_ref(&out), "indexer-1");
    let _ = m.clone_box();

    // VectorAssembler transformer.
    let mut va = VectorAssembler::new()
        .set_input_cols(vec!["a", "b"])
        .set_output_col("v");
    assert_eq!(va.input_cols().len(), 2);
    let _ = va.transform(&df).unwrap();
}

#[test]
fn column_getters_give_the_defaults_of_spark() {
    // As Spark's HasInputCol, which has no default, and HasOutputCol, whose default is
    // `<uid>__output`, the column that the server writes when it is not set.
    let scaler = StandardScaler::new();
    assert_eq!(scaler.input_col(), None);
    assert_eq!(
        scaler.output_col(),
        format!("{}__output", scaler.operator().uid)
    );
    let scaler = scaler.set_input_col("x").set_output_col("y");
    assert_eq!(
        (scaler.input_col(), scaler.output_col()),
        (Some("x"), "y".to_string())
    );
    let max_abs = MaxAbsScaler::new();
    assert_eq!(max_abs.input_col(), None);
    assert_eq!(
        max_abs.output_col(),
        format!("{}__output", max_abs.operator().uid)
    );
    let indexer = StringIndexer::new();
    assert_eq!(indexer.input_col(), None);
    assert_eq!(
        indexer.output_col(),
        format!("{}__output", indexer.operator().uid)
    );
    let assembler = VectorAssembler::new();
    assert_eq!(
        assembler.output_col(),
        format!("{}__output", assembler.operator().uid)
    );
    // The list setters take any strings, as `set_param_string_array`.
    let assembler = assembler.set_input_cols(["a".to_string(), "b".to_string()]);
    assert_eq!(assembler.input_cols(), vec!["a", "b"]);
}
