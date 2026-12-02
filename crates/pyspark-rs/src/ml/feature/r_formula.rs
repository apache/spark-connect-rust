// SPDX-License-Identifier: Apache-2.0
//! R formula feature and label transformations.
use super::*;

feature_estimator!(PyRFormula, RFormula, PyRFormulaModel, "RFormula", "org.apache.spark.ml.feature.RFormula", "{\"formula\": null, \"featuresCol\": \"features\", \"labelCol\": \"label\", \"forceIndexLabel\": false, \"stringIndexerOrderType\": \"frequencyDesc\", \"handleInvalid\": \"error\"}",
[
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "forceIndexLabel" => ("getForceIndexLabel", get_force_index_label, param_force_index_label),
        "formula" => ("getFormula", get_formula, param_formula),
        "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "stringIndexerOrderType" => (
            "getStringIndexerOrderType",
            get_string_indexer_order_type,
            param_string_indexer_order_type
        ),
],
[("formula", Str), ("featuresCol", Str), ("labelCol", Str), ("forceIndexLabel", Bool), ("stringIndexerOrderType", Str), ("handleInvalid", Str)],
[
    (set_features_col, "setFeaturesCol", "featuresCol", Str),
    (set_force_index_label, "setForceIndexLabel", "forceIndexLabel", Bool),
    (set_formula, "setFormula", "formula", Str),
    (set_handle_invalid, "setHandleInvalid", "handleInvalid", Str),
    (set_label_col, "setLabelCol", "labelCol", Str),
    (set_string_indexer_order_type, "setStringIndexerOrderType", "stringIndexerOrderType", Str),
]);

native_model! {
    PyRFormulaModel = "RFormulaModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.RFormulaModel";
    params: [
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "forceIndexLabel" => ("getForceIndexLabel", get_force_index_label, param_force_index_label),
        "formula" => ("getFormula", get_formula, param_formula),
        "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "stringIndexerOrderType" => (
            "getStringIndexerOrderType",
            get_string_indexer_order_type,
            param_string_indexer_order_type
        ),
    ];
    setters: [];
    properties: [
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];

    /// `RFormulaModel(<the server's resolved formula>) (uid=<uid>)`, as PySpark's `__str__` (of
    /// its `resolvedFormulaString`).
    fn __str__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let target = slf.try_borrow()?.core.target()?;
        let out = crate::ml::object::fetch_py(py, &target, "resolvedFormulaString", &[])?;
        let formula = crate::ml::object::fetch_output_to_py(py, out)?;
        Ok(format!(
            "RFormulaModel({}) (uid={})",
            formula.bind(py).str()?,
            slf.getattr("uid")?.str()?
        ))
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyRFormula>(m)?;
    object::register_class::<PyRFormulaModel>(m)?;
    Ok(())
}
