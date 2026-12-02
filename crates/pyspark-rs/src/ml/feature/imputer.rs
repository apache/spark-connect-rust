// SPDX-License-Identifier: Apache-2.0
//! Missing value imputation.
use super::*;

feature_estimator!(PyImputer, Imputer, PyImputerModel, "Imputer", "org.apache.spark.ml.feature.Imputer", "{\"strategy\": \"mean\", \"missingValue\": {\"float\": \"nan\"}, \"inputCols\": null, \"outputCols\": null, \"inputCol\": null, \"outputCol\": null, \"relativeError\": 0.001}",
[
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
        "missingValue" => ("getMissingValue", get_missing_value, param_missing_value),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
        "relativeError" => ("getRelativeError", get_relative_error, param_relative_error),
        "strategy" => ("getStrategy", get_strategy, param_strategy),
],
[("strategy", Str), ("missingValue", Float), ("inputCols", StrList), ("outputCols", StrList), ("inputCol", Str), ("outputCol", Str), ("relativeError", Float)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_input_cols, "setInputCols", "inputCols", StrList),
    (set_missing_value, "setMissingValue", "missingValue", Float),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_output_cols, "setOutputCols", "outputCols", StrList),
    (set_relative_error, "setRelativeError", "relativeError", Float),
    (set_strategy, "setStrategy", "strategy", Str),
]);

native_model! {
    PyImputerModel = "ImputerModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.ImputerModel";
    params: [
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
        "missingValue" => ("getMissingValue", get_missing_value, param_missing_value),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
        "relativeError" => ("getRelativeError", get_relative_error, param_relative_error),
        "strategy" => ("getStrategy", get_strategy, param_strategy),
    ];
    setters: [
        "setInputCol" => (set_input_col, "inputCol"),
        "setInputCols" => (set_input_cols, "inputCols"),
        "setOutputCol" => (set_output_col, "outputCol"),
        "setOutputCols" => (set_output_cols, "outputCols"),
    ];
    properties: [
    ];
    methods: [];
    relations: [
        "surrogateDF" => (surrogate_df, "surrogateDF"),
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyImputer>(m)?;
    object::register_class::<PyImputerModel>(m)?;
    Ok(())
}
