// SPDX-License-Identifier: Apache-2.0
//! Principal component analysis.
use super::*;

feature_estimator!(PyPCA, PCA, PyPCAModel, "PCA", "org.apache.spark.ml.feature.PCA", "{\"k\": null, \"inputCol\": null, \"outputCol\": null}",
[
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "k" => ("getK", get_k, param_k),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("k", Int), ("inputCol", Str), ("outputCol", Str)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_k, "setK", "k", Int),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

native_model! {
    PyPCAModel = "PCAModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.PCAModel";
    params: [
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "k" => ("getK", get_k, param_k),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    ];
    setters: [
        "setInputCol" => (set_input_col, "inputCol"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
        "explainedVariance" => (explained_variance, "explainedVariance"),
        "pc" => (pc, "pc"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyPCA>(m)?;
    object::register_class::<PyPCAModel>(m)?;
    Ok(())
}
