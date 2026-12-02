// SPDX-License-Identifier: Apache-2.0
//! One-hot and target encoders.
use super::*;

feature_estimator!(PyOneHotEncoder, OneHotEncoder, PyOneHotEncoderModel, "OneHotEncoder", "org.apache.spark.ml.feature.OneHotEncoder", "{\"inputCols\": null, \"outputCols\": null, \"handleInvalid\": \"error\", \"dropLast\": true, \"inputCol\": null, \"outputCol\": null}",
[
        "dropLast" => ("getDropLast", get_drop_last, param_drop_last),
        "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
],
[("inputCols", StrList), ("outputCols", StrList), ("handleInvalid", Str), ("dropLast", Bool), ("inputCol", Str), ("outputCol", Str)],
[
    (set_drop_last, "setDropLast", "dropLast", Bool),
    (set_handle_invalid, "setHandleInvalid", "handleInvalid", Str),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_input_cols, "setInputCols", "inputCols", StrList),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_output_cols, "setOutputCols", "outputCols", StrList),
]);

native_model! {
    PyOneHotEncoderModel = "OneHotEncoderModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.OneHotEncoderModel";
    params: [
        "dropLast" => ("getDropLast", get_drop_last, param_drop_last),
        "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
    ];
    setters: [
        "setDropLast" => (set_drop_last, "dropLast"),
        "setHandleInvalid" => (set_handle_invalid, "handleInvalid"),
        "setInputCol" => (set_input_col, "inputCol"),
        "setInputCols" => (set_input_cols, "inputCols"),
        "setOutputCol" => (set_output_col, "outputCol"),
        "setOutputCols" => (set_output_cols, "outputCols"),
    ];
    properties: [
        "categorySizes" => (category_sizes, "categorySizes"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];
}

feature_estimator!(PyTargetEncoder, TargetEncoder, PyTargetEncoderModel, "TargetEncoder", "org.apache.spark.ml.feature.TargetEncoder", "{\"inputCols\": null, \"outputCols\": null, \"labelCol\": \"label\", \"handleInvalid\": \"error\", \"targetType\": \"binary\", \"smoothing\": 0.0, \"inputCol\": null, \"outputCol\": null}",
[
        "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
        "smoothing" => ("getSmoothing", get_smoothing, param_smoothing),
        "targetType" => ("getTargetType", get_target_type, param_target_type),
],
[("inputCols", StrList), ("outputCols", StrList), ("labelCol", Str), ("handleInvalid", Str), ("targetType", Str), ("smoothing", Float), ("inputCol", Str), ("outputCol", Str)],
[
    (set_handle_invalid, "setHandleInvalid", "handleInvalid", Str),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_input_cols, "setInputCols", "inputCols", StrList),
    (set_label_col, "setLabelCol", "labelCol", Str),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_output_cols, "setOutputCols", "outputCols", StrList),
    (set_smoothing, "setSmoothing", "smoothing", Float),
    (set_target_type, "setTargetType", "targetType", Str),
]);

native_model! {
    PyTargetEncoderModel = "TargetEncoderModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.TargetEncoderModel";
    params: [
        "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
        "smoothing" => ("getSmoothing", get_smoothing, param_smoothing),
        "targetType" => ("getTargetType", get_target_type, param_target_type),
    ];
    setters: [
        "setHandleInvalid" => (set_handle_invalid, "handleInvalid"),
        "setInputCol" => (set_input_col, "inputCol"),
        "setInputCols" => (set_input_cols, "inputCols"),
        "setOutputCol" => (set_output_col, "outputCol"),
        "setOutputCols" => (set_output_cols, "outputCols"),
        "setSmoothing" => (set_smoothing, "smoothing"),
    ];
    properties: [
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
    object::register_class::<PyOneHotEncoder>(m)?;
    object::register_class::<PyOneHotEncoderModel>(m)?;
    object::register_class::<PyTargetEncoder>(m)?;
    object::register_class::<PyTargetEncoderModel>(m)?;
    Ok(())
}
