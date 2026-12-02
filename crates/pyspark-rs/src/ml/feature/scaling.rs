// SPDX-License-Identifier: Apache-2.0
//! Feature scaling and vector normalization.
use super::*;

feature_estimator!(PyStandardScaler, StandardScaler, PyStandardScalerModel, "StandardScaler", "org.apache.spark.ml.feature.StandardScaler", "{\"withMean\": false, \"withStd\": true, \"inputCol\": null, \"outputCol\": null}",
[
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "withMean" => ("getWithMean", get_with_mean, param_with_mean),
        "withStd" => ("getWithStd", get_with_std, param_with_std),
],
[("withMean", Bool), ("withStd", Bool), ("inputCol", Str), ("outputCol", Str)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_with_mean, "setWithMean", "withMean", Bool),
    (set_with_std, "setWithStd", "withStd", Bool),
]);

native_model! {
    PyStandardScalerModel = "StandardScalerModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.StandardScalerModel";
    params: [
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "withMean" => ("getWithMean", get_with_mean, param_with_mean),
        "withStd" => ("getWithStd", get_with_std, param_with_std),
    ];
    setters: [
        "setInputCol" => (set_input_col, "inputCol"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
        "mean" => (mean, "mean"),
        "std" => (std, "std"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];
}

feature_estimator!(PyMaxAbsScaler, MaxAbsScaler, PyMaxAbsScalerModel, "MaxAbsScaler", "org.apache.spark.ml.feature.MaxAbsScaler", "{\"inputCol\": null, \"outputCol\": null}",
[
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("inputCol", Str), ("outputCol", Str)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

native_model! {
    PyMaxAbsScalerModel = "MaxAbsScalerModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.MaxAbsScalerModel";
    params: [
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    ];
    setters: [
        "setInputCol" => (set_input_col, "inputCol"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
        "maxAbs" => (max_abs, "maxAbs"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];
}

feature_estimator!(PyMinMaxScaler, MinMaxScaler, PyMinMaxScalerModel, "MinMaxScaler", "org.apache.spark.ml.feature.MinMaxScaler", "{\"min\": 0.0, \"max\": 1.0, \"inputCol\": null, \"outputCol\": null}",
[
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "max" => ("getMax", get_max, param_max),
        "min" => ("getMin", get_min, param_min),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("min", Float), ("max", Float), ("inputCol", Str), ("outputCol", Str)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_max, "setMax", "max", Float),
    (set_min, "setMin", "min", Float),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

native_model! {
    PyMinMaxScalerModel = "MinMaxScalerModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.MinMaxScalerModel";
    params: [
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "max" => ("getMax", get_max, param_max),
        "min" => ("getMin", get_min, param_min),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    ];
    setters: [
        "setInputCol" => (set_input_col, "inputCol"),
        "setMax" => (set_max, "max"),
        "setMin" => (set_min, "min"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
        "originalMax" => (original_max, "originalMax"),
        "originalMin" => (original_min, "originalMin"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];
}

feature_estimator!(PyRobustScaler, RobustScaler, PyRobustScalerModel, "RobustScaler", "org.apache.spark.ml.feature.RobustScaler", "{\"lower\": 0.25, \"upper\": 0.75, \"withCentering\": false, \"withScaling\": true, \"inputCol\": null, \"outputCol\": null, \"relativeError\": 0.001}",
[
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "lower" => ("getLower", get_lower, param_lower),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "relativeError" => ("getRelativeError", get_relative_error, param_relative_error),
        "upper" => ("getUpper", get_upper, param_upper),
        "withCentering" => ("getWithCentering", get_with_centering, param_with_centering),
        "withScaling" => ("getWithScaling", get_with_scaling, param_with_scaling),
],
[("lower", Float), ("upper", Float), ("withCentering", Bool), ("withScaling", Bool), ("inputCol", Str), ("outputCol", Str), ("relativeError", Float)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_lower, "setLower", "lower", Float),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_relative_error, "setRelativeError", "relativeError", Float),
    (set_upper, "setUpper", "upper", Float),
    (set_with_centering, "setWithCentering", "withCentering", Bool),
    (set_with_scaling, "setWithScaling", "withScaling", Bool),
]);

native_model! {
    PyRobustScalerModel = "RobustScalerModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.RobustScalerModel";
    params: [
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "lower" => ("getLower", get_lower, param_lower),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "relativeError" => ("getRelativeError", get_relative_error, param_relative_error),
        "upper" => ("getUpper", get_upper, param_upper),
        "withCentering" => ("getWithCentering", get_with_centering, param_with_centering),
        "withScaling" => ("getWithScaling", get_with_scaling, param_with_scaling),
    ];
    setters: [
        "setInputCol" => (set_input_col, "inputCol"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
        "median" => (median, "median"),
        "range" => (range, "range"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];
}

feature_transformer!(PyNormalizer,
Normalizer,
"Normalizer",
"org.apache.spark.ml.feature.Normalizer",
"{\"p\": 2.0, \"inputCol\": null, \"outputCol\": null}",
[
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    "p" => ("getP", get_p, param_p),
],
[("p", Float), ("inputCol", Str), ("outputCol", Str)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_p, "setP", "p", Float),
]);

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyStandardScaler>(m)?;
    object::register_class::<PyStandardScalerModel>(m)?;
    object::register_class::<PyMaxAbsScaler>(m)?;
    object::register_class::<PyMaxAbsScalerModel>(m)?;
    object::register_class::<PyMinMaxScaler>(m)?;
    object::register_class::<PyMinMaxScalerModel>(m)?;
    object::register_class::<PyRobustScaler>(m)?;
    object::register_class::<PyRobustScalerModel>(m)?;
    object::register_class::<PyNormalizer>(m)?;
    Ok(())
}
