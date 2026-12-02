// SPDX-License-Identifier: Apache-2.0
//! Statistical feature selectors.
use super::*;

feature_estimator!(PyChiSqSelector, ChiSqSelector, PyChiSqSelectorModel, "ChiSqSelector", "org.apache.spark.ml.feature.ChiSqSelector", "{\"numTopFeatures\": 50, \"featuresCol\": \"features\", \"outputCol\": null, \"labelCol\": \"label\", \"selectorType\": \"numTopFeatures\", \"percentile\": 0.1, \"fpr\": 0.05, \"fdr\": 0.05, \"fwe\": 0.05}",
[
        "fdr" => ("getFdr", get_fdr, param_fdr),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "fpr" => ("getFpr", get_fpr, param_fpr),
        "fwe" => ("getFwe", get_fwe, param_fwe),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "numTopFeatures" => ("getNumTopFeatures", get_num_top_features, param_num_top_features),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "percentile" => ("getPercentile", get_percentile, param_percentile),
        "selectorType" => ("getSelectorType", get_selector_type, param_selector_type),
],
[("numTopFeatures", Int), ("featuresCol", Str), ("outputCol", Str), ("labelCol", Str), ("selectorType", Str), ("percentile", Float), ("fpr", Float), ("fdr", Float), ("fwe", Float)],
[
    (set_fdr, "setFdr", "fdr", Float),
    (set_features_col, "setFeaturesCol", "featuresCol", Str),
    (set_fpr, "setFpr", "fpr", Float),
    (set_fwe, "setFwe", "fwe", Float),
    (set_label_col, "setLabelCol", "labelCol", Str),
    (set_num_top_features, "setNumTopFeatures", "numTopFeatures", Int),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_percentile, "setPercentile", "percentile", Float),
    (set_selector_type, "setSelectorType", "selectorType", Str),
]);

native_model! {
    PyChiSqSelectorModel = "ChiSqSelectorModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.ChiSqSelectorModel";
    params: [
        "fdr" => ("getFdr", get_fdr, param_fdr),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "fpr" => ("getFpr", get_fpr, param_fpr),
        "fwe" => ("getFwe", get_fwe, param_fwe),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "numTopFeatures" => ("getNumTopFeatures", get_num_top_features, param_num_top_features),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "percentile" => ("getPercentile", get_percentile, param_percentile),
        "selectorType" => ("getSelectorType", get_selector_type, param_selector_type),
    ];
    setters: [
        "setFeaturesCol" => (set_features_col, "featuresCol"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
        "selectedFeatures" => (selected_features, "selectedFeatures"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];
}

feature_estimator!(PyUnivariateFeatureSelector, UnivariateFeatureSelector, PyUnivariateFeatureSelectorModel, "UnivariateFeatureSelector", "org.apache.spark.ml.feature.UnivariateFeatureSelector", "{\"featuresCol\": \"features\", \"outputCol\": null, \"labelCol\": \"label\", \"selectionMode\": \"numTopFeatures\"}",
[
        "featureType" => ("getFeatureType", get_feature_type, param_feature_type),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "labelType" => ("getLabelType", get_label_type, param_label_type),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "selectionMode" => ("getSelectionMode", get_selection_mode, param_selection_mode),
        "selectionThreshold" => (
            "getSelectionThreshold",
            get_selection_threshold,
            param_selection_threshold
        ),
],
[("featuresCol", Str), ("outputCol", Str), ("labelCol", Str), ("selectionMode", Str)],
[
    (set_feature_type, "setFeatureType", "featureType", Str),
    (set_features_col, "setFeaturesCol", "featuresCol", Str),
    (set_label_col, "setLabelCol", "labelCol", Str),
    (set_label_type, "setLabelType", "labelType", Str),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_selection_mode, "setSelectionMode", "selectionMode", Str),
    (set_selection_threshold, "setSelectionThreshold", "selectionThreshold", Float),
]);

native_model! {
    PyUnivariateFeatureSelectorModel = "UnivariateFeatureSelectorModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.UnivariateFeatureSelectorModel";
    params: [
        "featureType" => ("getFeatureType", get_feature_type, param_feature_type),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "labelType" => ("getLabelType", get_label_type, param_label_type),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "selectionMode" => ("getSelectionMode", get_selection_mode, param_selection_mode),
        "selectionThreshold" => (
            "getSelectionThreshold",
            get_selection_threshold,
            param_selection_threshold
        ),
    ];
    setters: [
        "setFeaturesCol" => (set_features_col, "featuresCol"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
        "selectedFeatures" => (selected_features, "selectedFeatures"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];
}

feature_estimator!(PyVarianceThresholdSelector, VarianceThresholdSelector, PyVarianceThresholdSelectorModel, "VarianceThresholdSelector", "org.apache.spark.ml.feature.VarianceThresholdSelector", "{\"featuresCol\": \"features\", \"outputCol\": null, \"varianceThreshold\": 0.0}",
[
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "varianceThreshold" => (
            "getVarianceThreshold",
            get_variance_threshold,
            param_variance_threshold
        ),
],
[("featuresCol", Str), ("outputCol", Str), ("varianceThreshold", Float)],
[
    (set_features_col, "setFeaturesCol", "featuresCol", Str),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_variance_threshold, "setVarianceThreshold", "varianceThreshold", Float),
]);

native_model! {
    PyVarianceThresholdSelectorModel = "VarianceThresholdSelectorModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.VarianceThresholdSelectorModel";
    params: [
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "varianceThreshold" => (
            "getVarianceThreshold",
            get_variance_threshold,
            param_variance_threshold
        ),
    ];
    setters: [
        "setFeaturesCol" => (set_features_col, "featuresCol"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
        "selectedFeatures" => (selected_features, "selectedFeatures"),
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
    object::register_class::<PyChiSqSelector>(m)?;
    object::register_class::<PyChiSqSelectorModel>(m)?;
    object::register_class::<PyUnivariateFeatureSelector>(m)?;
    object::register_class::<PyUnivariateFeatureSelectorModel>(m)?;
    object::register_class::<PyVarianceThresholdSelector>(m)?;
    object::register_class::<PyVarianceThresholdSelectorModel>(m)?;
    Ok(())
}
