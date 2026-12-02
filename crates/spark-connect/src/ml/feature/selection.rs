// SPDX-License-Identifier: Apache-2.0
//! Statistical feature selectors.
use super::*;

feature_estimator!(
    /// PySpark deprecates `ChiSqSelector` since 3.1.0, in favor of [`UnivariateFeatureSelector`].
    ChiSqSelector,
    ChiSqSelectorModel,
    "ChiSqSelectorModel",
    [
        "fdr",
        "featuresCol",
        "fpr",
        "fwe",
        "labelCol",
        "numTopFeatures",
        "outputCol",
        "percentile",
        "selectorType"
    ]
);
feature_params! { ChiSqSelector {
    set_fdr(value: f64) => "fdr", set_param_double; fdr -> f64 = |this| this.params.double_or("fdr", 0.05);
    set_features_col(value: &str) => "featuresCol", set_param_string; features_col -> &str = |this| this.params.string_or("featuresCol", "features");
    set_fpr(value: f64) => "fpr", set_param_double; fpr -> f64 = |this| this.params.double_or("fpr", 0.05);
    set_fwe(value: f64) => "fwe", set_param_double; fwe -> f64 = |this| this.params.double_or("fwe", 0.05);
    set_label_col(value: &str) => "labelCol", set_param_string; label_col -> &str = |this| this.params.string_or("labelCol", "label");
    set_num_top_features(value: i32) => "numTopFeatures", set_param_int32; num_top_features -> i32 = |this| this.params.int_or("numTopFeatures", 50);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_percentile(value: f64) => "percentile", set_param_double; percentile -> f64 = |this| this.params.double_or("percentile", 0.1);
    set_selector_type(value: &str) => "selectorType", set_param_string; selector_type -> &str = |this| this.params.string_or("selectorType", "numTopFeatures");
} }
feature_params! { ChiSqSelectorModel {
    fdr -> f64 = |this| this.params.double_or("fdr", 0.05) => "fdr";
    set_features_col(value: &str) => "featuresCol", set_param_string;
    features_col -> &str = |this| this.params.string_or("featuresCol", "features");
    fpr -> f64 = |this| this.params.double_or("fpr", 0.05) => "fpr";
    fwe -> f64 = |this| this.params.double_or("fwe", 0.05) => "fwe";
    label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
    num_top_features -> i32 =
        |this| this.params.int_or("numTopFeatures", 50) => "numTopFeatures";
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    percentile -> f64 = |this| this.params.double_or("percentile", 0.1) => "percentile";
    selector_type -> &str =
        |this| this.params.string_or("selectorType", "numTopFeatures") => "selectorType";
} }

impl ChiSqSelectorModel {
    /// The indices of the selected features, as `ChiSqSelectorModel.selectedFeatures`.
    pub fn selected_features(&self) -> MlResult<Vec<i32>> {
        ints_of(
            "selectedFeatures",
            model_value(&self.cached, "selectedFeatures")?,
        )
    }
}

feature_estimator!(
    UnivariateFeatureSelector,
    UnivariateFeatureSelectorModel,
    "UnivariateFeatureSelectorModel",
    [
        "featureType",
        "featuresCol",
        "labelCol",
        "labelType",
        "outputCol",
        "selectionMode",
        "selectionThreshold"
    ]
);
feature_params! { UnivariateFeatureSelector {
    set_feature_type(value: &str) => "featureType", set_param_string; feature_type -> Option<&str> = |this| this.params.string_opt("featureType");
    set_features_col(value: &str) => "featuresCol", set_param_string; features_col -> &str = |this| this.params.string_or("featuresCol", "features");
    set_label_col(value: &str) => "labelCol", set_param_string; label_col -> &str = |this| this.params.string_or("labelCol", "label");
    set_label_type(value: &str) => "labelType", set_param_string; label_type -> Option<&str> = |this| this.params.string_opt("labelType");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_selection_mode(value: &str) => "selectionMode", set_param_string; selection_mode -> &str = |this| this.params.string_or("selectionMode", "numTopFeatures");
    set_selection_threshold(value: f64) => "selectionThreshold", set_param_double; selection_threshold -> Option<f64> = |this| this.params.get_param("selectionThreshold").map(|_| this.params.double_or("selectionThreshold", 0.0));
} }
feature_params! { UnivariateFeatureSelectorModel {
    feature_type -> Option<&str> =
        |this| this.params.string_opt("featureType") => "featureType";
    set_features_col(value: &str) => "featuresCol", set_param_string;
    features_col -> &str = |this| this.params.string_or("featuresCol", "features");
    label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
    label_type -> Option<&str> = |this| this.params.string_opt("labelType") => "labelType";
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    selection_mode -> &str =
        |this| this.params.string_or("selectionMode", "numTopFeatures") => "selectionMode";
    selection_threshold -> Option<f64> =
        |this| this.params.double_opt("selectionThreshold") => "selectionThreshold";
} }

impl UnivariateFeatureSelectorModel {
    /// The indices of the selected features, as
    /// `UnivariateFeatureSelectorModel.selectedFeatures`.
    pub fn selected_features(&self) -> MlResult<Vec<i32>> {
        ints_of(
            "selectedFeatures",
            model_value(&self.cached, "selectedFeatures")?,
        )
    }
}

feature_estimator!(
    VarianceThresholdSelector,
    VarianceThresholdSelectorModel,
    "VarianceThresholdSelectorModel",
    ["featuresCol", "outputCol", "varianceThreshold"]
);
feature_params! { VarianceThresholdSelector {
    set_features_col(value: &str) => "featuresCol", set_param_string; features_col -> &str = |this| this.params.string_or("featuresCol", "features");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_variance_threshold(value: f64) => "varianceThreshold", set_param_double; variance_threshold -> f64 = |this| this.params.double_or("varianceThreshold", 0.0);
} }
feature_params! { VarianceThresholdSelectorModel {
    set_features_col(value: &str) => "featuresCol", set_param_string;
    features_col -> &str = |this| this.params.string_or("featuresCol", "features");
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    variance_threshold -> Option<f64> =
        |this| this.params.double_opt("varianceThreshold") => "varianceThreshold";
} }

impl VarianceThresholdSelectorModel {
    /// The indices of the selected features, as
    /// `VarianceThresholdSelectorModel.selectedFeatures`.
    pub fn selected_features(&self) -> MlResult<Vec<i32>> {
        ints_of(
            "selectedFeatures",
            model_value(&self.cached, "selectedFeatures")?,
        )
    }
}
