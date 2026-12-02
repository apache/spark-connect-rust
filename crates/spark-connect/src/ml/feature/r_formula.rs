// SPDX-License-Identifier: Apache-2.0
//! R formula feature and label transformations.
use super::*;

feature_estimator!(
    RFormula,
    RFormulaModel,
    "RFormulaModel",
    [
        "featuresCol",
        "forceIndexLabel",
        "formula",
        "handleInvalid",
        "labelCol",
        "stringIndexerOrderType"
    ]
);
feature_params! { RFormula {
    set_features_col(value: &str) => "featuresCol", set_param_string; features_col -> &str = |this| this.params.string_or("featuresCol", "features");
    set_force_index_label(value: bool) => "forceIndexLabel", set_param_bool; force_index_label -> bool = |this| this.params.bool_or("forceIndexLabel", false);
    set_formula(value: &str) => "formula", set_param_string; formula -> Option<&str> = |this| this.params.string_opt("formula");
    set_handle_invalid(value: &str) => "handleInvalid", set_param_string; handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
    set_label_col(value: &str) => "labelCol", set_param_string; label_col -> &str = |this| this.params.string_or("labelCol", "label");
    set_string_indexer_order_type(value: &str) => "stringIndexerOrderType", set_param_string; string_indexer_order_type -> &str = |this| this.params.string_or("stringIndexerOrderType", "frequencyDesc");
} }
feature_params! { RFormulaModel {
    features_col -> &str =
        |this| this.params.string_or("featuresCol", "features") => "featuresCol";
    force_index_label -> bool =
        |this| this.params.bool_or("forceIndexLabel", false) => "forceIndexLabel";
    formula -> Option<&str> = |this| this.params.string_opt("formula") => "formula";
    handle_invalid -> &str =
        |this| this.params.string_or("handleInvalid", "error") => "handleInvalid";
    label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
    string_indexer_order_type -> &str =
        |this| this.params.string_or(
            "stringIndexerOrderType", "frequencyDesc") => "stringIndexerOrderType";
} }
