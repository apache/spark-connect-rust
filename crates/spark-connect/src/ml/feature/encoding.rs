// SPDX-License-Identifier: Apache-2.0
//! One-hot and target encoders.
use super::*;

feature_estimator!(
    OneHotEncoder,
    OneHotEncoderModel,
    "OneHotEncoderModel",
    [
        "dropLast",
        "handleInvalid",
        "inputCol",
        "inputCols",
        "outputCol",
        "outputCols"
    ]
);
feature_params! { OneHotEncoder {
    set_drop_last(value: bool) => "dropLast", set_param_bool; drop_last -> bool = |this| this.params.bool_or("dropLast", true);
    set_handle_invalid(value: &str) => "handleInvalid", set_param_string; handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) => "inputCols", set_param_string_array; input_cols -> Vec<String> = |this| this.params.string_array("inputCols");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) => "outputCols", set_param_string_array; output_cols -> Vec<String> = |this| this.params.string_array("outputCols");
} }
feature_params! { OneHotEncoderModel {
    set_drop_last(value: bool) => "dropLast", set_param_bool;
    drop_last -> bool = |this| this.params.bool_or("dropLast", true);
    set_handle_invalid(value: &str) => "handleInvalid", set_param_string;
    handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) =>
        "inputCols", set_param_string_array;
    input_cols -> Option<Vec<String>> = |this| this.params.string_array_opt("inputCols");
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) =>
        "outputCols", set_param_string_array;
    output_cols -> Option<Vec<String>> = |this| this.params.string_array_opt("outputCols");
} }

impl OneHotEncoderModel {
    /// The number of categories of each input column, as `OneHotEncoderModel.categorySizes`.
    pub fn category_sizes(&self) -> MlResult<Vec<i32>> {
        ints_of("categorySizes", model_value(&self.cached, "categorySizes")?)
    }
}

feature_estimator!(
    TargetEncoder,
    TargetEncoderModel,
    "TargetEncoderModel",
    [
        "handleInvalid",
        "inputCol",
        "inputCols",
        "labelCol",
        "outputCol",
        "outputCols",
        "smoothing",
        "targetType"
    ]
);
feature_params! { TargetEncoder {
    set_handle_invalid(value: &str) => "handleInvalid", set_param_string; handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) => "inputCols", set_param_string_array; input_cols -> Vec<String> = |this| this.params.string_array("inputCols");
    set_label_col(value: &str) => "labelCol", set_param_string; label_col -> &str = |this| this.params.string_or("labelCol", "label");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) => "outputCols", set_param_string_array; output_cols -> Vec<String> = |this| this.params.string_array("outputCols");
    set_smoothing(value: f64) => "smoothing", set_param_double; smoothing -> f64 = |this| this.params.double_or("smoothing", 0.0);
    set_target_type(value: &str) => "targetType", set_param_string; target_type -> &str = |this| this.params.string_or("targetType", "binary");
} }
feature_params! { TargetEncoderModel {
    set_handle_invalid(value: &str) => "handleInvalid", set_param_string;
    handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) =>
        "inputCols", set_param_string_array;
    input_cols -> Option<Vec<String>> = |this| this.params.string_array_opt("inputCols");
    label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) =>
        "outputCols", set_param_string_array;
    output_cols -> Option<Vec<String>> = |this| this.params.string_array_opt("outputCols");
    set_smoothing(value: f64) => "smoothing", set_param_double;
    smoothing -> f64 = |this| this.params.double_or("smoothing", 0.0);
    target_type -> &str = |this| this.params.string_or("targetType", "binary") => "targetType";
} }
