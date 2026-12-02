// SPDX-License-Identifier: Apache-2.0
//! Missing value imputation.
use super::*;

feature_estimator!(
    Imputer,
    ImputerModel,
    "ImputerModel",
    [
        "inputCol",
        "inputCols",
        "missingValue",
        "outputCol",
        "outputCols",
        "relativeError",
        "strategy"
    ]
);
feature_params! { Imputer {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) => "inputCols", set_param_string_array; input_cols -> Vec<String> = |this| this.params.string_array("inputCols");
    set_missing_value(value: f64) => "missingValue", set_param_double; missing_value -> f64 = |this| this.params.double_or("missingValue", f64::NAN);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) => "outputCols", set_param_string_array; output_cols -> Vec<String> = |this| this.params.string_array("outputCols");
    set_relative_error(value: f64) => "relativeError", set_param_double; relative_error -> f64 = |this| this.params.double_or("relativeError", 0.001);
    set_strategy(value: &str) => "strategy", set_param_string; strategy -> &str = |this| this.params.string_or("strategy", "mean");
} }
feature_params! { ImputerModel {
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) =>
        "inputCols", set_param_string_array;
    input_cols -> Option<Vec<String>> = |this| this.params.string_array_opt("inputCols");
    missing_value -> f64 =
        |this| this.params.double_or("missingValue", f64::NAN) => "missingValue";
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) =>
        "outputCols", set_param_string_array;
    output_cols -> Option<Vec<String>> = |this| this.params.string_array_opt("outputCols");
    relative_error -> f64 =
        |this| this.params.double_or("relativeError", 0.001) => "relativeError";
    strategy -> &str = |this| this.params.string_or("strategy", "mean") => "strategy";
} }

impl ImputerModel {
    /// The surrogate of each input column, as `ImputerModel.surrogateDF`.
    pub fn surrogate_df(&self) -> MlResult<DataFrame> {
        model_relation(&self.cached, "surrogateDF", Vec::new())
    }
}
