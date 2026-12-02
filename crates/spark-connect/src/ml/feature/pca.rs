// SPDX-License-Identifier: Apache-2.0
//! Principal component analysis.
use super::*;

feature_estimator!(PCA, PCAModel, "PCAModel", ["inputCol", "k", "outputCol"]);
feature_params! { PCA {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_k(value: i32) => "k", set_param_int32; k -> Option<i32> = |this| this.params.long_opt("k").map(|v| v as i32);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }
feature_params! { PCAModel {
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    k -> Option<i32> = |this| this.params.int_opt("k") => "k";
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

impl PCAModel {
    /// The principal components, one per column, as `PCAModel.pc`.
    pub fn pc(&self) -> MlResult<MlMatrix> {
        matrix_of("pc", model_value(&self.cached, "pc")?)
    }

    /// The proportion of variance that each principal component explains, as
    /// `PCAModel.explainedVariance`.
    pub fn explained_variance(&self) -> MlResult<MlVector> {
        vector_of(
            "explainedVariance",
            model_value(&self.cached, "explainedVariance")?,
        )
    }
}
