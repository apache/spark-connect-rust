// SPDX-License-Identifier: Apache-2.0
//! Thresholds, buckets and quantile discretization.
use super::*;

feature_transformer!(Binarizer);
feature_params! { Binarizer {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) => "inputCols", set_param_string_array; input_cols -> Vec<String> = |this| this.params.string_array("inputCols");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) => "outputCols", set_param_string_array; output_cols -> Vec<String> = |this| this.params.string_array("outputCols");
    set_threshold(value: f64) => "threshold", set_param_double; threshold -> f64 = |this| this.params.double_or("threshold", 0.0);
    set_thresholds(value: impl IntoIterator<Item = f64>) => "thresholds", set_param_double_array; thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
} }

feature_transformer!(Bucketizer);
feature_params! { Bucketizer {
    set_handle_invalid(value: &str) => "handleInvalid", set_param_string; handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) => "inputCols", set_param_string_array; input_cols -> Vec<String> = |this| this.params.string_array("inputCols");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) => "outputCols", set_param_string_array; output_cols -> Vec<String> = |this| this.params.string_array("outputCols");
    set_splits(value: impl IntoIterator<Item = f64>) => "splits", set_param_double_array; splits -> Option<Vec<f64>> = |this| this.params.double_array_opt("splits");
    set_splits_array(value: impl IntoIterator<Item = impl IntoIterator<Item = f64>>) => "splitsArray", set_param_double_arrays; splits_array -> Option<Vec<Vec<f64>>> = |this| this.params.array_opt("splitsArray").map(|values| values.iter().map(|v| match &v.literal_type { Some(proto::expression::literal::LiteralType::Array(a)) => a.elements.iter().filter_map(|v| match v.literal_type { Some(proto::expression::literal::LiteralType::Double(v)) => Some(v), _ => None }).collect(), _ => Vec::new() }).collect());
} }

feature_estimator!(
    QuantileDiscretizer,
    QuantileDiscretizerModel,
    "Bucketizer",
    [
        "handleInvalid",
        "inputCol",
        "inputCols",
        "outputCol",
        "outputCols",
        "splits",
        "splitsArray"
    ],
    // A saved one is a Bucketizer, which `Bucketizer::load` reads, as PySpark's fit gives one.
    no_model_load
);
feature_params! { QuantileDiscretizer {
    set_handle_invalid(value: &str) => "handleInvalid", set_param_string; handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) => "inputCols", set_param_string_array; input_cols -> Vec<String> = |this| this.params.string_array("inputCols");
    set_num_buckets(value: i32) => "numBuckets", set_param_int32; num_buckets -> i32 = |this| this.params.int_or("numBuckets", 2);
    set_num_buckets_array(value: impl IntoIterator<Item = i64>) => "numBucketsArray", set_param_int_array; num_buckets_array -> Option<Vec<i64>> = |this| this.params.array_opt("numBucketsArray").map(|values| values.iter().filter_map(|v| match v.literal_type { Some(proto::expression::literal::LiteralType::Integer(v)) => Some(i64::from(v)), Some(proto::expression::literal::LiteralType::Long(v)) => Some(v), _ => None }).collect());
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) => "outputCols", set_param_string_array; output_cols -> Vec<String> = |this| this.params.string_array("outputCols");
    set_relative_error(value: f64) => "relativeError", set_param_double; relative_error -> f64 = |this| this.params.double_or("relativeError", 0.001);
} }

impl QuantileDiscretizerModel {
    /// The splits of a discretizer of one column, as the `getSplits` of its server-side
    /// `Bucketizer`.
    pub fn splits(&self) -> MlResult<Vec<f64>> {
        doubles_of("getSplits", model_value(&self.cached, "getSplits")?)
    }

    /// The splits of each column of a discretizer of several columns, as the `getSplitsArray` of
    /// its server-side `Bucketizer`.
    pub fn splits_array(&self) -> MlResult<Vec<Vec<f64>>> {
        array_of(
            "getSplitsArray",
            model_value(&self.cached, "getSplitsArray")?,
        )?
        .into_iter()
        .map(|splits| doubles_of("getSplitsArray", splits))
        .collect()
    }
}

impl QuantileDiscretizer {
    /// Fit the discretizer and give the `Bucketizer` of its splits, as `QuantileDiscretizer.fit`
    /// of pyspark.ml gives it: of `getSplits`, with the `inputCol`, `outputCol` and
    /// `handleInvalid` of this discretizer, when its `inputCol` is set, and otherwise of
    /// `getSplitsArray`, with its `inputCols` and `outputCols`. The bucketizer is a new stage,
    /// of its own uid, which holds no server-side object.
    pub fn fit_bucketizer(&mut self, df: &DataFrame) -> MlResult<Bucketizer> {
        let model = self.fit(df)?;
        let bucketizer = Bucketizer::new().set_handle_invalid(self.handle_invalid());
        Ok(match self.input_col() {
            Some(input_col) => bucketizer
                .set_splits(model.splits()?)
                .set_input_col(input_col)
                .set_output_col(&self.output_col()),
            None => bucketizer
                .set_splits_array(model.splits_array()?)
                .set_input_cols(self.input_cols())
                .set_output_cols(self.output_cols()),
        })
    }
}
