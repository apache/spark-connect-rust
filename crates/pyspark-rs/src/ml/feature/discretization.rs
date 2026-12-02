// SPDX-License-Identifier: Apache-2.0
//! Thresholds, buckets and quantile discretization.
use super::*;

feature_transformer!(PyBinarizer,
Binarizer,
"Binarizer",
"org.apache.spark.ml.feature.Binarizer",
"{\"threshold\": 0.0, \"inputCol\": null, \"outputCol\": null, \"thresholds\": null, \"inputCols\": null, \"outputCols\": null}",
[
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
    "threshold" => ("getThreshold", get_threshold, param_threshold),
    "thresholds" => ("getThresholds", get_thresholds, param_thresholds),
],
[("threshold", Float), ("inputCol", Str), ("outputCol", Str), ("thresholds", FloatList), ("inputCols", StrList), ("outputCols", StrList)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_input_cols, "setInputCols", "inputCols", StrList),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_output_cols, "setOutputCols", "outputCols", StrList),
    (set_threshold, "setThreshold", "threshold", Float),
    (set_thresholds, "setThresholds", "thresholds", FloatList),
]);

feature_transformer!(PyBucketizer,
Bucketizer,
"Bucketizer",
"org.apache.spark.ml.feature.Bucketizer",
"{\"splits\": null, \"inputCol\": null, \"outputCol\": null, \"handleInvalid\": \"error\", \"splitsArray\": null, \"inputCols\": null, \"outputCols\": null}",
[
    "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
    "splits" => ("getSplits", get_splits, param_splits),
    "splitsArray" => ("getSplitsArray", get_splits_array, param_splits_array),
],
[("splits", FloatList), ("inputCol", Str), ("outputCol", Str), ("handleInvalid", Str), ("splitsArray", FloatListList), ("inputCols", StrList), ("outputCols", StrList)],
[
    (set_handle_invalid, "setHandleInvalid", "handleInvalid", Str),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_input_cols, "setInputCols", "inputCols", StrList),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_output_cols, "setOutputCols", "outputCols", StrList),
    (set_splits, "setSplits", "splits", FloatList),
    (set_splits_array, "setSplitsArray", "splitsArray", FloatListList),
]);

feature_estimator!(PyQuantileDiscretizer, QuantileDiscretizer, "QuantileDiscretizer", "org.apache.spark.ml.feature.QuantileDiscretizer", "{\"numBuckets\": 2, \"inputCol\": null, \"outputCol\": null, \"relativeError\": 0.001, \"handleInvalid\": \"error\", \"numBucketsArray\": null, \"inputCols\": null, \"outputCols\": null}",
[
        "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
        "numBuckets" => ("getNumBuckets", get_num_buckets, param_num_buckets),
        "numBucketsArray" => ("getNumBucketsArray", get_num_buckets_array, param_num_buckets_array),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
        "relativeError" => ("getRelativeError", get_relative_error, param_relative_error),
],
[("numBuckets", Int), ("inputCol", Str), ("outputCol", Str), ("relativeError", Float), ("handleInvalid", Str), ("numBucketsArray", IntList), ("inputCols", StrList), ("outputCols", StrList)],
[
    (set_handle_invalid, "setHandleInvalid", "handleInvalid", Str),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_input_cols, "setInputCols", "inputCols", StrList),
    (set_num_buckets, "setNumBuckets", "numBuckets", Int),
    (set_num_buckets_array, "setNumBucketsArray", "numBucketsArray", IntList),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_output_cols, "setOutputCols", "outputCols", StrList),
    (set_relative_error, "setRelativeError", "relativeError", Float),
],
{
    /// Fit and read the learned splits through Rust. PySpark's factory constructs a fresh
    /// Bucketizer from those splits and the estimator's getters, then returns _copyValues.
    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyAny>>> {
        fit_with(slf, dataset, params, || {
            let py = slf.py();
            let df = dataset_of(dataset, "fit")?;
            let session = df.spark_session();
            let mut estimator = snapshot(slf)?;
            params_api::apply_python_class(slf, estimator.operator_mut())?;
            let trained = crate::interrupt::interruptible_of_values(py, &session, df.held_parts(), || {
                estimator.fit(&df).map_err(Box::new)
            })?;
            if has_custom_model_hooks(slf, &["_create_model"])? {
                return finish_custom_fit(slf, &trained);
            }

            let kwargs = PyDict::new(py);
            let single = slf.call_method1("isSet", (slf.getattr("inputCol")?,))?.is_truthy()?;
            if single {
                let splits = crate::interrupt::interruptible_without_parts(py, &session, || trained.splits())?;
                kwargs.set_item("splits", splits)?;
                kwargs.set_item("inputCol", slf.call_method0("getInputCol")?)?;
                kwargs.set_item("outputCol", slf.call_method0("getOutputCol")?)?;
            } else {
                let splits = crate::interrupt::interruptible_without_parts(py, &session, || trained.splits_array())?;
                kwargs.set_item("splitsArray", splits)?;
                kwargs.set_item("inputCols", slf.call_method0("getInputCols")?)?;
                kwargs.set_item("outputCols", slf.call_method0("getOutputCols")?)?;
            }
            kwargs.set_item("handleInvalid", slf.call_method0("getHandleInvalid")?)?;
            let class = object::public_class::<PyBucketizer>(py)
                .unwrap_or_else(|| py.get_type::<PyBucketizer>());
            let model = class.call((), Some(&kwargs))?;
            match slf.getattr_opt("_copyValues")? {
                Some(copy) => Ok(copy.call1((model,))?.unbind()),
                None => Ok(model.unbind()),
            }
        })
    }
});

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyBinarizer>(m)?;
    object::register_class::<PyBucketizer>(m)?;
    object::register_class::<PyQuantileDiscretizer>(m)?;
    Ok(())
}
