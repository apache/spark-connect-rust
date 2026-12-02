// SPDX-License-Identifier: Apache-2.0
//! Logistic regression estimator, fitted model and training and evaluation summaries.
use super::params_api::ParamsHolder;
use super::*;
use pyo3::types::{PyFloat, PyString};
use spark_connect::ml::LogisticRegression;

/// LogisticRegression estimator, of the params of `pyspark.ml.classification.LogisticRegression`.
#[pyclass(
    subclass,
    name = "LogisticRegression",
    module = "pyspark.ml.connect.classification"
)]
pub struct PyLogisticRegression {
    inner: LogisticRegression,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    // Guard traversal until PyO3 has initialized the Rust payload.
    gc_ready: crate::gc::GcReady,
}

/// The params of `pyspark.ml.classification.LogisticRegression`, in the order of its constructor,
/// with the `TypeConverters` of each: its bounds on the coefficients are matrices, and its bounds on
/// the intercepts vectors.
const LOGISTIC_REGRESSION_PARAMS: &[(&str, Kind)] = &[
    ("featuresCol", Kind::Str),
    ("labelCol", Kind::Str),
    ("predictionCol", Kind::Str),
    ("maxIter", Kind::Int),
    ("regParam", Kind::Float),
    ("elasticNetParam", Kind::Float),
    ("tol", Kind::Float),
    ("fitIntercept", Kind::Bool),
    ("threshold", Kind::Float),
    ("thresholds", Kind::FloatList),
    ("probabilityCol", Kind::Str),
    ("rawPredictionCol", Kind::Str),
    ("standardization", Kind::Bool),
    ("weightCol", Kind::Str),
    ("aggregationDepth", Kind::Int),
    ("family", Kind::Str),
    ("lowerBoundsOnCoefficients", Kind::Matrix),
    ("upperBoundsOnCoefficients", Kind::Matrix),
    ("lowerBoundsOnIntercepts", Kind::Vector),
    ("upperBoundsOnIntercepts", Kind::Vector),
    ("maxBlockSizeInMB", Kind::Float),
];

native_pymethods! {
    PyLogisticRegression;
    jvm: "org.apache.spark.ml.classification.LogisticRegression", op: Estimator;
    params: [
        "aggregationDepth" => (
            "getAggregationDepth",
            get_aggregation_depth,
            param_aggregation_depth
        ),
        "elasticNetParam" => ("getElasticNetParam", get_elastic_net_param, param_elastic_net_param),
        "family" => ("getFamily", get_family, param_family),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "fitIntercept" => ("getFitIntercept", get_fit_intercept, param_fit_intercept),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "lowerBoundsOnCoefficients" => (
            "getLowerBoundsOnCoefficients",
            get_lower_bounds_on_coefficients,
            param_lower_bounds_on_coefficients
        ),
        "lowerBoundsOnIntercepts" => (
            "getLowerBoundsOnIntercepts",
            get_lower_bounds_on_intercepts,
            param_lower_bounds_on_intercepts
        ),
        "maxBlockSizeInMB" => (
            "getMaxBlockSizeInMB",
            get_max_block_size_in_mb,
            param_max_block_size_in_mb
        ),
        "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "probabilityCol" => ("getProbabilityCol", get_probability_col, param_probability_col),
        "rawPredictionCol" => (
            "getRawPredictionCol",
            get_raw_prediction_col,
            param_raw_prediction_col
        ),
        "regParam" => ("getRegParam", get_reg_param, param_reg_param),
        "standardization" => ("getStandardization", get_standardization, param_standardization),
        "tol" => ("getTol", get_tol, param_tol),
        "upperBoundsOnCoefficients" => (
            "getUpperBoundsOnCoefficients",
            get_upper_bounds_on_coefficients,
            param_upper_bounds_on_coefficients
        ),
        "upperBoundsOnIntercepts" => (
            "getUpperBoundsOnIntercepts",
            get_upper_bounds_on_intercepts,
            param_upper_bounds_on_intercepts
        ),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(*, featuresCol='features', labelCol='label', predictionCol='prediction', maxIter=100, regParam=0.0, elasticNetParam=0.0, tol=1e-06, fitIntercept=True, threshold=0.5, thresholds=None, probabilityCol='probability', rawPredictionCol='rawPrediction', standardization=True, weightCol=None, aggregationDepth=2, family='auto', lowerBoundsOnCoefficients=None, upperBoundsOnCoefficients=None, lowerBoundsOnIntercepts=None, upperBoundsOnIntercepts=None, maxBlockSizeInMB=0.0)"
    )]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: LogisticRegression::new(),
            unsendable: Vec::new(),
            own_defaults: Vec::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(
            &mut this,
            "LogisticRegression",
            &[],
            LOGISTIC_REGRESSION_PARAMS,
            args,
            kwargs,
        )?;
        check_threshold_consistency(args.py(), &this)?;
        Ok(this)
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        if !self.gc_ready.get() {
            return Ok(());
        }
        params_api::visit_values(&self.own_defaults, &visit)
    }

    fn __clear__(&mut self) {
        if self.gc_ready.get() {
            self.own_defaults.clear();
        }
    }


    /// `setParams` of PySpark's LogisticRegression: as its constructor, it sets the params that it
    /// is given (see [`set_params_of`]), then checks `threshold` and `thresholds`, whichever call
    /// set them (see [`check_threshold_consistency`]).
    #[pyo3(
        name = "setParams",
        signature = (*args, **kwargs),
        text_signature = "(self, *, featuresCol='features', labelCol='label', predictionCol='prediction', maxIter=100, regParam=0.0, elasticNetParam=0.0, tol=1e-06, fitIntercept=True, threshold=0.5, thresholds=None, probabilityCol='probability', rawPredictionCol='rawPrediction', standardization=True, weightCol=None, aggregationDepth=2, family='auto', lowerBoundsOnCoefficients=None, upperBoundsOnCoefficients=None, lowerBoundsOnIntercepts=None, upperBoundsOnIntercepts=None, maxBlockSizeInMB=0.0)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        let slf = set_params_of(
            slf,
            "LogisticRegression",
            LOGISTIC_REGRESSION_PARAMS,
            args,
            kwargs,
        )?;
        check_threshold_consistency(slf.py(), &*slf.try_borrow()?)?;
        Ok(slf)
    }

    #[pyo3(name = "setFeaturesCol")]
    fn set_features_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "featuresCol", Kind::Str, value)
    }
    #[pyo3(name = "setLabelCol")]
    fn set_label_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "labelCol", Kind::Str, value)
    }
    #[pyo3(name = "setPredictionCol")]
    fn set_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "predictionCol", Kind::Str, value)
    }
    #[pyo3(name = "setProbabilityCol")]
    fn set_probability_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "probabilityCol", Kind::Str, value)
    }
    #[pyo3(name = "setMaxIter")]
    fn set_max_iter<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxIter", Kind::Int, value)
    }
    #[pyo3(name = "setRegParam")]
    fn set_reg_param<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "regParam", Kind::Float, value)
    }
    #[pyo3(name = "setElasticNetParam")]
    fn set_elastic_net_param<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "elasticNetParam", Kind::Float, value)
    }
    #[pyo3(name = "setFitIntercept")]
    fn set_fit_intercept<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "fitIntercept", Kind::Bool, value)
    }
    /// Set `threshold`, and leave `thresholds` as it is, as PySpark's does over Spark Connect,
    /// where the `clear` of `JavaParams` does nothing: a fit sends both, which the JVM checks.
    #[pyo3(name = "setThreshold")]
    fn set_threshold<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "threshold", Kind::Float, value)
    }
    /// Set `thresholds`, and leave `threshold` as it is, as `setThresholds` of PySpark's
    /// `ProbabilisticClassifier`, which LogisticRegression's is: a fit sends both, which the JVM
    /// checks.
    #[pyo3(name = "setThresholds")]
    fn set_thresholds<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "thresholds", Kind::FloatList, value)
    }
    #[pyo3(name = "setRawPredictionCol")]
    fn set_raw_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "rawPredictionCol", Kind::Str, value)
    }
    #[pyo3(name = "setStandardization")]
    fn set_standardization<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "standardization", Kind::Bool, value)
    }
    #[pyo3(name = "setWeightCol")]
    fn set_weight_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "weightCol", Kind::Str, value)
    }
    #[pyo3(name = "setAggregationDepth")]
    fn set_aggregation_depth<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "aggregationDepth", Kind::Int, value)
    }
    #[pyo3(name = "setFamily")]
    fn set_family<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "family", Kind::Str, value)
    }
    #[pyo3(name = "setLowerBoundsOnCoefficients")]
    fn set_lower_bounds_on_coefficients<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "lowerBoundsOnCoefficients", Kind::Matrix, value)
    }
    #[pyo3(name = "setUpperBoundsOnCoefficients")]
    fn set_upper_bounds_on_coefficients<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "upperBoundsOnCoefficients", Kind::Matrix, value)
    }
    #[pyo3(name = "setLowerBoundsOnIntercepts")]
    fn set_lower_bounds_on_intercepts<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "lowerBoundsOnIntercepts", Kind::Vector, value)
    }
    #[pyo3(name = "setUpperBoundsOnIntercepts")]
    fn set_upper_bounds_on_intercepts<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "upperBoundsOnIntercepts", Kind::Vector, value)
    }
    #[pyo3(name = "setMaxBlockSizeInMB")]
    fn set_max_block_size_in_mb<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxBlockSizeInMB", Kind::Float, value)
    }
    #[pyo3(name = "setTol")]
    fn set_tol<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "tol", Kind::Float, value)
    }
    /// `getThreshold()`, as PySpark's LogisticRegression (see
    /// [`threshold_of`]).
    #[pyo3(name = "getThreshold")]
    fn get_threshold(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        threshold_of(slf)
    }

    /// `getThresholds()`, as PySpark's LogisticRegression (see
    /// [`thresholds_of`]).
    #[pyo3(name = "getThresholds")]
    fn get_thresholds(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        thresholds_of(slf)
    }

    /// The Param attribute `threshold` of the class, as `params_only` of the macros makes it (the
    /// class's Param, and of an instance, its Param of the uid).
    #[classattr]
    #[pyo3(name = "threshold")]
    fn param_threshold() -> params_api::PyParamAttribute {
        params_api::PyParamAttribute::new("threshold")
    }

    /// The Param attribute `thresholds` of the class (see `threshold`).
    #[classattr]
    #[pyo3(name = "thresholds")]
    fn param_thresholds() -> params_api::PyParamAttribute {
        params_api::PyParamAttribute::new("thresholds")
    }

    /// Fit `dataset`, a Spark DataFrame, as PySpark's `pyspark.ml` fits it:
    /// its model outputs the JVM model's `rawPrediction` and `probability` vectors and `double`
    /// prediction, and its training summary is of the training dataset.
    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyLogisticRegressionModel>>> {
        fit_with(slf, dataset, params, || {
            fit_native_model(slf, dataset, |py, model, df| {
                PyLogisticRegressionModel::fitted(
                    py,
                    model,
                    df,
                    object::SummaryDataset::Train,
                )
            })
        })
    }

    /// The fits of a copy of the estimator, one per param map, as `Estimator.fitMultiple`, of
    /// PySpark's keywords.
    #[pyo3(name = "fitMultiple")]
    #[allow(non_snake_case)]
    fn fit_multiple<'py>(
        slf: &Bound<'py, Self>,
        dataset: &Bound<'py, PyAny>,
        paramMaps: &Bound<'py, PyAny>,
    ) -> PyResult<Py<params_api::PyFitMultipleIterator>> {
        params_api::fit_multiple(slf.as_any(), dataset, paramMaps)
    }
}

impl params_api::NativeInstance for PyLogisticRegression {
    fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
        object::new_py(
            py,
            Self {
                inner: self.inner.clone(),
                unsendable: self.unsendable.clone(),
                own_defaults: params_api::clone_own_defaults(py, &self.own_defaults),
                gc_ready: crate::gc::GcReady::new(),
            },
        )
    }

    fn uid(&self) -> String {
        Estimator::operator(&self.inner).uid.clone()
    }

    fn set_uid(&mut self, uid: &str) {
        Estimator::operator_mut(&mut self.inner).uid = uid.to_string();
    }
}

native!(
    PyLogisticRegression => LogisticRegression { defaults: own_defaults },
);

/// `_checkThresholdConsistency` of PySpark's `_LogisticRegressionParams`, which the constructor
/// and `setParams` of LogisticRegression make once they have set their params, and whose getters
/// make first: when both `threshold` and `thresholds` are set, `thresholds` must have two values,
/// whose equivalent threshold, `1.0 / (1.0 + thresholds[0] / thresholds[1])`, is `threshold`
/// within 1e-5, else PySpark's ValueError. The arithmetic is Python's, so a zero division raises
/// its ZeroDivisionError, and a None raises its TypeError. (The setters make no check, as
/// PySpark's do not.)
pub(in crate::ml) fn check_threshold_consistency<T: ParamsHolder>(
    py: Python<'_>,
    this: &T,
) -> PyResult<()> {
    let (Some(threshold), Some(thresholds)) = (
        this.set_value(py, "threshold")?,
        this.set_value(py, "thresholds")?,
    ) else {
        return Ok(());
    };
    let (threshold, thresholds) = (threshold.into_bound(py), thresholds.into_bound(py));
    if thresholds.len()? != 2 {
        return Err(PyValueError::new_err(format!(
            "Logistic Regression getThreshold only applies to binary classification, but \
             thresholds has length != 2. thresholds: {}",
            thresholds.str()?
        )));
    }
    let t = equivalent_threshold(py, &thresholds)?;
    let difference = threshold.sub(&t)?.abs()?;
    if difference.ge(1e-5)? {
        // Of PySpark's `%g`s, which Python formats.
        let message = PyString::new(
            py,
            "Logistic Regression getThreshold found inconsistent values for threshold (%g) and \
             thresholds (equivalent to %g)",
        )
        .call_method1("__mod__", ((threshold, t),))?;
        return Err(PyValueError::new_err(message.extract::<String>()?));
    }
    Ok(())
}

/// The threshold equivalent to `thresholds` of two values, `1.0 / (1.0 + thresholds[0] /
/// thresholds[1])`, in Python's arithmetic.
fn equivalent_threshold<'py>(
    py: Python<'py>,
    thresholds: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ratio = thresholds.get_item(0)?.div(thresholds.get_item(1)?)?;
    let denominator = PyFloat::new(py, 1.0).into_any().add(ratio)?;
    PyFloat::new(py, 1.0).into_any().div(denominator)
}

/// `getThreshold()` of PySpark's `_LogisticRegressionParams`: the equivalent threshold of
/// `thresholds` when it is set (of two values, else PySpark's ValueError), else `threshold`.
pub(in crate::ml) fn threshold_of<T: ParamsHolder>(slf: &Bound<'_, T>) -> PyResult<Py<PyAny>> {
    let py = slf.py();
    check_threshold_consistency(py, &*slf.try_borrow()?)?;
    let thresholds = slf.try_borrow()?.set_value(py, "thresholds")?;
    let Some(thresholds) = thresholds else {
        return params_api::getter(slf, "threshold");
    };
    let thresholds = thresholds.into_bound(py);
    if thresholds.len()? != 2 {
        return Err(PyValueError::new_err(format!(
            "Logistic Regression getThreshold only applies to binary classification, but \
             thresholds has length != 2.  thresholds: {}",
            thresholds.str()?
        )));
    }
    Ok(equivalent_threshold(py, &thresholds)?.unbind())
}

/// `getThresholds()` of PySpark's `_LogisticRegressionParams`: `thresholds` when it is set, else
/// `[1.0 - threshold, threshold]` when `threshold` is set, else PySpark's KeyError.
pub(in crate::ml) fn thresholds_of<T: ParamsHolder>(slf: &Bound<'_, T>) -> PyResult<Py<PyAny>> {
    let py = slf.py();
    check_threshold_consistency(py, &*slf.try_borrow()?)?;
    let thresholds_set = slf.try_borrow()?.set_value(py, "thresholds")?.is_some();
    let threshold_set = slf.try_borrow()?.set_value(py, "threshold")?.is_some();
    if !thresholds_set && threshold_set {
        let threshold = params_api::getter(slf, "threshold")?.into_bound(py);
        let complement = PyFloat::new(py, 1.0).into_any().sub(&threshold)?;
        return Ok(PyList::new(py, [complement, threshold])?
            .into_any()
            .unbind());
    }
    params_api::getter(slf, "thresholds")
}

/// The number of classes of the model `model`, as its `numClasses` fetches it.
fn fetch_num_classes(py: Python<'_>, model: &spark_connect::ml::MlTarget) -> PyResult<i64> {
    let output = object::fetch_py(py, model, "numClasses", &[])?;
    object::fetch_output_to_py(py, output)?.bind(py).extract()
}

/// The training summary object of a LogisticRegressionModel, as its `_summaryCls` makes it: the
/// binary one of two classes or fewer, else the multinomial one. Its `numClasses` is fetched.
fn logistic_training_summary(
    py: Python<'_>,
    model: &object::ModelCore,
    target: spark_connect::ml::MlTarget,
) -> PyResult<Py<PyAny>> {
    if fetch_num_classes(py, &model.target()?)? <= 2 {
        Ok(crate::ml::object::new_py(
            py,
            PyBinaryLogisticRegressionTrainingSummary::from(py, target),
        )?
        .into_any())
    } else {
        Ok(
            crate::ml::object::new_py(py, PyLogisticRegressionTrainingSummary::from(py, target))?
                .into_any(),
        )
    }
}

/// The summary of the model `model` on a dataset, of the evaluated summary `summary`, of the
/// class that `LogisticRegressionModel.evaluate` chooses by `numClasses`, fetched after the
/// evaluation.
fn evaluated_summary_of(
    py: Python<'_>,
    model: &spark_connect::ml::MlTarget,
    summary: spark_connect::ml::MlTarget,
) -> PyResult<Py<PyAny>> {
    if fetch_num_classes(py, model)? <= 2 {
        Ok(
            crate::ml::object::new_py(py, PyBinaryLogisticRegressionSummary::from(py, summary))?
                .into_any(),
        )
    } else {
        Ok(
            crate::ml::object::new_py(py, PyLogisticRegressionSummary::from(py, summary))?
                .into_any(),
        )
    }
}

native_model! {
    PyLogisticRegressionModel = "LogisticRegressionModel" in "pyspark.ml.connect.classification",
        jvm: "org.apache.spark.ml.classification.LogisticRegressionModel";
    params: [
        "aggregationDepth" => (
            "getAggregationDepth",
            get_aggregation_depth,
            param_aggregation_depth
        ),
        "elasticNetParam" => ("getElasticNetParam", get_elastic_net_param, param_elastic_net_param),
        "family" => ("getFamily", get_family, param_family),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "fitIntercept" => ("getFitIntercept", get_fit_intercept, param_fit_intercept),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "lowerBoundsOnCoefficients" => (
            "getLowerBoundsOnCoefficients",
            get_lower_bounds_on_coefficients,
            param_lower_bounds_on_coefficients
        ),
        "lowerBoundsOnIntercepts" => (
            "getLowerBoundsOnIntercepts",
            get_lower_bounds_on_intercepts,
            param_lower_bounds_on_intercepts
        ),
        "maxBlockSizeInMB" => (
            "getMaxBlockSizeInMB",
            get_max_block_size_in_mb,
            param_max_block_size_in_mb
        ),
        "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "probabilityCol" => ("getProbabilityCol", get_probability_col, param_probability_col),
        "rawPredictionCol" => (
            "getRawPredictionCol",
            get_raw_prediction_col,
            param_raw_prediction_col
        ),
        "regParam" => ("getRegParam", get_reg_param, param_reg_param),
        "standardization" => ("getStandardization", get_standardization, param_standardization),
        "tol" => ("getTol", get_tol, param_tol),
        "upperBoundsOnCoefficients" => (
            "getUpperBoundsOnCoefficients",
            get_upper_bounds_on_coefficients,
            param_upper_bounds_on_coefficients
        ),
        "upperBoundsOnIntercepts" => (
            "getUpperBoundsOnIntercepts",
            get_upper_bounds_on_intercepts,
            param_upper_bounds_on_intercepts
        ),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    params_only: ["threshold" => param_threshold, "thresholds" => param_thresholds];
    setters: [
        "setFeaturesCol" => (set_features_col, "featuresCol"),
        "setPredictionCol" => (set_prediction_col, "predictionCol"),
        "setProbabilityCol" => (set_probability_col, "probabilityCol"),
        "setRawPredictionCol" => (set_raw_prediction_col, "rawPredictionCol"),
        "setThreshold" => (set_threshold, "threshold"),
        "setThresholds" => (set_thresholds, "thresholds"),
    ];
    properties: [
        "coefficientMatrix" => (coefficient_matrix, "coefficientMatrix"),
        "coefficients" => (coefficients, "coefficients"),
        "intercept" => (intercept, "intercept"),
        "interceptVector" => (intercept_vector, "interceptVector"),
        "numClasses" => (num_classes, "numClasses"),
        "numFeatures" => (num_features, "numFeatures"),
    ];
    methods: [
        "predict" => (predict, "predict", (value)),
        "predictProbability" => (predict_probability, "predictProbability", (value)),
        "predictRaw" => (predict_raw, "predictRaw", (value)),
    ];
    relations: [];
    relation_methods: [];
    summary: Some(logistic_training_summary);
    cached: [];

    /// `getThreshold()`, as `_LogisticRegressionParams` (see [`threshold_of`]).
    #[pyo3(name = "getThreshold")]
    fn get_threshold(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        threshold_of(slf)
    }

    /// `getThresholds()`, as `_LogisticRegressionParams` (see [`thresholds_of`]).
    #[pyo3(name = "getThresholds")]
    fn get_thresholds(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        thresholds_of(slf)
    }

    /// The training summary of the fit, as `HasTrainingSummary.summary` over Spark Connect: the
    /// same object on every call, of a model that this client fitted, else PySpark's RuntimeError.
    #[getter]
    fn summary(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        slf.try_borrow()?.core.summary_object(slf.as_any(), logistic_training_summary)
    }

    /// Whether the model has a training summary, as `HasTrainingSummary.hasSummary` over Spark
    /// Connect: of a model that this client fitted, not of a loaded one.
    #[getter]
    #[pyo3(name = "hasSummary")]
    fn has_summary(&self) -> bool {
        self.core.summary.is_some()
    }

    /// The summary of the model on `dataset`, as `LogisticRegressionModel.evaluate`: the binary
    /// summary of two classes or fewer, else the multinomial one, which this client does not
    /// release, as PySpark does not.
    fn evaluate(slf: &Bound<'_, Self>, dataset: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if dataset.extract::<PyRef<'_, PyDataFrame>>().is_err() {
            return Err(PyTypeError::new_err(format!(
                "dataset must be a DataFrame but got {}.",
                dataset.get_type()
            )));
        }
        let target = slf.try_borrow()?.core.target()?;
        let output = object::fetch_py(py, &target, "evaluate", std::slice::from_ref(dataset))?;
        let summary = spark_connect::ml::evaluated_summary(&target, output).to_pyerr()?;
        let object = evaluated_summary_of(py, &target, summary)?;
        crate::ml::object::evaluated(slf.as_any(), object)
    }
}

// The summary of a LogisticRegressionModel of more than two classes, over its server-side
// summary object.
native_summary! {
    PyLogisticRegressionSummary =
        "LogisticRegressionSummary" in "pyspark.ml.connect.classification";
    properties: [
        "accuracy" => (accuracy, "accuracy"),
        "falsePositiveRateByLabel" => (false_positive_rate_by_label, "falsePositiveRateByLabel"),
        "featuresCol" => (features_col, "featuresCol"),
        "labelCol" => (label_col, "labelCol"),
        "labels" => (labels, "labels"),
        "precisionByLabel" => (precision_by_label, "precisionByLabel"),
        "predictionCol" => (prediction_col, "predictionCol"),
        "probabilityCol" => (probability_col, "probabilityCol"),
        "recallByLabel" => (recall_by_label, "recallByLabel"),
        "truePositiveRateByLabel" => (true_positive_rate_by_label, "truePositiveRateByLabel"),
        "weightCol" => (weight_col, "weightCol"),
        "weightedFalsePositiveRate" => (weighted_false_positive_rate, "weightedFalsePositiveRate"),
        "weightedPrecision" => (weighted_precision, "weightedPrecision"),
        "weightedRecall" => (weighted_recall, "weightedRecall"),
        "weightedTruePositiveRate" => (weighted_true_positive_rate, "weightedTruePositiveRate"),
    ];
    methods: [
        "fMeasureByLabel" => (
            f_measure_by_label, "fMeasureByLabel", (beta = 1.0), "($self, beta=1.0)"
        ),
        "weightedFMeasure" => (
            weighted_f_measure, "weightedFMeasure", (beta = 1.0), "($self, beta=1.0)"
        ),
    ];
    relations: [
        "predictions" => (predictions, "predictions"),
    ];
    relation_methods: [];
}

// The training summary of a LogisticRegressionModel of more than two classes.
native_summary! {
    PyLogisticRegressionTrainingSummary =
        "LogisticRegressionTrainingSummary" in "pyspark.ml.connect.classification"
        extends PyLogisticRegressionSummary;
    properties: [
        "objectiveHistory" => (objective_history, "objectiveHistory"),
        "totalIterations" => (total_iterations, "totalIterations"),
    ];
    methods: [];
    relations: [];
    relation_methods: [];
}

// The summary of a LogisticRegressionModel of two classes or fewer, binary.
native_summary! {
    PyBinaryLogisticRegressionSummary =
        "BinaryLogisticRegressionSummary" in "pyspark.ml.connect.classification"
        extends PyLogisticRegressionSummary;
    properties: [
        "areaUnderROC" => (area_under_roc, "areaUnderROC"),
        "scoreCol" => (score_col, "scoreCol"),
    ];
    methods: [];
    relations: [
        "fMeasureByThreshold" => (f_measure_by_threshold, "fMeasureByThreshold"),
        "pr" => (pr, "pr"),
        "precisionByThreshold" => (precision_by_threshold, "precisionByThreshold"),
        "recallByThreshold" => (recall_by_threshold, "recallByThreshold"),
        "roc" => (roc, "roc"),
    ];
    relation_methods: [];
}

// The training summary of a LogisticRegressionModel of two classes or fewer, binary.
native_summary! {
    PyBinaryLogisticRegressionTrainingSummary =
        "BinaryLogisticRegressionTrainingSummary" in "pyspark.ml.connect.classification"
        extends PyBinaryLogisticRegressionSummary;
    properties: [
        "objectiveHistory" => (objective_history, "objectiveHistory"),
        "totalIterations" => (total_iterations, "totalIterations"),
    ];
    methods: [];
    relations: [];
    relation_methods: [];
}

/// Register the typed LogisticRegression models and summaries.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyLogisticRegression>(m)?;
    crate::ml::object::register_class::<PyLogisticRegressionModel>(m)?;
    crate::ml::object::register_class::<PyLogisticRegressionSummary>(m)?;
    crate::ml::object::register_class::<PyLogisticRegressionTrainingSummary>(m)?;
    crate::ml::object::register_class::<PyBinaryLogisticRegressionSummary>(m)?;
    crate::ml::object::register_class::<PyBinaryLogisticRegressionTrainingSummary>(m)?;
    Ok(())
}
