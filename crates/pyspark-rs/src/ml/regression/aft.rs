// SPDX-License-Identifier: Apache-2.0
//! Accelerated failure time survival regression estimator and fitted model.
use super::*;
use spark_connect::ml::AFTSurvivalRegression;

/// Weibull accelerated failure time regression using Spark's JVM implementation.
#[pyclass(
    subclass,
    name = "AFTSurvivalRegression",
    module = "pyspark.ml.connect.regression"
)]
pub struct PyAFTSurvivalRegression {
    inner: AFTSurvivalRegression,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
}

const AFTSURVIVAL_REGRESSION_PARAMS: &[(&str, Kind)] = &[
    ("featuresCol", Kind::Str),
    ("labelCol", Kind::Str),
    ("predictionCol", Kind::Str),
    ("fitIntercept", Kind::Bool),
    ("maxIter", Kind::Int),
    ("tol", Kind::Float),
    ("censorCol", Kind::Str),
    ("quantileProbabilities", Kind::FloatList),
    ("quantilesCol", Kind::Str),
    ("aggregationDepth", Kind::Int),
    ("maxBlockSizeInMB", Kind::Float),
];

native_pymethods! {
    PyAFTSurvivalRegression;
    jvm: "org.apache.spark.ml.regression.AFTSurvivalRegression", op: Estimator;
    params: [
    "aggregationDepth" => ("getAggregationDepth", get_aggregation_depth, param_aggregation_depth),
    "censorCol" => ("getCensorCol", get_censor_col, param_censor_col),
    "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
    "fitIntercept" => ("getFitIntercept", get_fit_intercept, param_fit_intercept),
    "labelCol" => ("getLabelCol", get_label_col, param_label_col),
    "maxBlockSizeInMB" => (
        "getMaxBlockSizeInMB",
        get_max_block_size_in_mb,
        param_max_block_size_in_mb
    ),
    "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
    "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    "quantileProbabilities" => (
        "getQuantileProbabilities",
        get_quantile_probabilities,
        param_quantile_probabilities
    ),
    "quantilesCol" => ("getQuantilesCol", get_quantiles_col, param_quantiles_col),
    "tol" => ("getTol", get_tol, param_tol),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, featuresCol='features', labelCol='label', predictionCol='prediction', fitIntercept=True, maxIter=100, tol=1e-06, censorCol='censor', quantileProbabilities=[0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99], quantilesCol=None, aggregationDepth=2, maxBlockSizeInMB=0.0)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: AFTSurvivalRegression::new(),
            unsendable: Vec::new(),
            own_defaults: params_api::OwnDefaults::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(
            &mut this,
            "AFTSurvivalRegression",
            &[],
            AFTSURVIVAL_REGRESSION_PARAMS,
            args,
            kwargs,
        )?;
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


    #[pyo3(
        name = "setParams",
        signature = (*args, **kwargs),
        text_signature = "(self, *, featuresCol='features', labelCol='label', predictionCol='prediction', fitIntercept=True, maxIter=100, tol=1e-06, censorCol='censor', quantileProbabilities=[0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99], quantilesCol=None, aggregationDepth=2, maxBlockSizeInMB=0.0)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(
            slf,
            "AFTSurvivalRegression",
            AFTSURVIVAL_REGRESSION_PARAMS,
            args,
            kwargs,
        )
    }

    #[pyo3(name = "setFeaturesCol")]
    fn set_feature_col<'py>(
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

    #[pyo3(name = "setFitIntercept")]
    fn set_fit_intercept<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "fitIntercept", Kind::Bool, value)
    }

    #[pyo3(name = "setMaxIter")]
    fn set_max_iter<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxIter", Kind::Int, value)
    }

    #[pyo3(name = "setTol")]
    fn set_tol<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "tol", Kind::Float, value)
    }

    #[pyo3(name = "setCensorCol")]
    fn set_censor_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "censorCol", Kind::Str, value)
    }

    #[pyo3(name = "setQuantileProbabilities")]
    fn set_quantile_probabilities<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "quantileProbabilities", Kind::FloatList, value)
    }

    #[pyo3(name = "setQuantilesCol")]
    fn set_quantiles_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "quantilesCol", Kind::Str, value)
    }

    #[pyo3(name = "setAggregationDepth")]
    fn set_aggregation_depth<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "aggregationDepth", Kind::Int, value)
    }

    #[pyo3(name = "setMaxBlockSizeInMB")]
    fn set_max_block_size_in_mb<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxBlockSizeInMB", Kind::Float, value)
    }

    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyAFTSurvivalRegressionModel>>> {
        fit_with(slf, dataset, params, || {
            fit_native_model(slf, dataset, |py, model, df| {
                PyAFTSurvivalRegressionModel::fitted(
                    py,
                    model,
                    df,
                    object::SummaryDataset::None,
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

impl params_api::NativeInstance for PyAFTSurvivalRegression {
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
    PyAFTSurvivalRegression => AFTSurvivalRegression { defaults: own_defaults },
);

native_model! {
    PyAFTSurvivalRegressionModel = "AFTSurvivalRegressionModel"
        in "pyspark.ml.connect.regression",
        jvm: "org.apache.spark.ml.regression.AFTSurvivalRegressionModel";
    params: [
    "aggregationDepth" => ("getAggregationDepth", get_aggregation_depth, param_aggregation_depth),
    "censorCol" => ("getCensorCol", get_censor_col, param_censor_col),
    "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
    "fitIntercept" => ("getFitIntercept", get_fit_intercept, param_fit_intercept),
    "labelCol" => ("getLabelCol", get_label_col, param_label_col),
    "maxBlockSizeInMB" => (
        "getMaxBlockSizeInMB",
        get_max_block_size_in_mb,
        param_max_block_size_in_mb
    ),
    "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
    "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    "quantileProbabilities" => (
        "getQuantileProbabilities",
        get_quantile_probabilities,
        param_quantile_probabilities
    ),
    "quantilesCol" => ("getQuantilesCol", get_quantiles_col, param_quantiles_col),
    "tol" => ("getTol", get_tol, param_tol),
    ];
    setters: [
        "setFeaturesCol" => (set__features_col, "featuresCol"),
        "setPredictionCol" => (set__prediction_col, "predictionCol"),
        "setQuantileProbabilities" => (set__quantile_probabilities, "quantileProbabilities"),
        "setQuantilesCol" => (set__quantiles_col, "quantilesCol"),
    ];
    properties: [
        "coefficients" => (coefficients, "coefficients"),
        "intercept" => (intercept, "intercept"),
        "numFeatures" => (num_features, "numFeatures"),
        "scale" => (scale, "scale"),
    ];
    methods: [
        "predict" => (predict, "predict", (value)),
        "predictQuantiles" => (predict_quantiles, "predictQuantiles", (features)),
    ];
    relations: [];
    relation_methods: [];
    summary: None;
    cached: [];
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyAFTSurvivalRegression>(m)?;
    object::register_class::<PyAFTSurvivalRegressionModel>(m)?;
    Ok(())
}
