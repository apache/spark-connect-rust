// SPDX-License-Identifier: Apache-2.0
//! Linear regression estimator, fitted model and summaries.
use super::*;
use spark_connect::ml::LinearRegression;

/// Linear regression backed by Spark Connect's JVM ML API.
#[pyclass(
    subclass,
    name = "LinearRegression",
    module = "pyspark.ml.connect.regression"
)]
pub struct PyLinearRegression {
    inner: LinearRegression,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
}

const LINEAR_REGRESSION_PARAMS: &[(&str, Kind)] = &[
    ("featuresCol", Kind::Str),
    ("labelCol", Kind::Str),
    ("predictionCol", Kind::Str),
    ("maxIter", Kind::Int),
    ("regParam", Kind::Float),
    ("elasticNetParam", Kind::Float),
    ("tol", Kind::Float),
    ("fitIntercept", Kind::Bool),
    ("standardization", Kind::Bool),
    ("solver", Kind::Str),
    ("weightCol", Kind::Str),
    ("aggregationDepth", Kind::Int),
    ("loss", Kind::Str),
    ("epsilon", Kind::Float),
    ("maxBlockSizeInMB", Kind::Float),
];

native_pymethods! {
    PyLinearRegression;
    jvm: "org.apache.spark.ml.regression.LinearRegression", op: Estimator;
    params: [
    "aggregationDepth" => ("getAggregationDepth", get_aggregation_depth, param_aggregation_depth),
    "elasticNetParam" => ("getElasticNetParam", get_elastic_net_param, param_elastic_net_param),
    "epsilon" => ("getEpsilon", get_epsilon, param_epsilon),
    "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
    "fitIntercept" => ("getFitIntercept", get_fit_intercept, param_fit_intercept),
    "labelCol" => ("getLabelCol", get_label_col, param_label_col),
    "loss" => ("getLoss", get_loss, param_loss),
    "maxBlockSizeInMB" => (
        "getMaxBlockSizeInMB",
        get_max_block_size_in_mb,
        param_max_block_size_in_mb
    ),
    "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
    "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    "regParam" => ("getRegParam", get_reg_param, param_reg_param),
    "solver" => ("getSolver", get_solver, param_solver),
    "standardization" => ("getStandardization", get_standardization, param_standardization),
    "tol" => ("getTol", get_tol, param_tol),
    "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, featuresCol='features', labelCol='label', predictionCol='prediction', maxIter=100, regParam=0.0, elasticNetParam=0.0, tol=1e-06, fitIntercept=True, standardization=True, solver='auto', weightCol=None, aggregationDepth=2, loss='squaredError', epsilon=1.35, maxBlockSizeInMB=0.0)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: LinearRegression::new(),
            unsendable: Vec::new(),
            own_defaults: Vec::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(
            &mut this,
            "LinearRegression",
            &[],
            LINEAR_REGRESSION_PARAMS,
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
        text_signature = "(self, *, featuresCol='features', labelCol='label', predictionCol='prediction', maxIter=100, regParam=0.0, elasticNetParam=0.0, tol=1e-06, fitIntercept=True, standardization=True, solver='auto', weightCol=None, aggregationDepth=2, loss='squaredError', epsilon=1.35, maxBlockSizeInMB=0.0)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(
            slf,
            "LinearRegression",
            LINEAR_REGRESSION_PARAMS,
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

    #[pyo3(name = "setTol")]
    fn set_tol<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "tol", Kind::Float, value)
    }

    #[pyo3(name = "setFitIntercept")]
    fn set_fit_intercept<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "fitIntercept", Kind::Bool, value)
    }

    #[pyo3(name = "setStandardization")]
    fn set_standardization<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "standardization", Kind::Bool, value)
    }

    #[pyo3(name = "setSolver")]
    fn set_solver<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "solver", Kind::Str, value)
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

    #[pyo3(name = "setLoss")]
    fn set_loss<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "loss", Kind::Str, value)
    }

    #[pyo3(name = "setEpsilon")]
    fn set_epsilon<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "epsilon", Kind::Float, value)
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
    ) -> PyResult<Fitted<Py<PyLinearRegressionModel>>> {
        fit_with(slf, dataset, params, || {
            fit_native_model(slf, dataset, |py, model, df| {
                PyLinearRegressionModel::fitted(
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

impl params_api::NativeInstance for PyLinearRegression {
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
    PyLinearRegression => LinearRegression { defaults: own_defaults },
);

/// The training summary object of a LinearRegressionModel, as `_summaryCls` makes it.
fn linear_regression_summary(
    py: Python<'_>,
    _model: &object::ModelCore,
    target: spark_connect::ml::MlTarget,
) -> PyResult<Py<PyAny>> {
    Ok(
        crate::ml::object::new_py(py, PyLinearRegressionTrainingSummary::from(py, target))?
            .into_any(),
    )
}

native_model! {
    PyLinearRegressionModel = "LinearRegressionModel"
        in "pyspark.ml.connect.regression",
        jvm: "org.apache.spark.ml.regression.LinearRegressionModel";
    params: [
    "aggregationDepth" => ("getAggregationDepth", get_aggregation_depth, param_aggregation_depth),
    "elasticNetParam" => ("getElasticNetParam", get_elastic_net_param, param_elastic_net_param),
    "epsilon" => ("getEpsilon", get_epsilon, param_epsilon),
    "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
    "fitIntercept" => ("getFitIntercept", get_fit_intercept, param_fit_intercept),
    "labelCol" => ("getLabelCol", get_label_col, param_label_col),
    "loss" => ("getLoss", get_loss, param_loss),
    "maxBlockSizeInMB" => (
        "getMaxBlockSizeInMB",
        get_max_block_size_in_mb,
        param_max_block_size_in_mb
    ),
    "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
    "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    "regParam" => ("getRegParam", get_reg_param, param_reg_param),
    "solver" => ("getSolver", get_solver, param_solver),
    "standardization" => ("getStandardization", get_standardization, param_standardization),
    "tol" => ("getTol", get_tol, param_tol),
    "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    setters: [
        "setFeaturesCol" => (set__features_col, "featuresCol"),
        "setPredictionCol" => (set__prediction_col, "predictionCol"),
    ];
    properties: [
        "coefficients" => (coefficients, "coefficients"),
        "intercept" => (intercept, "intercept"),
        "numFeatures" => (num_features, "numFeatures"),
        "scale" => (scale, "scale"),
    ];
    methods: [
        "predict" => (predict, "predict", (value)),
    ];
    relations: [];
    relation_methods: [];
    summary: Some(linear_regression_summary);
    cached: [];

    /// The training summary of the fit, as `HasTrainingSummary.summary` over Spark Connect: the
    /// same object on every call, of a model that this client fitted, else PySpark's RuntimeError.
    #[getter]
    fn summary(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        slf.try_borrow()?.core.summary_object(slf.as_any(), linear_regression_summary)
    }

    /// Whether the model has a training summary, as `HasTrainingSummary.hasSummary` over Spark
    /// Connect: of a model that this client fitted, not of a loaded one.
    #[getter]
    #[pyo3(name = "hasSummary")]
    fn has_summary(&self) -> bool {
        self.core.summary.is_some()
    }

    /// The summary of the model on `dataset`, as the model's `evaluate`: of the summary that
    /// the server returns of it, which this client does not release, as PySpark does not.
    fn evaluate(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyLinearRegressionSummary>> {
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
        let object = crate::ml::object::new_py(py, PyLinearRegressionSummary::from(py, summary))?;
        crate::ml::object::evaluated(slf.as_any(), object)
    }

}

native_summary! {
    PyLinearRegressionSummary = "LinearRegressionSummary"
        in "pyspark.ml.connect.regression";
    properties: [
        "coefficientStandardErrors" => (coefficient_standard_errors, "coefficientStandardErrors"),
        "degreesOfFreedom" => (degrees_of_freedom, "degreesOfFreedom"),
        "devianceResiduals" => (deviance_residuals, "devianceResiduals"),
        "explainedVariance" => (explained_variance, "explainedVariance"),
        "featuresCol" => (features_col, "featuresCol"),
        "labelCol" => (label_col, "labelCol"),
        "meanAbsoluteError" => (mean_absolute_error, "meanAbsoluteError"),
        "meanSquaredError" => (mean_squared_error, "meanSquaredError"),
        "numInstances" => (num_instances, "numInstances"),
        "pValues" => (p_values, "pValues"),
        "predictionCol" => (prediction_col, "predictionCol"),
        "r2" => (r2, "r2"),
        "r2adj" => (r2adj, "r2adj"),
        "rootMeanSquaredError" => (root_mean_squared_error, "rootMeanSquaredError"),
        "tValues" => (t_values, "tValues"),
    ];
    methods: [];
    relations: [
        "predictions" => (predictions, "predictions"),
        "residuals" => (residuals, "residuals"),
    ];
    relation_methods: [];
}

native_summary! {
    PyLinearRegressionTrainingSummary = "LinearRegressionTrainingSummary"
        in "pyspark.ml.connect.regression"
        extends PyLinearRegressionSummary;
    properties: [
        "objectiveHistory" => (objective_history, "objectiveHistory"),
        "totalIterations" => (total_iterations, "totalIterations"),
    ];
    methods: [];
    relations: [];
    relation_methods: [];
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyLinearRegression>(m)?;
    object::register_class::<PyLinearRegressionModel>(m)?;
    object::register_class::<PyLinearRegressionSummary>(m)?;
    object::register_class::<PyLinearRegressionTrainingSummary>(m)?;
    Ok(())
}
