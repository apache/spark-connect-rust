// SPDX-License-Identifier: Apache-2.0
//! Generalized linear regression estimator, fitted model and summaries.
use super::*;
use spark_connect::ml::GeneralizedLinearRegression;

/// Generalized linear regression fitted and cached by Spark Connect.
#[pyclass(
    subclass,
    name = "GeneralizedLinearRegression",
    module = "pyspark.ml.connect.regression"
)]
pub struct PyGeneralizedLinearRegression {
    inner: GeneralizedLinearRegression,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
}

const GENERALIZED_LINEAR_REGRESSION_PARAMS: &[(&str, Kind)] = &[
    ("labelCol", Kind::Str),
    ("featuresCol", Kind::Str),
    ("predictionCol", Kind::Str),
    ("family", Kind::Str),
    ("link", Kind::Str),
    ("fitIntercept", Kind::Bool),
    ("maxIter", Kind::Int),
    ("tol", Kind::Float),
    ("regParam", Kind::Float),
    ("weightCol", Kind::Str),
    ("solver", Kind::Str),
    ("linkPredictionCol", Kind::Str),
    ("variancePower", Kind::Float),
    ("linkPower", Kind::Float),
    ("offsetCol", Kind::Str),
    ("aggregationDepth", Kind::Int),
];

native_pymethods! {
    PyGeneralizedLinearRegression;
    jvm: "org.apache.spark.ml.regression.GeneralizedLinearRegression", op: Estimator;
    params: [
    "aggregationDepth" => ("getAggregationDepth", get_aggregation_depth, param_aggregation_depth),
    "family" => ("getFamily", get_family, param_family),
    "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
    "fitIntercept" => ("getFitIntercept", get_fit_intercept, param_fit_intercept),
    "labelCol" => ("getLabelCol", get_label_col, param_label_col),
    "link" => ("getLink", get_link, param_link),
    "linkPower" => ("getLinkPower", get_link_power, param_link_power),
    "linkPredictionCol" => (
        "getLinkPredictionCol",
        get_link_prediction_col,
        param_link_prediction_col
    ),
    "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
    "offsetCol" => ("getOffsetCol", get_offset_col, param_offset_col),
    "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    "regParam" => ("getRegParam", get_reg_param, param_reg_param),
    "solver" => ("getSolver", get_solver, param_solver),
    "tol" => ("getTol", get_tol, param_tol),
    "variancePower" => ("getVariancePower", get_variance_power, param_variance_power),
    "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, labelCol='label', featuresCol='features', predictionCol='prediction', family='gaussian', link=None, fitIntercept=True, maxIter=25, tol=1e-06, regParam=0.0, weightCol=None, solver='irls', linkPredictionCol=None, variancePower=0.0, linkPower=None, offsetCol=None, aggregationDepth=2)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: GeneralizedLinearRegression::new(),
            unsendable: Vec::new(),
            own_defaults: Vec::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(
            &mut this,
            "GeneralizedLinearRegression",
            &[],
            GENERALIZED_LINEAR_REGRESSION_PARAMS,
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
        text_signature = "(self, *, labelCol='label', featuresCol='features', predictionCol='prediction', family='gaussian', link=None, fitIntercept=True, maxIter=25, tol=1e-06, regParam=0.0, weightCol=None, solver='irls', linkPredictionCol=None, variancePower=0.0, linkPower=None, offsetCol=None, aggregationDepth=2)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(
            slf,
            "GeneralizedLinearRegression",
            GENERALIZED_LINEAR_REGRESSION_PARAMS,
            args,
            kwargs,
        )
    }

    #[pyo3(name = "setLabelCol")]
    fn set_label_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "labelCol", Kind::Str, value)
    }

    #[pyo3(name = "setFeaturesCol")]
    fn set_feature_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "featuresCol", Kind::Str, value)
    }

    #[pyo3(name = "setPredictionCol")]
    fn set_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "predictionCol", Kind::Str, value)
    }

    #[pyo3(name = "setFamily")]
    fn set_family<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "family", Kind::Str, value)
    }

    #[pyo3(name = "setLink")]
    fn set_link<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "link", Kind::Str, value)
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

    #[pyo3(name = "setRegParam")]
    fn set_reg_param<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "regParam", Kind::Float, value)
    }

    #[pyo3(name = "setWeightCol")]
    fn set_weight_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "weightCol", Kind::Str, value)
    }

    #[pyo3(name = "setSolver")]
    fn set_solver<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "solver", Kind::Str, value)
    }

    #[pyo3(name = "setLinkPredictionCol")]
    fn set_link_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "linkPredictionCol", Kind::Str, value)
    }

    #[pyo3(name = "setVariancePower")]
    fn set_variance_power<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "variancePower", Kind::Float, value)
    }

    #[pyo3(name = "setLinkPower")]
    fn set_link_power<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "linkPower", Kind::Float, value)
    }

    #[pyo3(name = "setOffsetCol")]
    fn set_offset_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "offsetCol", Kind::Str, value)
    }

    #[pyo3(name = "setAggregationDepth")]
    fn set_aggregation_depth<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "aggregationDepth", Kind::Int, value)
    }

    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyGeneralizedLinearRegressionModel>>> {
        fit_with(slf, dataset, params, || {
            fit_native_model(slf, dataset, |py, model, df| {
                PyGeneralizedLinearRegressionModel::fitted(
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

impl params_api::NativeInstance for PyGeneralizedLinearRegression {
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
    PyGeneralizedLinearRegression => GeneralizedLinearRegression { defaults: own_defaults },
);

/// The training summary object of a GeneralizedLinearRegressionModel, as `_summaryCls` makes it.
fn glr_summary(
    py: Python<'_>,
    _model: &object::ModelCore,
    target: spark_connect::ml::MlTarget,
) -> PyResult<Py<PyAny>> {
    Ok(crate::ml::object::new_py(
        py,
        PyGeneralizedLinearRegressionTrainingSummary::from(py, target),
    )?
    .into_any())
}

native_model! {
    PyGeneralizedLinearRegressionModel = "GeneralizedLinearRegressionModel"
        in "pyspark.ml.connect.regression",
        jvm: "org.apache.spark.ml.regression.GeneralizedLinearRegressionModel";
    params: [
    "aggregationDepth" => ("getAggregationDepth", get_aggregation_depth, param_aggregation_depth),
    "family" => ("getFamily", get_family, param_family),
    "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
    "fitIntercept" => ("getFitIntercept", get_fit_intercept, param_fit_intercept),
    "labelCol" => ("getLabelCol", get_label_col, param_label_col),
    "link" => ("getLink", get_link, param_link),
    "linkPower" => ("getLinkPower", get_link_power, param_link_power),
    "linkPredictionCol" => (
        "getLinkPredictionCol",
        get_link_prediction_col,
        param_link_prediction_col
    ),
    "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
    "offsetCol" => ("getOffsetCol", get_offset_col, param_offset_col),
    "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    "regParam" => ("getRegParam", get_reg_param, param_reg_param),
    "solver" => ("getSolver", get_solver, param_solver),
    "tol" => ("getTol", get_tol, param_tol),
    "variancePower" => ("getVariancePower", get_variance_power, param_variance_power),
    "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    setters: [
        "setFeaturesCol" => (set__features_col, "featuresCol"),
        "setLinkPredictionCol" => (set__link_prediction_col, "linkPredictionCol"),
        "setPredictionCol" => (set__prediction_col, "predictionCol"),
    ];
    properties: [
        "coefficients" => (coefficients, "coefficients"),
        "intercept" => (intercept, "intercept"),
        "numFeatures" => (num_features, "numFeatures"),
    ];
    methods: [
        "predict" => (predict, "predict", (value)),
    ];
    relations: [];
    relation_methods: [];
    summary: Some(glr_summary);
    cached: [];

    /// The training summary of the fit, as `HasTrainingSummary.summary` over Spark Connect: the
    /// same object on every call, of a model that this client fitted, else PySpark's RuntimeError.
    #[getter]
    fn summary(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        slf.try_borrow()?.core.summary_object(slf.as_any(), glr_summary)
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
    ) -> PyResult<Py<PyGeneralizedLinearRegressionSummary>> {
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
        let object =
            crate::ml::object::new_py(py, PyGeneralizedLinearRegressionSummary::from(py, summary))?;
        crate::ml::object::evaluated(slf.as_any(), object)
    }

}

native_summary! {
    PyGeneralizedLinearRegressionSummary = "GeneralizedLinearRegressionSummary"
        in "pyspark.ml.connect.regression";
    properties: [
        "aic" => (aic, "aic"),
        "degreesOfFreedom" => (degrees_of_freedom, "degreesOfFreedom"),
        "deviance" => (deviance, "deviance"),
        "dispersion" => (dispersion, "dispersion"),
        "nullDeviance" => (null_deviance, "nullDeviance"),
        "numInstances" => (num_instances, "numInstances"),
        "predictionCol" => (prediction_col, "predictionCol"),
        "rank" => (rank, "rank"),
        "residualDegreeOfFreedom" => (residual_degree_of_freedom, "residualDegreeOfFreedom"),
        "residualDegreeOfFreedomNull" => (
            residual_degree_of_freedom_null,
            "residualDegreeOfFreedomNull"
        ),
    ];
    methods: [];
    relations: [
        "predictions" => (predictions, "predictions"),
    ];
    relation_methods: [
        "residuals" => (residuals, "residuals", "($self, residualsType='deviance')"),
    ];
}

native_summary! {
    PyGeneralizedLinearRegressionTrainingSummary = "GeneralizedLinearRegressionTrainingSummary"
        in "pyspark.ml.connect.regression"
        extends PyGeneralizedLinearRegressionSummary;
    properties: [
        "coefficientStandardErrors" => (coefficient_standard_errors, "coefficientStandardErrors"),
        "numIterations" => (num_iterations, "numIterations"),
        "pValues" => (p_values, "pValues"),
        "solver" => (solver, "solver"),
        "tValues" => (t_values, "tValues"),
    ];
    methods: [];
    relations: [];
    relation_methods: [];

    /// The server's description of the summary (its coefficients table and deviances), as
    /// PySpark's `__repr__` (its `toString`).
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let target = Self::fetch_target(slf)?;
        let out = crate::ml::object::fetch_py(py, &target, "toString", &[])?;
        crate::ml::object::fetch_output_to_py(py, out)
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyGeneralizedLinearRegression>(m)?;
    object::register_class::<PyGeneralizedLinearRegressionModel>(m)?;
    object::register_class::<PyGeneralizedLinearRegressionSummary>(m)?;
    object::register_class::<PyGeneralizedLinearRegressionTrainingSummary>(m)?;
    Ok(())
}
