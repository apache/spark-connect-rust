// SPDX-License-Identifier: Apache-2.0
//! Factorization machines regressor and fitted model.
use super::*;
use spark_connect::ml::FMRegressor;

/// Factorization machines regression using Spark's JVM implementation.
#[pyclass(
    subclass,
    name = "FMRegressor",
    module = "pyspark.ml.connect.regression"
)]
pub struct PyFMRegressor {
    inner: FMRegressor,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
}

const FMREGRESSOR_PARAMS: &[(&str, Kind)] = &[
    ("featuresCol", Kind::Str),
    ("labelCol", Kind::Str),
    ("predictionCol", Kind::Str),
    ("factorSize", Kind::Int),
    ("fitIntercept", Kind::Bool),
    ("fitLinear", Kind::Bool),
    ("regParam", Kind::Float),
    ("miniBatchFraction", Kind::Float),
    ("initStd", Kind::Float),
    ("maxIter", Kind::Int),
    ("stepSize", Kind::Float),
    ("tol", Kind::Float),
    ("solver", Kind::Str),
    ("seed", Kind::Int),
];

native_pymethods! {
    PyFMRegressor;
    jvm: "org.apache.spark.ml.regression.FMRegressor", op: Estimator;
    params: [
    "factorSize" => ("getFactorSize", get_factor_size, param_factor_size),
    "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
    "fitIntercept" => ("getFitIntercept", get_fit_intercept, param_fit_intercept),
    "fitLinear" => ("getFitLinear", get_fit_linear, param_fit_linear),
    "initStd" => ("getInitStd", get_init_std, param_init_std),
    "labelCol" => ("getLabelCol", get_label_col, param_label_col),
    "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
    "miniBatchFraction" => (
        "getMiniBatchFraction",
        get_mini_batch_fraction,
        param_mini_batch_fraction
    ),
    "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    "regParam" => ("getRegParam", get_reg_param, param_reg_param),
    "seed" => ("getSeed", get_seed, param_seed),
    "solver" => ("getSolver", get_solver, param_solver),
    "stepSize" => ("getStepSize", get_step_size, param_step_size),
    "tol" => ("getTol", get_tol, param_tol),
    "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, featuresCol='features', labelCol='label', predictionCol='prediction', factorSize=8, fitIntercept=True, fitLinear=True, regParam=0.0, miniBatchFraction=1.0, initStd=0.01, maxIter=100, stepSize=1.0, tol=1e-06, solver='adamW', seed=None)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: FMRegressor::new(),
            unsendable: Vec::new(),
            own_defaults: params_api::OwnDefaults::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(
            &mut this,
            "FMRegressor",
            &[],
            FMREGRESSOR_PARAMS,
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
        text_signature = "(self, *, featuresCol='features', labelCol='label', predictionCol='prediction', factorSize=8, fitIntercept=True, fitLinear=True, regParam=0.0, miniBatchFraction=1.0, initStd=0.01, maxIter=100, stepSize=1.0, tol=1e-06, solver='adamW', seed=None)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(slf, "FMRegressor", FMREGRESSOR_PARAMS, args, kwargs)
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

    #[pyo3(name = "setFactorSize")]
    fn set_factor_size<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "factorSize", Kind::Int, value)
    }

    #[pyo3(name = "setFitIntercept")]
    fn set_fit_intercept<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "fitIntercept", Kind::Bool, value)
    }

    #[pyo3(name = "setFitLinear")]
    fn set_fit_linear<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "fitLinear", Kind::Bool, value)
    }

    #[pyo3(name = "setRegParam")]
    fn set_reg_param<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "regParam", Kind::Float, value)
    }

    #[pyo3(name = "setMiniBatchFraction")]
    fn set_mini_batch_fraction<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "miniBatchFraction", Kind::Float, value)
    }

    #[pyo3(name = "setInitStd")]
    fn set_init_std<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "initStd", Kind::Float, value)
    }

    #[pyo3(name = "setMaxIter")]
    fn set_max_iter<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxIter", Kind::Int, value)
    }

    #[pyo3(name = "setStepSize")]
    fn set_step_size<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "stepSize", Kind::Float, value)
    }

    #[pyo3(name = "setTol")]
    fn set_tol<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "tol", Kind::Float, value)
    }

    #[pyo3(name = "setSolver")]
    fn set_solver<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "solver", Kind::Str, value)
    }

    #[pyo3(name = "setSeed")]
    fn set_seed<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "seed", Kind::Int, value)
    }

    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyFMRegressionModel>>> {
        fit_with(slf, dataset, params, || {
            fit_native_model(slf, dataset, |py, model, df| {
                PyFMRegressionModel::fitted(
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

impl params_api::NativeInstance for PyFMRegressor {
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
    PyFMRegressor => FMRegressor { defaults: own_defaults },
);

native_model! {
    PyFMRegressionModel = "FMRegressionModel"
        in "pyspark.ml.connect.regression",
        jvm: "org.apache.spark.ml.regression.FMRegressionModel";
    params: [
    "factorSize" => ("getFactorSize", get_factor_size, param_factor_size),
    "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
    "fitIntercept" => ("getFitIntercept", get_fit_intercept, param_fit_intercept),
    "fitLinear" => ("getFitLinear", get_fit_linear, param_fit_linear),
    "initStd" => ("getInitStd", get_init_std, param_init_std),
    "labelCol" => ("getLabelCol", get_label_col, param_label_col),
    "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
    "miniBatchFraction" => (
        "getMiniBatchFraction",
        get_mini_batch_fraction,
        param_mini_batch_fraction
    ),
    "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    "regParam" => ("getRegParam", get_reg_param, param_reg_param),
    "seed" => ("getSeed", get_seed, param_seed),
    "solver" => ("getSolver", get_solver, param_solver),
    "stepSize" => ("getStepSize", get_step_size, param_step_size),
    "tol" => ("getTol", get_tol, param_tol),
    "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    setters: [
        "setFeaturesCol" => (set__features_col, "featuresCol"),
        "setPredictionCol" => (set__prediction_col, "predictionCol"),
    ];
    properties: [
        "factors" => (factors, "factors"),
        "intercept" => (intercept, "intercept"),
        "linear" => (linear, "linear"),
        "numFeatures" => (num_features, "numFeatures"),
    ];
    methods: [
        "predict" => (predict, "predict", (value)),
    ];
    relations: [];
    relation_methods: [];
    summary: None;
    cached: [];
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyFMRegressor>(m)?;
    object::register_class::<PyFMRegressionModel>(m)?;
    Ok(())
}
