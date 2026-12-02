// SPDX-License-Identifier: Apache-2.0
//! Isotonic regression estimator and fitted model.
use super::*;
use spark_connect::ml::IsotonicRegression;

/// Univariate isotonic or antitonic regression using Spark's JVM implementation.
#[pyclass(
    subclass,
    name = "IsotonicRegression",
    module = "pyspark.ml.connect.regression"
)]
pub struct PyIsotonicRegression {
    inner: IsotonicRegression,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
}

const ISOTONIC_REGRESSION_PARAMS: &[(&str, Kind)] = &[
    ("featuresCol", Kind::Str),
    ("labelCol", Kind::Str),
    ("predictionCol", Kind::Str),
    ("weightCol", Kind::Str),
    ("isotonic", Kind::Bool),
    ("featureIndex", Kind::Int),
];

native_pymethods! {
    PyIsotonicRegression;
    jvm: "org.apache.spark.ml.regression.IsotonicRegression", op: Estimator;
    params: [
    "featureIndex" => ("getFeatureIndex", get_feature_index, param_feature_index),
    "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
    "isotonic" => ("getIsotonic", get_isotonic, param_isotonic),
    "labelCol" => ("getLabelCol", get_label_col, param_label_col),
    "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, featuresCol='features', labelCol='label', predictionCol='prediction', weightCol=None, isotonic=True, featureIndex=0)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: IsotonicRegression::new(),
            unsendable: Vec::new(),
            own_defaults: params_api::OwnDefaults::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(
            &mut this,
            "IsotonicRegression",
            &[],
            ISOTONIC_REGRESSION_PARAMS,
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
        text_signature = "(self, *, featuresCol='features', labelCol='label', predictionCol='prediction', weightCol=None, isotonic=True, featureIndex=0)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(
            slf,
            "IsotonicRegression",
            ISOTONIC_REGRESSION_PARAMS,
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

    #[pyo3(name = "setWeightCol")]
    fn set_weight_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "weightCol", Kind::Str, value)
    }

    #[pyo3(name = "setIsotonic")]
    fn set_isotonic<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "isotonic", Kind::Bool, value)
    }

    #[pyo3(name = "setFeatureIndex")]
    fn set_feature_index<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "featureIndex", Kind::Int, value)
    }

    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyIsotonicRegressionModel>>> {
        fit_with(slf, dataset, params, || {
            fit_native_model(slf, dataset, |py, model, df| {
                PyIsotonicRegressionModel::fitted(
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

impl params_api::NativeInstance for PyIsotonicRegression {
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
    PyIsotonicRegression => IsotonicRegression { defaults: own_defaults },
);

native_model! {
    PyIsotonicRegressionModel = "IsotonicRegressionModel"
        in "pyspark.ml.connect.regression",
        jvm: "org.apache.spark.ml.regression.IsotonicRegressionModel";
    params: [
    "featureIndex" => ("getFeatureIndex", get_feature_index, param_feature_index),
    "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
    "isotonic" => ("getIsotonic", get_isotonic, param_isotonic),
    "labelCol" => ("getLabelCol", get_label_col, param_label_col),
    "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    setters: [
        "setFeatureIndex" => (set__feature_index, "featureIndex"),
        "setFeaturesCol" => (set__features_col, "featuresCol"),
        "setPredictionCol" => (set__prediction_col, "predictionCol"),
    ];
    properties: [
        "boundaries" => (boundaries, "boundaries"),
        "numFeatures" => (num_features, "numFeatures"),
        "predictions" => (predictions, "predictions"),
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
    object::register_class::<PyIsotonicRegression>(m)?;
    object::register_class::<PyIsotonicRegressionModel>(m)?;
    Ok(())
}
