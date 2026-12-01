// SPDX-License-Identifier: Apache-2.0
//! Native Python frequent-pattern mining APIs: the estimators FPGrowth and PrefixSpan, and the
//! typed model FPGrowthModel, as PySpark's `pyspark.ml.fpm` has them over Spark Connect.
use super::*;
use spark_connect::ml::{FPGrowth, PrefixSpan};

const FPGROWTH_PARAMS: &[(&str, Kind)] = &[
    ("itemsCol", Kind::Str),
    ("minConfidence", Kind::Float),
    ("minSupport", Kind::Float),
    ("numPartitions", Kind::Int),
    ("predictionCol", Kind::Str),
];

const PREFIX_SPAN_PARAMS: &[(&str, Kind)] = &[
    ("maxLocalProjDBSize", Kind::Int),
    ("maxPatternLength", Kind::Int),
    ("minSupport", Kind::Float),
    ("sequenceCol", Kind::Str),
];

/// FPGrowth, as PySpark's `FPGrowth` over Spark Connect: an estimator of its params.
#[pyclass(subclass, name = "FPGrowth", module = "pyspark.ml.connect.fpm")]
pub struct PyFPGrowth {
    inner: FPGrowth,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
}

native!(PyFPGrowth => FPGrowth { defaults: own_defaults });

impl PyFPGrowth {
    // The default factory returns the typed native model. Python overrides can return another
    // model class or customize the parameters copied onto the result.
    fn has_custom_model_hooks(slf: &Bound<'_, Self>) -> PyResult<bool> {
        let Some(class) = object::public_class::<Self>(slf.py()) else {
            return Ok(false);
        };
        if !slf.is_instance(&class)? {
            return Ok(false);
        }
        for name in ["_create_model", "_copyValues"] {
            let default = class.getattr(name)?;
            let method = slf.getattr(name)?;
            if !method
                .getattr_opt("__func__")?
                .is_some_and(|f| f.is(&default))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

native_pymethods! {
    PyFPGrowth;
    jvm: "org.apache.spark.ml.fpm.FPGrowth", op: Estimator;
    params: [
        "itemsCol" => ("getItemsCol", get_items_col, param_items_col),
        "minConfidence" => ("getMinConfidence", get_min_confidence, param_min_confidence),
        "minSupport" => ("getMinSupport", get_min_support, param_min_support),
        "numPartitions" => ("getNumPartitions", get_num_partitions, param_num_partitions),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, minSupport=0.3, minConfidence=0.8, itemsCol='items', predictionCol='prediction', numPartitions=None)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: FPGrowth::new(),
            unsendable: Vec::new(),
            own_defaults: Vec::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(&mut this, "FPGrowth", &[], FPGROWTH_PARAMS, args, kwargs)?;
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
        text_signature = "(self, *, minSupport=0.3, minConfidence=0.8, itemsCol='items', predictionCol='prediction', numPartitions=None)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(slf, "FPGrowth", FPGROWTH_PARAMS, args, kwargs)
    }
    #[pyo3(name = "setItemsCol")]
    fn set_items_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "itemsCol", Kind::Str, value)
    }
    #[pyo3(name = "setMinConfidence")]
    fn set_min_confidence<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minConfidence", Kind::Float, value)
    }
    #[pyo3(name = "setMinSupport")]
    fn set_min_support<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minSupport", Kind::Float, value)
    }
    #[pyo3(name = "setNumPartitions")]
    fn set_num_partitions<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "numPartitions", Kind::Int, value)
    }
    #[pyo3(name = "setPredictionCol")]
    fn set_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "predictionCol", Kind::Str, value)
    }
    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyAny>>> {
        fit_with(slf, dataset, params, || {
            if Self::has_custom_model_hooks(slf)? {
                let py = slf.py();
                let df = dataset_of(dataset, "fit")?;
                let trained = run_estimator_fit(py, &mut snapshot(slf)?, &df)?;
                let object = trained.ml_ref().expect("FPGrowth fits a cached model");
                let reference = object::remote_model_ref(py, object.id())?;
                let model = slf.call_method1("_create_model", (reference,))?;
                // The custom wrapper now owns the server reference.
                object.keep();
                model.call_method1("_resetUid", (slf.getattr("uid")?,))?;
                return Ok(slf.call_method1("_copyValues", (model,))?.unbind());
            }
            fit_native_model(slf, dataset, |py, model, df| {
                PyFPGrowthModel::fitted(py, model, df, object::SummaryDataset::None)
            }).map(Py::into_any)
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

impl params_api::NativeInstance for PyFPGrowth {
    fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
        crate::ml::object::new_py(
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

native_model! {
    PyFPGrowthModel = "FPGrowthModel" in "pyspark.ml.connect.fpm",
        jvm: "org.apache.spark.ml.fpm.FPGrowthModel";
    params: [
        "itemsCol" => ("getItemsCol", get_items_col, param_items_col),
        "minConfidence" => ("getMinConfidence", get_min_confidence, param_min_confidence),
        "minSupport" => ("getMinSupport", get_min_support, param_min_support),
        "numPartitions" => ("getNumPartitions", get_num_partitions, param_num_partitions),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
    ];
    setters: [
        "setItemsCol" => (set_items_col, "itemsCol"),
        "setMinConfidence" => (set_min_confidence, "minConfidence"),
        "setPredictionCol" => (set_prediction_col, "predictionCol"),
    ];
    properties: [];
    methods: [];
    relations: [
        "associationRules" => (association_rules, "associationRules"),
        "freqItemsets" => (freq_itemsets, "freqItemsets"),
    ];
    relation_methods: [];
    summary: None;
    cached: [];
}

/// Native PrefixSpan: it mines sequential patterns directly, with no model, and has no persistence
/// in Spark.
#[pyclass(subclass, name = "PrefixSpan", module = "pyspark.ml.connect.fpm")]
pub struct PyPrefixSpan {
    inner: PrefixSpan,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
    /// The uid of the object, as `Identifiable` makes it of the class name (PrefixSpan has no JVM
    /// operator to hold it).
    uid: String,
}
native!(PyPrefixSpan => PrefixSpan { defaults: own_defaults });

impl params_api::NativeInstance for PyPrefixSpan {
    fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
        crate::ml::object::new_py(
            py,
            Self {
                inner: self.inner.clone(),
                unsendable: self.unsendable.clone(),
                own_defaults: params_api::clone_own_defaults(py, &self.own_defaults),
                gc_ready: crate::gc::GcReady::new(),
                uid: self.uid.clone(),
            },
        )
    }

    fn uid(&self) -> String {
        self.uid.clone()
    }

    fn set_uid(&mut self, uid: &str) {
        self.uid = uid.to_string();
    }
}

native_pymethods! {
    PyPrefixSpan;
    persistence: none;
    params: [
        "maxLocalProjDBSize" => (
            "getMaxLocalProjDBSize",
            get_max_local_proj_dbsize,
            param_max_local_proj_dbsize
        ),
        "maxPatternLength" => (
            "getMaxPatternLength",
            get_max_pattern_length,
            param_max_pattern_length
        ),
        "minSupport" => ("getMinSupport", get_min_support, param_min_support),
        "sequenceCol" => ("getSequenceCol", get_sequence_col, param_sequence_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, minSupport=0.1, maxPatternLength=10, maxLocalProjDBSize=32000000, sequenceCol='sequence')")]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut this = Self {
            inner: PrefixSpan::new(),
            unsendable: Vec::new(),
            own_defaults: Vec::new(),
            gc_ready: crate::gc::GcReady::new(),
            uid: params_api::random_uid(py, "PrefixSpan")?,
        };
        init_params(
            &mut this,
            "PrefixSpan",
            &[],
            PREFIX_SPAN_PARAMS,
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
        text_signature = "(self, *, minSupport=0.1, maxPatternLength=10, maxLocalProjDBSize=32000000, sequenceCol='sequence')"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(slf, "PrefixSpan", PREFIX_SPAN_PARAMS, args, kwargs)
    }
    #[pyo3(name = "setMaxLocalProjDBSize")]
    fn set_max_local_proj_db_size<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxLocalProjDBSize", Kind::Int, value)
    }
    #[pyo3(name = "setMaxPatternLength")]
    fn set_max_pattern_length<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxPatternLength", Kind::Int, value)
    }
    #[pyo3(name = "setMinSupport")]
    fn set_min_support<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minSupport", Kind::Float, value)
    }
    #[pyo3(name = "setSequenceCol")]
    fn set_sequence_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "sequenceCol", Kind::Str, value)
    }
    /// A copy of the same uid and params, with `extra`, as `Params.copy`.
    #[pyo3(name = "copy", signature = (extra=None))]
    fn __params_copy<'py>(
        slf: &Bound<'py, Self>,
        extra: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        params_api::copy(slf, extra)
    }
    /// The patterns of `dataset`, as PySpark's `findFrequentSequentialPatterns`: the helper relation
    /// of `prefixSpanFindFrequentSequentialPatterns` of the dataset and the params `getMinSupport`,
    /// `getMaxPatternLength`, `getMaxLocalProjDBSize` and `getSequenceCol`, as `invoke_helper_relation`
    /// sends them. Of the active session first (the AssertionError of its assert, without one), and
    /// each argument as `serialize` sends it (see `object::fetch_arg_of`): a dataset that is not a
    /// DataFrame is sent for the server to reject when the result is analyzed.
    #[pyo3(name = "findFrequentSequentialPatterns")]
    fn find_frequent_sequential_patterns(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
    ) -> PyResult<crate::dataframe::NewDataFrame> {
        let py = slf.py();
        if let Some(class) = object::public_class::<Self>(py) {
            if slf.is_instance(&class)? && slf.getattr("_java_obj")?.is_none() {
                return Err(pyo3::exceptions::PyAssertionError::new_err(()));
            }
        }
        let getters = [
            "getMinSupport",
            "getMaxPatternLength",
            "getMaxLocalProjDBSize",
            "getSequenceCol",
        ];
        let params = getters
            .iter()
            .map(|getter| slf.call_method0(*getter))
            .collect::<PyResult<Vec<_>>>()?;
        let session = crate::session::active_session(py)
            .ok_or_else(|| pyo3::exceptions::PyAssertionError::new_err(()))?
            .borrow(py)
            .session
            .clone();
        let input = object::fetch_arg_of(dataset)?;
        let args = params.iter().map(object::fetch_arg_of).collect::<PyResult<Vec<_>>>()?;
        Ok(PyDataFrame::new(
            PrefixSpan::find_frequent_sequential_patterns_with_args(&session, input, args).to_pyerr()?,
        ))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    super::object::register_class::<PyFPGrowth>(m)?;
    super::object::register_class::<PyFPGrowthModel>(m)?;
    super::object::register_class::<PyPrefixSpan>(m)?;
    Ok(())
}
