// SPDX-License-Identifier: Apache-2.0
//! One-vs-rest reduction and its fitted collection of binary classifiers.
use super::fm::{PyFMClassificationModel, PyFMClassifier};
use super::linear_svc::{PyLinearSVC, PyLinearSVCModel};
use super::logistic::{PyLogisticRegression, PyLogisticRegressionModel};
use super::mlp::{PyMultilayerPerceptronClassificationModel, PyMultilayerPerceptronClassifier};
use super::naive_bayes::{PyNaiveBayes, PyNaiveBayesModel};
use super::tree::{
    PyDecisionTreeClassificationModel, PyDecisionTreeClassifier, PyGBTClassificationModel,
    PyGBTClassifier, PyRandomForestClassificationModel, PyRandomForestClassifier,
};
use super::*;
use crate::errors::ResultExt;
use crate::ml::pipeline_api::{load_metadata_dict, load_params_instance, metadata_str, writable};
use spark_connect::ml::{
    join_path, save_metadata, Metadata, OneVsRestModel as CoreOneVsRestModel, SubModel,
};
use spark_connect::ml::{Classifier, OneVsRest};
use spark_connect::SparkSession;
use std::sync::{Mutex, PoisonError};

/// Native OneVsRest.
#[pyclass(
    subclass,
    name = "OneVsRest",
    module = "pyspark.ml.connect.classification"
)]
pub struct PyOneVsRest {
    inner: OneVsRest,
    /// The Python values of the identity params, which the core does not hold: the classifier.
    raw: Vec<(&'static str, Py<PyAny>)>,
    own_defaults: params_api::OwnDefaults,
    /// The order of the set params, of which a load makes PySpark's `_paramMap` (the classifier,
    /// then the params of the metadata in its order); the defaults of a load are of the names of
    /// the params, as its `_resetUid` makes them.
    set_order: params_api::SetOrder,
    /// Whether the value is written, which `__traverse__` checks first (see `crate::gc::GcReady`).
    gc_ready: crate::gc::GcReady,
}

const ONE_VS_REST_PARAMS: &[(&str, Kind)] = &[
    ("classifier", Kind::Identity),
    ("featuresCol", Kind::Str),
    ("labelCol", Kind::Str),
    ("predictionCol", Kind::Str),
    ("rawPredictionCol", Kind::Str),
    ("weightCol", Kind::Str),
    // PySpark compares it in Python and never sends it, so an int of any size is kept as it is
    // (an int beyond a long under the reserved key of `put_model_param`), as its `_paramMap`
    // holds it, and saved and loaded as it is.
    ("parallelism", Kind::Int),
];

impl params_api::ParamsHolder for PyOneVsRest {
    fn set_value(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        if let Some((_, value)) = self.raw.iter().find(|(n, _)| *n == name) {
            return Ok(Some(value.clone_ref(py)));
        }
        params_api::literal_value(py, self.inner.params(), name)
    }

    fn put(&mut self, py: Python<'_>, name: &'static str, value: Converted) -> PyResult<()> {
        self.raw.retain(|(n, _)| *n != name);
        let params = std::mem::take(self.inner.params_mut());
        *self.inner.params_mut() = match value {
            Converted::Raw(value) => {
                self.raw.push((name, value));
                params.clear_param(name)
            }
            value => object::put_model_param(py, params, name, value)?,
        };
        self.set_order.put(name);
        Ok(())
    }

    fn own_default(&self, py: Python<'_>, name: &str) -> Option<Py<PyAny>> {
        params_api::own_default_of(py, &self.own_defaults, name)
    }

    fn put_own_default(&mut self, name: &'static str, value: Py<PyAny>) -> bool {
        params_api::put_own_default_in(&mut self.own_defaults, name, value);
        true
    }

    fn unset(&mut self, name: &'static str) -> PyResult<()> {
        self.raw.retain(|(n, _)| *n != name);
        let params = std::mem::take(self.inner.params_mut()).clear_param(name);
        *self.inner.params_mut() = params;
        self.set_order.unset(name);
        Ok(())
    }

    /// The defaults of the names of the params, and the set params in the order of their setting.
    fn map_order(&self) -> Option<(Vec<&'static str>, Vec<&'static str>)> {
        Some((Vec::new(), self.set_order.names()))
    }
}

native_pymethods! {
    PyOneVsRest;
    persistence: python;
    params: [
        "classifier" => ("getClassifier", get_classifier, param_classifier),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "parallelism" => ("getParallelism", get_parallelism, param_parallelism),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "rawPredictionCol" => (
            "getRawPredictionCol",
            get_raw_prediction_col,
            param_raw_prediction_col
        ),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, featuresCol='features', labelCol='label', predictionCol='prediction', rawPredictionCol='rawPrediction', classifier=None, weightCol=None, parallelism=1)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: OneVsRest::new(),
            raw: Vec::new(),
            own_defaults: Vec::new(),
            set_order: params_api::SetOrder::default(),
            gc_ready: crate::gc::GcReady::new(),
        };
        check_classifier_kwarg(kwargs)?;
        set_ovr_params(&mut this, args.py(), "__init__", args, kwargs)?;
        Ok(this)
    }

    /// Visit the classifier, of Python's garbage collector, as PySpark's param map holds it.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        if !self.gc_ready.get() {
            return Ok(());
        }
        params_api::visit_values(&self.raw, &visit)?;
        params_api::visit_values(&self.own_defaults, &visit)
    }

    /// Break a reference cycle that the garbage collector found unreachable: the estimator drops
    /// its classifier.
    fn __clear__(&mut self) {
        if self.gc_ready.get() {
            self.raw.clear();
            self.own_defaults.clear();
        }
    }

    #[pyo3(
        name = "setParams",
        signature = (*args, **kwargs),
        text_signature = "(self, *, featuresCol='features', labelCol='label', predictionCol='prediction', rawPredictionCol='rawPrediction', classifier=None, weightCol=None, parallelism=1)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        check_classifier_kwarg(kwargs)?;
        let py = slf.py();
        for (name, kind, value) in
            bind_params("setParams", "OneVsRest", &[], ONE_VS_REST_PARAMS, args, kwargs)?
        {
            let converted = convert(name, kind, &value)?;
            params_api::ParamsHolder::put(&mut *slf.try_borrow_mut()?, py, name, converted)?;
        }
        Ok(slf)
    }

    #[pyo3(name = "setFeaturesCol")]
    fn set_feature_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_ovr(slf, "featuresCol", Kind::Str, value)
    }

    #[pyo3(name = "setLabelCol")]
    fn set_label_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_ovr(slf, "labelCol", Kind::Str, value)
    }

    #[pyo3(name = "setPredictionCol")]
    fn set_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_ovr(slf, "predictionCol", Kind::Str, value)
    }

    #[pyo3(name = "setRawPredictionCol")]
    fn set_raw_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_ovr(slf, "rawPredictionCol", Kind::Str, value)
    }

    #[pyo3(name = "setWeightCol")]
    fn set_weight_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_ovr(slf, "weightCol", Kind::Str, value)
    }

    #[pyo3(name = "setParallelism")]
    fn set_parallelism<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_ovr(slf, "parallelism", Kind::Int, value)
    }

    /// The classifier, as `OneVsRest.setClassifier`: a native classification estimator, or None.
    #[pyo3(name = "setClassifier")]
    fn set_classifier<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        if !value.is_none() {
            native_classifier(value, false)?;
        }
        set_ovr(slf, "classifier", Kind::Identity, value)
    }

    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyAny>>> {
        // A list of param maps fits once per map (`fit_with`), each in PySpark's order below.
        fit_with(slf, dataset, params, || -> PyResult<_> {
            let py = slf.py();
            // PySpark's `_fit` reads the classifier of the param, which raises its KeyError when
            // it is unset.
            let classifier = slf.call_method0("getClassifier")?;
            // The native fit is that of a classifier of exactly a native class on a Spark
            // DataFrame. PySpark's own `OneVsRest._fit` fits any other over this object's params,
            // as PySpark does: a classifier that is not a native one (PySpark's own classes), or
            // that is of a Python subclass of a native class, whose `fit` and `_fit` the fit of
            // each class runs (`classifier.fit(trainingDataset, paramMap)`), and whose model is
            // PySpark's `OneVsRestModel` of the classifier's models; a None classifier, which
            // fails at its first use there; and a dataset that is not a Spark DataFrame, such as a
            // pandas DataFrame, which fails at the read of its max label.
            let native = dataset.extract::<PyRef<'_, PyDataFrame>>().is_ok()
                && is_native_classifier(&classifier)?;
            if !native {
                return Ok(py
                    .import("pyspark.ml.classification")?
                    .getattr("_one_vs_rest_fit")?
                    .call1((slf, dataset))?
                    .unbind());
            }
            fit_one_vs_rest(slf, dataset, &classifier)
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

    /// As `OneVsRest.copy`: a copy of the same uid and params, with `extra`, and of the classifier
    /// too, a copy of it with `extra` (`self.getClassifier().copy(extra)`).
    #[pyo3(name = "copy", signature = (extra=None))]
    fn __params_copy<'py>(
        slf: &Bound<'py, Self>,
        extra: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        let py = slf.py();
        let that = params_api::copy(slf, extra)?;
        let classifier =
            params_api::ParamsHolder::set_value(&*slf.try_borrow()?, py, "classifier")?;
        if let Some(classifier) = classifier.filter(|c| !c.bind(py).is_none()) {
            let extra = pipeline_api::extra_or_empty(py, extra);
            let copy = classifier.bind(py).call_method1("copy", (extra,))?;
            params_api::ParamsHolder::put(
                &mut *that.try_borrow_mut()?,
                py,
                "classifier",
                Converted::Raw(copy.unbind()),
            )?;
        }
        Ok(that)
    }

    /// The writer of the estimator, as `OneVsRest.write` over Spark Connect (`RemoteMLWriter`,
    /// which saves it as `OneVsRestWriter` does).
    fn write(slf: &Bound<'_, Self>) -> PyResult<Py<object::PyMLWriter>> {
        object::PyMLWriter::new(object::WriteTarget::Python(save_one_vs_rest))
            .object_of(slf.as_any())
    }

    /// Save to `path`, as `MLWritable.save`: `self.write().save(path)`.
    fn save(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.call_method0("write")?.call_method1("save", (path,))?;
        Ok(())
    }

    /// The reader of the class, as `OneVsRest.read` over Spark Connect (`RemoteMLReader`, which
    /// loads it as `OneVsRestReader` does).
    #[classmethod]
    fn read(cls: &Bound<'_, pyo3::types::PyType>) -> PyResult<Py<object::PyMLReader>> {
        let reader = object::PyMLReader::python(load_one_vs_rest);
        reader.object_of(cls.as_any())
    }

    /// Load from `path`, as `MLReadable.load`: `cls.read().load(path)`.
    #[classmethod]
    fn load(
        cls: &Bound<'_, pyo3::types::PyType>,
        path: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        Ok(cls.call_method0("read")?.call_method1("load", (path,))?.unbind())
    }
}

/// The fit of the OneVsRest `slf` of the classifier `classifier`, of a native class, on the Spark
/// DataFrame `dataset`, as PySpark's `OneVsRest._fit`: its DataFrame operations are PySpark's own,
/// of this client's DataFrame, in its order and of its Python values and errors, and the fits of
/// the classes are native, of the classifier's params.
fn fit_one_vs_rest(
    slf: &Bound<'_, PyOneVsRest>,
    dataset: &Bound<'_, PyAny>,
    classifier: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let py = slf.py();
    let builtins = py.import("builtins")?;
    let defaults = params_api::fit_defaults(slf)?;
    let label_col = slf.call_method0("getLabelCol")?;
    let features_col = slf.call_method0("getFeaturesCol")?;
    // `numClasses = int(dataset.agg({labelCol: "max"}).head()["max(" + labelCol + ")"]) + 1`, of
    // the max of the label column as it is (of a string column, its greatest string) and of
    // Python's `int`, which raises its errors of a null, a NaN, an infinity or a string that is no
    // integer.
    let measures = PyDict::new(py);
    measures.set_item(&label_col, "max")?;
    let head = dataset
        .call_method1("agg", (measures,))?
        .call_method0("head")?;
    let key = pyo3::types::PyString::new(py, "max(")
        .add(&label_col)?
        .add(")")?;
    let num_classes = builtins
        .getattr("int")?
        .call1((head.get_item(key)?,))?
        .add(1)?;
    // The weight column of a classifier that is a `HasWeightCol`; PySpark warns of the others, by
    // the classifier's `str` (its uid), as `"...{}...".format(classifier)`.
    let mut weight = None;
    let weight_param = slf.getattr("weightCol")?;
    if slf
        .call_method1("isDefined", (weight_param,))?
        .is_truthy()?
        && slf.call_method0("getWeightCol")?.is_truthy()?
    {
        let has_weight = py
            .import("pyspark.ml.param.shared")?
            .getattr("HasWeightCol")?;
        if classifier.is_instance(&has_weight)? {
            weight = Some(slf.call_method0("getWeightCol")?);
        } else {
            let text = format!(
                "weightCol is ignored, as it is not supported by {} now.",
                classifier.str()?
            );
            // PySpark's UserWarning, attributed as PySpark's is: to the line of its
            // `warnings.warn` in `OneVsRest._fit` and to `pyspark.ml.classification` (see
            // `_native_classes._warn_as`).
            let pysparks = py
                .import("pyspark.ml.classification")?
                .getattr("_one_vs_rest_fit")?;
            py.import("pyspark.ml._native_classes")?.call_method1(
                "_warn_as",
                (
                    pysparks,
                    text,
                    py.get_type::<pyo3::exceptions::PyUserWarning>(),
                ),
            )?;
        }
    }
    // `multiclassLabeled = dataset.select(labelCol, featuresCol[, weightCol])`.
    let mut columns = vec![label_col, features_col];
    columns.extend(weight.clone());
    let multiclass = dataset.call_method1("select", PyTuple::new(py, columns)?)?;
    // `handlePersistence = dataset.storageLevel == StorageLevel(False, False, False, False)`.
    let storage_level = py.import("pyspark.storagelevel")?.getattr("StorageLevel")?;
    let not_persisted = dataset
        .getattr("storageLevel")?
        .eq(storage_level.call1((false, false, false, false))?)?;
    // `with _cache_spark_dataset(multiclassLabeled, storageLevel=StorageLevel.MEMORY_AND_DISK,
    // enable=handlePersistence) as multiclassLabeled:`, PySpark's own, which persists it, or saves
    // it under `SPARKML_TEMP_DFS_PATH` and reads it back, and releases it after the fits.
    let kwargs = PyDict::new(py);
    kwargs.set_item("storageLevel", storage_level.getattr("MEMORY_AND_DISK")?)?;
    kwargs.set_item("enable", not_persisted)?;
    let cache = py
        .import("pyspark.ml.util")?
        .getattr("_cache_spark_dataset")?
        .call((multiclass,), Some(&kwargs))?;
    let cached = cache.call_method0("__enter__")?;
    let fitted = (|| {
        // The list of the tasks of the classes, `[trainSingleClass] * numClasses`, which has at
        // most an index-sized number of items; this client takes at most `i32::MAX` classes,
        // beyond which PySpark's list runs out of memory.
        if num_classes.gt(i64::MAX)? {
            return Err(pyo3::exceptions::PyOverflowError::new_err(
                "cannot fit 'int' into an index-sized integer",
            ));
        }
        if num_classes.gt(i32::MAX)? {
            return Err(pyo3::exceptions::PyMemoryError::new_err(()));
        }
        // `ThreadPool(processes=min(self.getParallelism(), numClasses))`, of Python's `min` (of
        // an int of any size, and the TypeError of a None), which needs one process at least.
        let threads = builtins
            .getattr("min")?
            .call1((slf.call_method0("getParallelism")?, &num_classes))?;
        if threads.lt(1)? {
            return Err(PyValueError::new_err(
                "Number of processes must be at least 1",
            ));
        }
        let threads: usize = threads.extract()?;
        let num_classes: usize = num_classes.extract()?;
        // The classifier's params are serialized by its fits, which run in that pool.
        let mut core = slf.try_borrow()?.inner.clone();
        // The reduction reads these columns on the client, including Python defaults.
        // Keep the fitted stage's explicit parameters separate from the per-class fit options.
        let model_params = core.params().clone().clear_param("parallelism");
        for (name, value) in &defaults {
            if matches!(*name, "labelCol" | "featuresCol" | "predictionCol")
                && core.params().get_param(name).is_none()
            {
                let params = std::mem::take(core.params_mut());
                *core.params_mut() = object::put_model_param(
                    py,
                    params,
                    name,
                    convert(name, Kind::Str, value.bind(py))?,
                )?;
            }
        }
        core = core.set_classifier(native_classifier(classifier, true)?);
        core.ensure_operator();
        let training = crate::dataframe::Frame::of(cached.cast::<PyDataFrame>()?)?
            .dataframe
            .clone();
        let weight = weight.map(|name| name.extract::<String>()).transpose()?;
        let session = training.spark_session();
        // Of the plan of the training dataset, of which the fits of the classes are built.
        let (mut model, datasets) =
            crate::interrupt::interruptible_of_values(py, &session, training.held_parts(), || {
                core.fit_classes(&training, num_classes, threads, weight.as_deref())
                    .map_err(Box::new)
            })?;
        // The typed models of the classes, of their binary training sets, which the fits of
        // PySpark's classifier make in the pool, before the cache is released.
        *model.params_mut() = model_params;
        let fit = OneVsRestFit {
            train: training,
            datasets,
        };
        PyOneVsRestModel::fitted(py, Box::new(model), fit, classifier.clone().unbind())
    })();
    let mut fitted = tuning_api::exit_context(&cache, fitted)?;
    // The model has the defaults of the estimator, as `_copyValues` gives it.
    if !slf.call_method1("isSet", ("classifier",))?.is_truthy()? {
        params_api::ParamsHolder::unset(&mut fitted, "classifier")?;
    }
    params_api::copy_defaults(py, defaults, &mut fitted)?;
    Ok(object::new_py(py, fitted)?.into_any())
}

/// Set the param `name` of a OneVsRest of the converter kind `kind`, and return `slf`, as `_set`.
fn set_ovr<'py>(
    slf: Bound<'py, PyOneVsRest>,
    name: &'static str,
    kind: Kind,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyOneVsRest>> {
    let py = slf.py();
    // Converted before the borrow: the conversion runs Python code.
    let converted = convert(name, kind, value)?;
    params_api::ParamsHolder::put(&mut *slf.try_borrow_mut()?, py, name, converted)?;
    Ok(slf)
}

/// Set the params of a constructor (`__init__`) or `setParams` of a OneVsRest, as PySpark's
/// `@keyword_only` binds them to `_set`.
fn set_ovr_params(
    target: &mut PyOneVsRest,
    py: Python<'_>,
    method: &str,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    for (name, kind, value) in
        bind_params(method, "OneVsRest", &[], ONE_VS_REST_PARAMS, args, kwargs)?
    {
        let converted = convert(name, kind, &value)?;
        params_api::ParamsHolder::put(target, py, name, converted)?;
    }
    Ok(())
}

impl params_api::NativeInstance for PyOneVsRest {
    /// As PySpark's `copy`, which copies the classifier too (`self.getClassifier().copy(extra)`).
    fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
        let raw = self
            .raw
            .iter()
            .map(|(name, value)| {
                let value = if *name == "classifier" {
                    value.bind(py).call_method0("copy")?.unbind()
                } else {
                    value.clone_ref(py)
                };
                Ok((*name, value))
            })
            .collect::<PyResult<Vec<_>>>()?;
        object::new_py(
            py,
            Self {
                inner: self.inner.clone(),
                raw,
                own_defaults: params_api::clone_own_defaults(py, &self.own_defaults),
                set_order: self.set_order.clone(),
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

/// The native classifier of a `classifier` keyword of a constructor or `setParams`, which PySpark
/// takes as any object: checked here, as `setClassifier` checks it.
fn check_classifier_kwarg(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    if let Some(classifier) = kwargs.and_then(|kw| kw.get_item("classifier").ok().flatten()) {
        if !classifier.is_none() {
            native_classifier(&classifier, false)?;
        }
    }
    Ok(())
}

/// Whether `value` is of exactly one of the native classification estimators that
/// [`native_classifier`] takes: of its public class (or of the native class itself), and not of a
/// Python subclass of it, whose `fit` and `_fit` PySpark's `OneVsRest._fit` runs for each class.
fn is_native_classifier(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    fn exactly<T: pyo3::PyTypeInfo>(value: &Bound<'_, PyAny>) -> bool {
        let py = value.py();
        let class = value.get_type();
        class.is(T::type_object(py))
            || object::public_class::<T>(py).is_some_and(|public| class.is(&public))
    }
    let builtin = exactly::<PyLogisticRegression>(value)
        || exactly::<PyLinearSVC>(value)
        || exactly::<PyDecisionTreeClassifier>(value)
        || exactly::<PyRandomForestClassifier>(value)
        || exactly::<PyGBTClassifier>(value)
        || exactly::<PyNaiveBayes>(value)
        || exactly::<PyFMClassifier>(value)
        || exactly::<PyMultilayerPerceptronClassifier>(value);
    if !builtin {
        return Ok(false);
    }
    // A fit hook can also be installed on an individual Python estimator.
    let Some(attributes) = value.getattr_opt("__dict__")? else {
        return Ok(true);
    };
    Ok(!attributes.contains("fit")? && !attributes.contains("_fit")?)
}

// Snapshot at fit time, retaining PySpark's reference semantics for a classifier
// mutated after it was assigned to OneVsRest.
fn native_classifier(value: &Bound<'_, PyAny>, validate_params: bool) -> PyResult<Classifier> {
    if let Ok(value) = value.cast::<PyLogisticRegression>() {
        return Ok(if validate_params {
            snapshot(value)?
        } else {
            value.try_borrow()?.inner().clone()
        }
        .into());
    }
    if let Ok(value) = value.cast::<PyLinearSVC>() {
        return Ok(if validate_params {
            snapshot(value)?
        } else {
            value.try_borrow()?.inner().clone()
        }
        .into());
    }
    if let Ok(value) = value.cast::<PyDecisionTreeClassifier>() {
        return Ok(if validate_params {
            snapshot(value)?
        } else {
            value.try_borrow()?.inner().clone()
        }
        .into());
    }
    if let Ok(value) = value.cast::<PyRandomForestClassifier>() {
        return Ok(if validate_params {
            snapshot(value)?
        } else {
            value.try_borrow()?.inner().clone()
        }
        .into());
    }
    if let Ok(value) = value.cast::<PyGBTClassifier>() {
        return Ok(if validate_params {
            snapshot(value)?
        } else {
            value.try_borrow()?.inner().clone()
        }
        .into());
    }
    if let Ok(value) = value.cast::<PyNaiveBayes>() {
        return Ok(if validate_params {
            snapshot(value)?
        } else {
            value.try_borrow()?.inner().clone()
        }
        .into());
    }
    if let Ok(value) = value.cast::<PyFMClassifier>() {
        return Ok(if validate_params {
            snapshot(value)?
        } else {
            value.try_borrow()?.inner().clone()
        }
        .into());
    }
    if let Ok(value) = value.cast::<PyMultilayerPerceptronClassifier>() {
        return Ok(if validate_params {
            snapshot(value)?
        } else {
            value.try_borrow()?.inner().clone()
        }
        .into());
    }
    Err(PyTypeError::new_err("classifier must be a native classification estimator from pyspark.ml.connect.classification"))
}

/// The fit of a OneVsRest, of what its model's submodels are made of: the dataset of the fit's
/// columns, and the binary training set of each class (of its binary label, PySpark's
/// `mc2b$<class>`), which the classifier of the class was fitted on, of which the class's model's
/// training summary is.
struct OneVsRestFit {
    train: DataFrame,
    datasets: Vec<DataFrame>,
}

/// OneVsRestModel: the models of the classes of a fit, with the classifier and the other params
/// that PySpark's OneVsRestModel holds. Its `transform` is PySpark's, which composes the transforms
/// of its `models` (`OneVsRestModel._transform`), and its `models` are the typed submodels of the
/// fit, as PySpark's `OneVsRest._fit` makes them, or the list that a constructor or an assignment
/// gives.
#[pyclass(
    subclass,
    name = "OneVsRestModel",
    module = "pyspark.ml.connect.classification"
)]
pub struct PyOneVsRestModel {
    core: object::ModelCore,
    /// The Python values of the identity params: the classifier.
    raw: Vec<(&'static str, Py<PyAny>)>,
    /// The `models` attribute, which PySpark keeps as a plain attribute: the object that the fit,
    /// the load, the copy, the constructor or an assignment gives.
    models: Mutex<Option<Py<PyAny>>>,
    /// The order of the defaults of PySpark's `_defaultParamMap` of the model: of its
    /// constructor (`MODEL_DEFAULTS`) of a fit and of `OneVsRestModel(models)`, and of the names of
    /// the params (none) of a load, as its `_resetUid` makes them.
    default_order: &'static [&'static str],
    /// The order of the set params of a load (the classifier, then the params of the metadata in
    /// its order); none of a fit, whose `_copyValues` sets them in the order of their names.
    set_order: params_api::SetOrder,
}

impl PyOneVsRestModel {
    /// The model of a fit of `model`, the core's composite of the classes, with the classifier
    /// `classifier`. As PySpark's model, it has a uid of its own.
    fn fitted(
        py: Python<'_>,
        model: Box<dyn Model>,
        fit: OneVsRestFit,
        classifier: Py<PyAny>,
    ) -> PyResult<Self> {
        let mut core =
            object::ModelCore::fitted(py, model, &fit.train, object::SummaryDataset::None, None)?;
        core.model.operator_mut().uid = params_api::random_uid(py, "OneVsRestModel")?;
        let this = Self {
            core,
            raw: vec![("classifier", classifier)],
            models: Mutex::new(None),
            default_order: MODEL_DEFAULTS,
            set_order: params_api::SetOrder::default(),
        };
        // As PySpark's classifier fits make their models, with their summaries, during the fit.
        // The model keeps no dataset of the fit but those of its core's models of the classes
        // (see `ModelCore`), which its traverse reports, as PySpark's model holds its datasets
        // through the summaries of its `models` alone.
        let models = build_submodels(py, &this, &fit)?;
        this.hold_models(models.into_any());
        Ok(this)
    }

    /// The classifier, if the param is set.
    fn classifier(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.raw
            .iter()
            .find(|(name, _)| *name == "classifier")
            .map(|(_, value)| value.clone_ref(py))
    }

    /// The `models` attribute, if one is held.
    fn models_value(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.models
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(|models| models.clone_ref(py))
    }

    /// Hold `models` as the `models` attribute.
    fn hold_models(&self, models: Py<PyAny>) {
        *self.models.lock().unwrap_or_else(PoisonError::into_inner) = Some(models);
    }
}

/// The defaults of the classifier `classifier`, which PySpark's submodels have as the classifier's
/// copy has them (see `params_api::fit_defaults`).
fn classifier_defaults(classifier: &Bound<'_, PyAny>) -> PyResult<params_api::OwnDefaults> {
    let (_, values) = object::ml_params(classifier)?;
    let mut defaults = Vec::with_capacity(values.len());
    for param in params_api::params_of(classifier)? {
        if let Some(value) = values.get_item(&param.name)? {
            defaults.push((param.name.as_str(), value.unbind()));
        }
    }
    Ok(defaults)
}

/// A generic model of a submodel of a classifier without a typed class.
fn generic_submodel(
    py: Python<'_>,
    model: Box<dyn Model>,
    binary: &DataFrame,
) -> PyResult<Py<PyAny>> {
    let session_id = binary.spark_session().session_id().to_string();
    let model = crate::ml::PyMLModel::new(py, model, session_id);
    Ok(crate::ml::object::new_py(py, model)?.into_any())
}

/// The typed submodel of the class `index`, as PySpark's `OneVsRest._fit` has it: the model of the
/// classifier's copy with the binary label of the class, of the classifier's uid, params and
/// defaults, and with the binary training set as its summary dataset.
fn submodel(
    py: Python<'_>,
    index: usize,
    sub: SubModel,
    fit: &OneVsRestFit,
    defaults: &params_api::OwnDefaults,
) -> PyResult<Py<PyAny>> {
    let Some(binary) = fit.datasets.get(index) else {
        return Err(PyValueError::new_err(format!(
            "the fit of the OneVsRest has no binary training set of the class {index}"
        )));
    };
    let label = format!("mc2b${index}");
    // PySpark's submodel has the binary label of the class as its labelCol param.
    let with_label = |mut model: Box<dyn Model>| -> Box<dyn Model> {
        let params = std::mem::take(model.params_mut()).set_param_string("labelCol", &label);
        *model.params_mut() = params;
        model
    };
    match sub {
        SubModel::LinearSVC(model) => {
            let mut typed = PyLinearSVCModel::fitted(
                py,
                with_label(Box::new(model)),
                binary,
                object::SummaryDataset::Train,
            )?;
            params_api::copy_defaults(
                py,
                params_api::clone_own_defaults(py, defaults),
                &mut typed,
            )?;
            Ok(crate::ml::object::new_py(py, typed)?.into_any())
        }
        SubModel::NaiveBayes(model) => {
            let mut typed = PyNaiveBayesModel::fitted(
                py,
                with_label(Box::new(model)),
                binary,
                object::SummaryDataset::None,
            )?;
            params_api::copy_defaults(
                py,
                params_api::clone_own_defaults(py, defaults),
                &mut typed,
            )?;
            Ok(crate::ml::object::new_py(py, typed)?.into_any())
        }
        SubModel::FMClassification(model) => {
            let mut typed = PyFMClassificationModel::fitted(
                py,
                with_label(Box::new(model)),
                binary,
                object::SummaryDataset::Train,
            )?;
            params_api::copy_defaults(
                py,
                params_api::clone_own_defaults(py, defaults),
                &mut typed,
            )?;
            Ok(crate::ml::object::new_py(py, typed)?.into_any())
        }
        SubModel::MultilayerPerceptronClassification(model) => {
            let mut typed = PyMultilayerPerceptronClassificationModel::fitted(
                py,
                with_label(Box::new(model)),
                binary,
                object::SummaryDataset::Train,
            )?;
            params_api::copy_defaults(
                py,
                params_api::clone_own_defaults(py, defaults),
                &mut typed,
            )?;
            Ok(crate::ml::object::new_py(py, typed)?.into_any())
        }
        SubModel::LogisticRegression(model) => {
            let mut typed = PyLogisticRegressionModel::fitted(
                py,
                with_label(Box::new(model)),
                binary,
                object::SummaryDataset::Train,
            )?;
            params_api::copy_defaults(
                py,
                params_api::clone_own_defaults(py, defaults),
                &mut typed,
            )?;
            Ok(crate::ml::object::new_py(py, typed)?.into_any())
        }
        SubModel::DecisionTreeClassification(model) => {
            let mut typed = PyDecisionTreeClassificationModel::fitted(
                py,
                with_label(Box::new(model)),
                binary,
                object::SummaryDataset::None,
            )?;
            params_api::copy_defaults(
                py,
                params_api::clone_own_defaults(py, defaults),
                &mut typed,
            )?;
            Ok(crate::ml::object::new_py(py, typed)?.into_any())
        }
        SubModel::RandomForestClassification(model) => {
            let mut typed = PyRandomForestClassificationModel::fitted(
                py,
                with_label(Box::new(model)),
                binary,
                object::SummaryDataset::Train,
            )?;
            params_api::copy_defaults(
                py,
                params_api::clone_own_defaults(py, defaults),
                &mut typed,
            )?;
            Ok(crate::ml::object::new_py(py, typed)?.into_any())
        }
        SubModel::GBTClassification(model) => {
            let mut typed = PyGBTClassificationModel::fitted(
                py,
                with_label(Box::new(model)),
                binary,
                object::SummaryDataset::None,
            )?;
            params_api::copy_defaults(
                py,
                params_api::clone_own_defaults(py, defaults),
                &mut typed,
            )?;
            Ok(crate::ml::object::new_py(py, typed)?.into_any())
        }
        SubModel::Other(model) => generic_submodel(py, with_label(model), binary),
    }
}

/// The submodels of the model `this` of the fit `fit`, typed as PySpark's classifier fits make
/// them, of the composite's submodels, in the order of the classes. They are made by the fit, with
/// the summaries that the classes' fits make.
fn build_submodels(
    py: Python<'_>,
    this: &PyOneVsRestModel,
    fit: &OneVsRestFit,
) -> PyResult<Py<PyList>> {
    let Some(composite) = this.core.model.downcast_ref::<CoreOneVsRestModel>() else {
        return Err(PyValueError::new_err(
            "the model of a OneVsRestModel is not a composite of its classes",
        ));
    };
    let defaults = match this.classifier(py) {
        Some(classifier) => classifier_defaults(classifier.bind(py))?,
        None => Vec::new(),
    };
    let list = PyList::empty(py);
    for (index, sub) in composite.models().into_iter().enumerate() {
        list.append(submodel(py, index, sub, fit, &defaults)?)?;
    }
    Ok(list.unbind())
}

/// The `models` of `slf`, the object that the fit, the load, the copy, the constructor or an
/// assignment gave it.
fn submodels(slf: &Bound<'_, PyOneVsRestModel>) -> PyResult<Py<PyAny>> {
    let this = slf.try_borrow()?;
    match this.models_value(slf.py()) {
        Some(models) => Ok(models),
        None => Err(PyValueError::new_err(
            "the models of a OneVsRestModel are not held",
        )),
    }
}

impl params_api::ParamsHolder for PyOneVsRestModel {
    fn set_value(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        if let Some((_, value)) = self.raw.iter().find(|(n, _)| *n == name) {
            return Ok(Some(value.clone_ref(py)));
        }
        params_api::literal_value(py, self.core.model.params(), name)
    }

    fn put(&mut self, py: Python<'_>, name: &'static str, value: Converted) -> PyResult<()> {
        self.raw.retain(|(n, _)| *n != name);
        let params = self.core.model.params().clone();
        *self.core.model.params_mut() = match value {
            Converted::Raw(value) => {
                self.raw.push((name, value));
                params.clear_param(name)
            }
            value => object::put_model_param(py, params, name, value)?,
        };
        self.set_order.put(name);
        Ok(())
    }

    fn own_default(&self, py: Python<'_>, name: &str) -> Option<Py<PyAny>> {
        params_api::own_default_of(py, &self.core.own_defaults, name)
    }

    fn put_own_default(&mut self, name: &'static str, value: Py<PyAny>) -> bool {
        params_api::put_own_default_in(&mut self.core.own_defaults, name, value);
        true
    }

    fn unset(&mut self, name: &'static str) -> PyResult<()> {
        self.raw.retain(|(n, _)| *n != name);
        let params = self.core.model.params().clone().clear_param(name);
        *self.core.model.params_mut() = params;
        self.set_order.unset(name);
        Ok(())
    }

    /// The defaults in the order of the constructor (of a fit and of `OneVsRestModel(models)`) or
    /// of the names (of a load), and the set params in the order of their setting.
    fn map_order(&self) -> Option<(Vec<&'static str>, Vec<&'static str>)> {
        Some((self.default_order.to_vec(), self.set_order.names()))
    }
}

impl params_api::NativeInstance for PyOneVsRestModel {
    fn state_attributes(&self) -> &'static [&'static str] {
        &["models"]
    }

    fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
        let raw = self
            .raw
            .iter()
            .map(|(name, value)| (*name, value.clone_ref(py)))
            .collect();
        crate::ml::object::new_py(
            py,
            Self {
                core: self.core.duplicate(py),
                raw,
                models: Mutex::new(self.models_value(py)),
                default_order: self.default_order,
                set_order: self.set_order.clone(),
            },
        )
    }

    fn uid(&self) -> String {
        self.core.uid()
    }

    fn set_uid(&mut self, uid: &str) {
        self.core.model.operator_mut().uid = uid.to_string();
    }
}

native_pymethods! {
    PyOneVsRestModel;
    persistence: python;
    params: [
        "classifier" => ("getClassifier", get_classifier, param_classifier),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "rawPredictionCol" => (
            "getRawPredictionCol",
            get_raw_prediction_col,
            param_raw_prediction_col
        ),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];

    /// The `models` attribute, as PySpark's: the typed models of the classifier, each of the uid of
    /// the classifier, or the object that was assigned to it.
    #[getter]
    fn models(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        submodels(slf)
    }

    #[setter]
    fn set_models(slf: &Bound<'_, Self>, value: Py<PyAny>) -> PyResult<()> {
        slf.try_borrow()?.hold_models(value);
        Ok(())
    }

    /// Visit the Python objects that the model holds, of Python's garbage collector, as PySpark's
    /// model holds its attributes and its param maps: those of its core (see
    /// `ModelCore::traverse`, of the binary training sets of the core's models of the classes), its
    /// classifier and its `models`.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        if !self.core.gc_ready.get() {
            return Ok(());
        }
        self.core.traverse(&visit)?;
        params_api::visit_values(&self.raw, &visit)?;
        if let Ok(models) = self.models.try_lock() {
            if let Some(models) = models.as_ref() {
                visit.call(models)?;
            }
        }
        Ok(())
    }

    /// Break a reference cycle that the garbage collector found unreachable: the model drops the
    /// Python objects that `__traverse__` reported.
    fn __clear__(&mut self) {
        if !self.core.gc_ready.get() {
            return;
        }
        self.core.clear();
        self.raw.clear();
        if let Ok(models) = self.models.get_mut() {
            *models = None;
        }
    }

    /// A model of the given `models`, as PySpark's `OneVsRestModel(models)`: of a new uid and no
    /// set params, with the defaults of the class, and of no classifier. The uid is of the class
    /// of the object, as `Identifiable._randomUID` names it (`MyOneVsRestModel_...` of a Python
    /// subclass).
    #[new]
    #[classmethod]
    #[pyo3(signature = (models=None))]
    fn new(cls: &Bound<'_, pyo3::types::PyType>, models: Option<Py<PyAny>>) -> PyResult<Self> {
        let models = models.unwrap_or_else(|| cls.py().None());
        let core = object::ModelCore::unbound_named(
            cls.py(),
            "org.apache.spark.ml.classification.OneVsRestModel",
            "OneVsRestModel",
            &cls.name()?.to_string(),
        )?;
        Ok(Self {
            core,
            raw: Vec::new(),
            models: Mutex::new(Some(models)),
            default_order: MODEL_DEFAULTS,
            set_order: params_api::SetOrder::default(),
        })
    }

    /// A copy of the same uid and params, with `extra`, as `OneVsRestModel.copy`: `Params.copy`,
    /// whose `models` are copies of the models, each with `extra`
    /// (`[model.copy(extra) for model in self.models]`).
    #[pyo3(name = "copy", signature = (extra=None))]
    fn __params_copy<'py>(
        slf: &Bound<'py, Self>,
        extra: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        let py = slf.py();
        let extra = crate::ml::pipeline_api::extra_or_empty(py, extra);
        let that = params_api::copy(slf, Some(&extra))?;
        let models = PyList::empty(py);
        for model in submodels(slf)?.bind(py).try_iter()? {
            models.append(model?.call_method1("copy", (&extra,))?)?;
        }
        that.try_borrow()?.hold_models(models.into_any().unbind());
        Ok(that)
    }

    /// The writer of the model, as `OneVsRestModel.write` over Spark Connect (`RemoteMLWriter`,
    /// which saves it as `OneVsRestModelWriter` does).
    fn write(slf: &Bound<'_, Self>) -> PyResult<Py<object::PyMLWriter>> {
        object::PyMLWriter::new(object::WriteTarget::Python(save_one_vs_rest_model))
            .object_of(slf.as_any())
    }

    /// Save to `path`, as `MLWritable.save`: `self.write().save(path)`.
    fn save(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.call_method0("write")?.call_method1("save", (path,))?;
        Ok(())
    }

    /// The reader of the class, as `OneVsRestModel.read` over Spark Connect (`RemoteMLReader`,
    /// which loads it as `OneVsRestModelReader` does).
    #[classmethod]
    fn read(cls: &Bound<'_, pyo3::types::PyType>) -> PyResult<Py<object::PyMLReader>> {
        let reader = object::PyMLReader::python(load_one_vs_rest_model);
        reader.object_of(cls.as_any())
    }

    /// Load from `path`, as `MLReadable.load`: `cls.read().load(path)`.
    #[classmethod]
    fn load(
        cls: &Bound<'_, pyo3::types::PyType>,
        path: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        Ok(cls.call_method0("read")?.call_method1("load", (path,))?.unbind())
    }

    #[pyo3(name = "setFeaturesCol")]
    fn set_features_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        params_api::set_by_name(&slf, "featuresCol", value)?;
        Ok(slf)
    }

    #[pyo3(name = "setPredictionCol")]
    fn set_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        params_api::set_by_name(&slf, "predictionCol", value)?;
        Ok(slf)
    }

    #[pyo3(name = "setRawPredictionCol")]
    fn set_raw_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        params_api::set_by_name(&slf, "rawPredictionCol", value)?;
        Ok(slf)
    }
}

/// Register the typed classes of the family.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyOneVsRest>(m)?;
    crate::ml::object::register_class::<PyOneVsRestModel>(m)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Persistence, as `OneVsRestWriter`, `OneVsRestModelWriter` and their readers of PySpark (the
// Python format of `_OneVsRestSharedReadWrite`, which the core writes and reads too).
// ---------------------------------------------------------------------------------------------

/// The classes of the metadata, PySpark's, of which PySpark loads what this saves.
const ONE_VS_REST_CLASS: &str = "pyspark.ml.classification.OneVsRest";
const ONE_VS_REST_MODEL_CLASS: &str = "pyspark.ml.classification.OneVsRestModel";

/// The params of a OneVsRestModel that have a default, in the order in which PySpark's constructor
/// of the model sets them in its `_defaultParamMap` (see the core's `MODEL_DEFAULTS`).
const MODEL_DEFAULTS: &[&str] = &[
    "predictionCol",
    "featuresCol",
    "labelCol",
    "rawPredictionCol",
];

/// The `paramMap` and the `defaultParamMap` of the metadata of a OneVsRest or its model
/// `instance`, as `DefaultParamsWriter` makes them of PySpark's maps of it, in their order: of
/// `extractParamMap()` (the defaults, of their set values, then the other set params) but the
/// classifier, which its own writer saves (`extractJsonParams`), and of `_defaultParamMap`. So a
/// OneVsRest of its constructor writes its params in the order of the constructor's defaults, and
/// one of a load or a copy in the order of their names.
fn param_maps<'py>(
    instance: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let py = instance.py();
    let param_map = PyDict::new(py);
    for (param, value) in instance
        .call_method0("extractParamMap")?
        .cast_into::<PyDict>()?
        .iter()
    {
        let name = param.getattr("name")?;
        if name.extract::<String>()? != "classifier" {
            param_map.set_item(name, value)?;
        }
    }
    let default_map = PyDict::new(py);
    for (param, value) in instance
        .getattr("_defaultParamMap")?
        .cast_into::<PyDict>()?
        .iter()
    {
        default_map.set_item(param.getattr("name")?, value)?;
    }
    Ok((param_map, default_map))
}

/// `json.dumps(value, separators=(",", ":"))`, as `DefaultParamsWriter` writes the metadata.
fn dumps_compact(value: &Bound<'_, PyAny>) -> PyResult<String> {
    let py = value.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("separators", (",", ":"))?;
    py.import("json")?
        .getattr("dumps")?
        .call((value,), Some(&kwargs))?
        .extract()
}

/// The check of the elements of a OneVsRest that its write saves, as `validateParams`: its
/// classifier, and of a model its models, must write.
fn validate_one_vs_rest(instance: &Bound<'_, PyAny>, models: bool) -> PyResult<()> {
    let mut elems = vec![instance.call_method0("getClassifier")?];
    if models {
        for model in instance.getattr("models")?.try_iter()? {
            elems.push(model?);
        }
    }
    for elem in elems {
        if !writable(&elem)? {
            return Err(PyValueError::new_err(format!(
                "OneVsRest write will fail because it contains {} which is not writable.",
                elem.getattr("uid")?.str()?
            )));
        }
    }
    Ok(())
}

/// `obj.write().session(spark).save(path)`, as `MLWritable.save` of the session `spark`.
fn save_at(obj: &Bound<'_, PyAny>, spark: &Bound<'_, PyAny>, path: String) -> PyResult<()> {
    obj.call_method0("write")?
        .call_method1("session", (spark,))?
        .call_method1("save", (path,))?;
    Ok(())
}

/// Save the metadata `metadata` to `path`, as `saveMetadata` does.
fn save_metadata_at(
    py: Python<'_>,
    session: &SparkSession,
    path: &str,
    class: &str,
    uid: &str,
    param_map: String,
    default_map: String,
    num_classes: Option<usize>,
) -> PyResult<()> {
    // Of strings.
    crate::interrupt::interruptible_without_parts(py, session, || {
        let version = session.version()?;
        let mut metadata = Metadata::new(class, uid, &version, param_map, default_map);
        if let Some(num_classes) = num_classes {
            metadata
                .extra
                .push(("numClasses".to_string(), num_classes.to_string()));
        }
        save_metadata(session, path, &metadata.to_json()).map_err(Box::new)
    })
}

/// Save the OneVsRest `instance` to `path`, as `OneVsRestWriter.saveImpl`: its metadata, and its
/// classifier at `classifier`.
fn save_one_vs_rest(
    instance: &Bound<'_, PyAny>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
    _options: &Bound<'_, PyAny>,
) -> PyResult<()> {
    validate_one_vs_rest(instance, false)?;
    let (param_map, default_map) = param_maps(instance)?;
    let uid: String = instance.getattr("uid")?.extract()?;
    let class =
        crate::ml::pipeline_api::metadata_class::<PyOneVsRest>(instance, ONE_VS_REST_CLASS)?;
    save_metadata_at(
        instance.py(),
        session,
        path,
        &class,
        &uid,
        dumps_compact(param_map.as_any())?,
        dumps_compact(default_map.as_any())?,
        None,
    )?;
    save_at(
        &instance.call_method0("getClassifier")?,
        spark,
        join_path(path, "classifier"),
    )
}

/// Save the OneVsRestModel `instance` to `path`, as `OneVsRestModelWriter.saveImpl`: its metadata
/// with `numClasses`, its classifier at `classifier` and each model at `model_<index>`.
fn save_one_vs_rest_model(
    instance: &Bound<'_, PyAny>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
    _options: &Bound<'_, PyAny>,
) -> PyResult<()> {
    validate_one_vs_rest(instance, true)?;
    let (param_map, default_map) = param_maps(instance)?;
    let uid: String = instance.getattr("uid")?.extract()?;
    let models = instance.getattr("models")?;
    let class = crate::ml::pipeline_api::metadata_class::<PyOneVsRestModel>(
        instance,
        ONE_VS_REST_MODEL_CLASS,
    )?;
    save_metadata_at(
        instance.py(),
        session,
        path,
        &class,
        &uid,
        dumps_compact(param_map.as_any())?,
        dumps_compact(default_map.as_any())?,
        Some(models.len()?),
    )?;
    save_at(
        &instance.call_method0("getClassifier")?,
        spark,
        join_path(path, "classifier"),
    )?;
    for (index, model) in models.try_iter()?.enumerate() {
        save_at(&model?, spark, join_path(path, &format!("model_{index}")))?;
    }
    Ok(())
}

/// Apply the saved values and defaults with the same conversions and metadata-version rules
/// as the standard readers. The classifier has already been loaded from its own directory.
fn set_metadata_params(target: &Bound<'_, PyAny>, metadata: &Bound<'_, PyAny>) -> PyResult<()> {
    target
        .py()
        .import("pyspark.ml.util")?
        .getattr("DefaultParamsReader")?
        .call_method1("getAndSetParams", (target, metadata, ["classifier"]))?;
    Ok(())
}

/// Load the OneVsRest at `path`, as `OneVsRestReader.load`: its classifier, its uid and params.
fn load_one_vs_rest(
    py: Python<'_>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
) -> PyResult<Py<PyAny>> {
    let metadata = load_metadata_dict(py, session, path)?;
    let classifier = load_params_instance(py, spark, session, &join_path(path, "classifier"))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("classifier", classifier)?;
    let estimator = py
        .import("pyspark.ml.classification")?
        .getattr("OneVsRest")?
        .call((), Some(&kwargs))?;
    estimator.call_method1("_resetUid", (metadata.get_item("uid")?,))?;
    set_metadata_params(&estimator, &metadata)?;
    Ok(estimator.unbind())
}

/// The core model of the loaded model `model`, of one of the native classification models that the
/// classifier of a OneVsRest makes; None of a model of another class.
fn core_submodel(model: &Bound<'_, PyAny>) -> PyResult<Option<Box<dyn Model>>> {
    macro_rules! core_of {
        ($($class:ty),* $(,)?) => {$(
            if let Ok(model) = model.cast::<$class>() {
                return Ok(Some(model.try_borrow()?.core_model()));
            }
        )*};
    }
    core_of!(
        PyLinearSVCModel,
        PyLogisticRegressionModel,
        PyDecisionTreeClassificationModel,
        PyRandomForestClassificationModel,
        PyGBTClassificationModel,
        PyNaiveBayesModel,
        PyFMClassificationModel,
        PyMultilayerPerceptronClassificationModel,
    );
    Ok(None)
}

/// Load the OneVsRestModel at `path`, as `OneVsRestModelReader.load`: its metadata, of any class
/// (PySpark's of the Python format, or the JVM's, as a classic `JavaMLWriter` writes it), its
/// classifier, its models (`numClasses` of them, each loaded of its own format), and then
/// `OneVsRestModel(subModels)._resetUid(metadata["uid"])` of the classifier and the params of the
/// metadata. Each is loaded once, as PySpark loads it: the core's composite of the classes (of
/// which a fit makes the typed models) is of the core models of the models just loaded, when they
/// are of the native classes; a model of models of another class has none, as one that
/// `OneVsRestModel(models)` constructs.
fn load_one_vs_rest_model(
    py: Python<'_>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
) -> PyResult<Py<PyAny>> {
    let metadata = load_metadata_dict(py, session, path)?;
    let classifier = load_params_instance(py, spark, session, &join_path(path, "classifier"))?;
    let num_classes: usize = metadata.get_item("numClasses")?.extract()?;
    let models = PyList::empty(py);
    for index in 0..num_classes {
        let model_path = join_path(path, &format!("model_{index}"));
        models.append(load_params_instance(py, spark, session, &model_path)?)?;
    }
    let core_models = models
        .iter()
        .map(|model| core_submodel(&model))
        .collect::<PyResult<Option<Vec<_>>>>()?;
    let core = match core_models {
        Some(core_models) => {
            let mut composite = CoreOneVsRestModel::new(session, core_models);
            if let Ok(native) = native_classifier(&classifier, false) {
                composite = composite.set_classifier(native);
            }
            let df = session.range(1).to_pyerr()?;
            object::ModelCore::fitted(
                py,
                Box::new(composite),
                &df,
                object::SummaryDataset::None,
                None,
            )?
        }
        None => object::ModelCore::unbound(
            py,
            "org.apache.spark.ml.classification.OneVsRestModel",
            "OneVsRestModel",
        )?,
    };
    // As `ovaModel.set(ovaModel.classifier, classifier)` after the `_resetUid` of the load, whose
    // defaults are of the names of the params, and before the params of the metadata.
    let model = PyOneVsRestModel {
        core,
        raw: vec![("classifier", classifier.unbind())],
        models: Mutex::new(Some(models.into_any().unbind())),
        default_order: &[],
        set_order: params_api::SetOrder::of(&["classifier"]),
    };
    let model = crate::ml::object::new_object(py, model)?;
    let uid = metadata_str(&metadata.get_item("uid")?)?;
    params_api::NativeInstance::set_uid(&mut *model.try_borrow_mut()?, &uid);
    set_metadata_params(model.as_any(), &metadata)?;
    Ok(model.into_any().unbind())
}
