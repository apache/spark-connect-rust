// SPDX-License-Identifier: Apache-2.0
//! Shared Python fit, transform and evaluation argument handling and dispatch.

use super::{object, params_api, snapshot, Native};
use crate::dataframe::PyDataFrame;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pyclass::boolean_struct::False;
use pyo3::types::{PyDict, PyList, PyTuple};
use pyo3::{IntoPyObjectExt, PyClass};
use spark_connect::ml::{Estimator, Model};
use spark_connect::DataFrame;

/// The message of the TypeError of a fit, transform or evaluate whose `params` is a param map that
/// the native classes cannot take. PySpark applies a non-empty map by copying the object with it,
/// keyed by its Param objects, and the native classes have none.
const NO_PARAM_MAP: &str = "The native ML classes take no param map: set their params with \
     the constructor or setParams instead.";

/// Whether the `params` of a fit, transform or evaluate overrides no param, as PySpark's
/// `params is None` and `not params` of a dict do: None and an empty dict do. A non-empty dict
/// raises the TypeError of [`NO_PARAM_MAP`].
fn overrides_nothing(params: &Bound<'_, PyAny>) -> PyResult<bool> {
    if params.is_none() {
        return Ok(true);
    }
    match params.cast::<PyDict>() {
        Ok(dict) if dict.is_empty() => Ok(true),
        Ok(_) => Err(PyTypeError::new_err(NO_PARAM_MAP)),
        Err(_) => Ok(false),
    }
}

/// Check the `params` of a fit, as the `Estimator.fit` of `pyspark.ml` checks it, before the fit:
/// None and an empty dict pass, a non-empty dict raises [`NO_PARAM_MAP`], and any other value
/// raises PySpark's TypeError. A list or tuple is not a param map, and [`fit_with`] fits it before
/// this check.
fn check_fit_params(params: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let Some(params) = params else {
        return Ok(());
    };
    if overrides_nothing(params)? {
        return Ok(());
    }
    Err(PyTypeError::new_err(format!(
        "Params must be either a param map or a list/tuple of param maps, but got {}.",
        params.get_type()
    )))
}

/// The result of a fit: the model of a fit of one param map, or the list of the models of a fit of
/// a list or tuple of param maps, as `Estimator.fit` of `pyspark.ml` returns them.
pub(crate) enum Fitted<M> {
    One(M),
    Many(Py<PyList>),
    /// The model of the fit of a copy of the estimator, of a param map.
    Object(Py<PyAny>),
}

impl<'py, M: IntoPyObject<'py>> IntoPyObject<'py> for Fitted<M> {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        match self {
            Fitted::One(model) => model.into_bound_py_any(py),
            Fitted::Many(models) => Ok(models.into_bound(py).into_any()),
            Fitted::Object(model) => Ok(model.into_bound(py)),
        }
    }
}

/// Fit a native estimator with the `params` of its `fit`, as `Estimator.fit` of `pyspark.ml` fits
/// it. A list or tuple of param maps fits the estimator once per map, in order, by calling its
/// `fit` with each map, so that each map gets the checks and the errors of a fit with that map
/// alone, and the models are returned as a list. Any other `params` is checked by
/// [`check_fit_params`], and then `fit` fits the estimator.
pub(crate) fn fit_with<'py, T: PyClass, M>(
    slf: &Bound<'py, T>,
    dataset: &Bound<'py, PyAny>,
    params: Option<&Bound<'py, PyAny>>,
    fit: impl FnOnce() -> PyResult<M>,
) -> PyResult<Fitted<M>> {
    if let Some(maps) = params
        .filter(|params| params.is_instance_of::<PyList>() || params.is_instance_of::<PyTuple>())
    {
        let models = PyList::empty(slf.py());
        for map in maps.try_iter()? {
            models.append(slf.as_any().call_method1("fit", (dataset, map?))?)?;
        }
        return Ok(Fitted::Many(models.unbind()));
    }
    // A param map of the Params API applies, as `Estimator.fit` applies it: the fit of a copy of
    // the estimator with it (`self.copy(params)._fit(dataset)`).
    if let Some(map) = params.filter(|p| p.cast::<PyDict>().is_ok_and(|d| !d.is_empty())) {
        if slf.as_any().hasattr("copy")? {
            let copy = slf.as_any().call_method1("copy", (map,))?;
            return Ok(Fitted::Object(
                copy.call_method1("fit", (dataset,))?.unbind(),
            ));
        }
    }
    check_fit_params(params)?;
    fit().map(Fitted::One)
}

/// PySpark's `_FitMultipleIterator` of `fitMultiple(dataset, paramMaps)`: each `next` fits the
/// copy of the estimator of the next param map, and returns its index and model, until none are
/// left (`StopIteration("No models remaining.")`). It may be shared by threads, as PySpark's.
#[pyclass(subclass, name = "_FitMultipleIterator", module = "pyspark.ml.base")]
pub struct PyFitMultipleIterator {
    fit: Py<PyAny>,
    dataset: Py<PyAny>,
    maps: Vec<Py<PyAny>>,
    counter: std::sync::Mutex<usize>,
    /// Whether the value is written, which `__traverse__` checks first (see `crate::gc::GcReady`).
    gc_ready: crate::gc::GcReady,
}

impl object::NativeClass for PyFitMultipleIterator {}

#[pymethods]
impl PyFitMultipleIterator {
    /// Visit the Python objects that the iterator holds, of Python's garbage collector, as
    /// PySpark's holds them in the closure of its `fitSingleModel`: the `fit` of the copy of the
    /// estimator, the dataset and the param maps.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        if !self.gc_ready.get() {
            return Ok(());
        }
        visit.call(&self.fit)?;
        visit.call(&self.dataset)?;
        for map in &self.maps {
            visit.call(map)?;
        }
        Ok(())
    }

    /// Break a reference cycle that the garbage collector found unreachable: the iterator drops
    /// its param maps, and so yields no more models.
    fn __clear__(&mut self) {
        if self.gc_ready.get() {
            self.maps.clear();
        }
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<(usize, Py<PyAny>)> {
        let index = {
            let mut counter = self
                .counter
                .lock()
                .map_err(|_| PyValueError::new_err("the iterator is poisoned"))?;
            let index = *counter;
            *counter += 1;
            index
        };
        if index >= self.maps.len() {
            return Err(pyo3::exceptions::PyStopIteration::new_err(
                "No models remaining.",
            ));
        }
        let model = self
            .fit
            .bind(py)
            .call1((self.dataset.bind(py), self.maps[index].bind(py)))?;
        Ok((index, model.unbind()))
    }
}

/// `fitMultiple(dataset, paramMaps)`, as PySpark's `Estimator.fitMultiple`: the iterator of the
/// fits of a copy of the estimator, one per param map.
pub(super) fn fit_multiple<'py>(
    slf: &Bound<'py, PyAny>,
    dataset: &Bound<'py, PyAny>,
    param_maps: &Bound<'py, PyAny>,
) -> PyResult<Py<PyFitMultipleIterator>> {
    let estimator = slf.call_method0("copy")?;
    let maps = param_maps
        .try_iter()?
        .map(|m| m.map(Bound::unbind))
        .collect::<PyResult<Vec<_>>>()?;
    object::new_py(
        slf.py(),
        PyFitMultipleIterator {
            fit: estimator.getattr("fit")?.unbind(),
            dataset: dataset.clone().unbind(),
            maps,
            counter: std::sync::Mutex::new(0),
            gc_ready: crate::gc::GcReady::new(),
        },
    )
}

/// Check the `params` of a transform or an evaluate, as the `Transformer.transform` and
/// `Evaluator.evaluate` of `pyspark.ml` check them, before the call: any value that is not a param
/// map raises PySpark's TypeError.
pub(super) fn check_params(params: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let Some(params) = params else {
        return Ok(());
    };
    if overrides_nothing(params)? {
        return Ok(());
    }
    Err(PyTypeError::new_err(format!(
        "Params must be a param map but got {}.",
        params.get_type()
    )))
}

/// The dataset of `method` (`fit`, `transform` or `evaluate`), a Spark DataFrame. Of another
/// object, PySpark's `try_remote_fit`, `try_remote_transform_relation` and `try_remote_evaluate`
/// of `pyspark.ml.util` read its `sparkSession` first, so a pandas DataFrame raises pandas' own
/// AttributeError of it; then the `client` of the session (of a transform, of a session that is not
/// None, else the bare AssertionError of its `assert`), and the `_plan` of the object, so an
/// object of neither raises the AttributeError of the attribute. An object of both is the DataFrame
/// of its plan and session (`DataFrame(plan, session)`), as PySpark sends the relation of the plan
/// (`dataset._plan.plan(client)`), of the error of a plan of none.
pub(super) fn dataset_of(dataset: &Bound<'_, PyAny>, method: &str) -> PyResult<DataFrame> {
    if let Ok(df) = dataset.cast::<PyDataFrame>() {
        return Ok(crate::dataframe::Frame::of(df)?.dataframe.clone());
    }
    let py = dataset.py();
    let session = dataset.getattr(pyo3::intern!(py, "sparkSession"))?;
    if method == "transform" && session.is_none() {
        return Err(pyo3::exceptions::PyAssertionError::new_err(()));
    }
    session.getattr(pyo3::intern!(py, "client"))?;
    let plan = dataset.getattr(pyo3::intern!(py, "_plan"))?;
    let df = py.get_type::<PyDataFrame>().call1((plan, session))?;
    let df = crate::dataframe::Frame::of(df.cast::<PyDataFrame>()?)?
        .dataframe
        .clone();
    Ok(df)
}

/// Have the ML fits of `session` log the warning that the server sends with the model of a fit,
/// of a tree training that the memory control of its ML cache stopped early, as PySpark's
/// `try_remote_fit` logs it: `_logger.warning(warning_msg)` of `pyspark.ml.util`, to the logger
/// `pyspark.ml.util` at WARNING, of the server's message as it is, from the line of that call (see
/// `_native_classes._log_as`). The core calls it of every fit (see
/// `SparkSession::set_ml_fit_warning_handler`): of an estimator, the stages of a Pipeline, the
/// classes of a OneVsRest and the fits of a validator. It logs once the result of the fit has
/// arrived, before the model is made of it (before the fetch of a forest's trees), on the thread
/// of the fit, as PySpark's logs on the thread of the pool of a OneVsRest or a validator. An
/// exception of the logging (of a filter that raises) is the exception of the fit, as PySpark's.
pub(crate) fn log_fit_warnings(session: &spark_connect::SparkSession) {
    session.set_ml_fit_warning_handler(|warning| {
        Python::attach(|py| -> PyResult<()> {
            let pysparks = py.import("pyspark.ml.util")?.getattr("try_remote_fit")?;
            py.import("pyspark.ml._native_classes")?
                .call_method1("_log_as", (pysparks, "_logger", warning))?;
            Ok(())
        })
        .map_err(crate::errors::callback_error)
    });
}

/// Fit a native estimator on `dataset`, as `try_remote_fit` does, and make its typed model of the core
/// model and the training DataFrame with `model` (`PyLinearSVCModel::fitted`), which has the
/// defaults of the estimator, as `_copyValues` copies them to the model of a fit.
pub(super) fn fit_native_model<T, M>(
    slf: &Bound<'_, T>,
    dataset: &Bound<'_, PyAny>,
    model: impl FnOnce(Python<'_>, Box<dyn Model>, &DataFrame) -> PyResult<M>,
) -> PyResult<Py<M>>
where
    T: Native + PyClass<Frozen = False>,
    T::Core: Estimator,
    M: params_api::ParamsHolder + pyo3::PyTypeInfo + object::ModelObject,
{
    let py = slf.py();
    let df = dataset_of(dataset, "fit")?;
    let mut estimator = snapshot(slf)?;
    // The defaults of the estimator, which `_copyValues` gives the model of the fit.
    let defaults = params_api::fit_defaults(slf)?;
    let fitted = run_estimator_fit(slf, &mut estimator, &df)?;
    let mut model = model(py, fitted, &df)?;
    params_api::copy_defaults(py, defaults, &mut model)?;
    // The object of the model's class, as `Fitted` returns it.
    object::ModelObject::into_object(model, py)
}

/// Fit an estimator whose Python subclass can override the model factory or parameter copying.
/// The standard factory produces a typed native model. A custom factory takes ownership of the
/// fitted reference after it has successfully constructed its Python model.
pub(super) fn fit_with_model_factory<T, M>(
    slf: &Bound<'_, T>,
    dataset: &Bound<'_, PyAny>,
    params: Option<&Bound<'_, PyAny>>,
    make_model: impl FnOnce(Python<'_>, Box<dyn Model>, &DataFrame) -> PyResult<M>,
) -> PyResult<Fitted<Py<PyAny>>>
where
    T: Native + PyClass<Frozen = False>,
    T::Core: Estimator,
    M: params_api::ParamsHolder + pyo3::PyTypeInfo + object::ModelObject,
{
    fit_with(slf, dataset, params, || {
        if !has_custom_model_hooks(slf, &["_create_model", "_copyValues"])? {
            return fit_native_model(slf, dataset, make_model).map(Py::into_any);
        }
        let df = dataset_of(dataset, "fit")?;
        let trained = run_estimator_fit(slf, &mut snapshot(slf)?, &df)?;
        finish_custom_fit(slf, trained.as_ref())
    })
}

/// Pass the fitted server reference to a Python model factory, then copy its parameters.
/// PySpark keeps a returned Bucketizer's fresh UID.
pub(super) fn finish_custom_fit<T: PyClass>(
    slf: &Bound<'_, T>,
    trained: &dyn Model,
) -> PyResult<Py<PyAny>> {
    let object = trained.ml_ref().ok_or_else(|| {
        pyo3::exceptions::PyRuntimeError::new_err("The fitted model has no server reference")
    })?;
    let slf = slf.as_any();
    let reference = object::remote_model_ref(slf.py(), object.id())?;
    let model = slf.call_method1("_create_model", (reference,))?;
    object.keep();
    if !model
        .getattr("__class__")?
        .getattr("__name__")?
        .eq("Bucketizer")?
    {
        model.call_method1("_resetUid", (slf.getattr("uid")?,))?;
    }
    Ok(slf.call_method1("_copyValues", (model,))?.unbind())
}

pub(super) fn has_custom_model_hooks<T: PyClass>(
    slf: &Bound<'_, T>,
    names: &[&str],
) -> PyResult<bool> {
    let Some(class) = object::public_class::<T>(slf.py()) else {
        return Ok(false);
    };
    let slf = slf.as_any();
    if !slf.is_instance(&class)? {
        return Ok(false);
    }
    for &name in names {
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

/// Run a fit on the Rust estimator while retaining any resources used by the input plan.
fn run_estimator_fit<T: PyClass>(
    slf: &Bound<'_, T>,
    estimator: &mut dyn Estimator,
    df: &DataFrame,
) -> PyResult<Box<dyn Model>> {
    params_api::apply_python_class(slf, estimator.operator_mut())?;
    crate::interrupt::interruptible_of_values(
        slf.py(),
        &df.spark_session(),
        df.held_parts(),
        || estimator.fit(df).map_err(Box::new),
    )
}
