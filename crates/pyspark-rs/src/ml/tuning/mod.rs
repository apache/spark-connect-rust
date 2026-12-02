// SPDX-License-Identifier: Apache-2.0
//! PySpark's validators of `pyspark.ml.tuning`, natively, as PySpark 4.3.0 has them over Spark
//! Connect: `CrossValidator`, `TrainValidationSplit` and their models, of any estimator and
//! evaluator (a native class, PySpark's own or the user's).
//! - **Fit:** `_fit`, on the client: the splits of the core ([`k_fold`], [`train_validation_split`](fn@train_validation_split)),
//!   cached as `_cache_spark_dataset` caches them; the fits and metrics of PySpark's
//!   `_parallelFitTasks` (the estimator's `fitMultiple`) in a pool of `parallelism` threads; the
//!   sub-models of `collectSubModels`; PySpark's numpy metrics; and the fit of the best param map
//!   on the whole dataset, whose model gets the params of the validator (`_copyValues`).
//! - **Copy:** PySpark's `copy` of each.
//! - **Persistence:** the writers and readers of `_ValidatorSharedReadWrite`, in PySpark's Python
//!   format, so that each of PySpark and this client loads what the other saves.
//!
//! Their params are PySpark's Python values, in the orders of PySpark's `_paramMap` and
//! `_defaultParamMap` ([`ParamValues`]), as their metadata writes them.
use super::params_api::extra_or_empty;
use super::persistence::{
    load_metadata_dict, load_params_instance, metadata_class, metadata_str, writable,
};
use super::*;
use spark_connect::ml::{join_path, k_fold, save_metadata, train_validation_split, Metadata};
use spark_connect::SparkSession;
use spark_connect_core::error::{SparkError, SparkErrorKind};

use fit::{
    best_index, parallel_fits, py_dataframe, split_dataframe, split_result, split_seed,
    thread_pool, with_cached,
};

/// PySpark's error of a save of the sub-models of a model of none.
const NO_SUB_MODELS: &str =
    "When persisting tuning models, you can only set persistSubModels to true \
                             if the tuning was done with collectSubModels set to true. To save the \
                             sub-models, try rerunning fitting with collectSubModels set to true.";

/// The params of a validator, as PySpark's `_paramMap` and `_defaultParamMap` of a Python class
/// hold them: the set values, as their converters converted them, in the order of their first
/// setting; the defaults that the object holds itself (of `_copyValues` or of a load); and the
/// order of its defaults, which is the order in which the constructor of the class sets them, or
/// the order of their names (`_resetUid` and the `_copyValues` of `Params.copy` rebuild the maps
/// of `params`, which is of the names).
struct ParamValues {
    set: Vec<(&'static str, Py<PyAny>)>,
    own_defaults: params_api::OwnDefaults,
    sorted_defaults: bool,
    /// Whether the value of the validator is written, which its `__traverse__` checks first (see
    /// `crate::gc::GcReady`).
    gc_ready: crate::gc::GcReady,
}

impl ParamValues {
    fn new() -> Self {
        Self {
            set: Vec::new(),
            own_defaults: Vec::new(),
            sorted_defaults: false,
            gc_ready: crate::gc::GcReady::new(),
        }
    }

    fn get(&self, py: Python<'_>, name: &str) -> Option<Py<PyAny>> {
        self.set
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, value)| value.clone_ref(py))
    }

    /// Set `name` to `value`, as a dict sets a key: in its place, if it has it.
    fn put(&mut self, name: &'static str, value: Py<PyAny>) {
        match self.set.iter_mut().find(|(n, _)| *n == name) {
            Some((_, old)) => *old = value,
            None => self.set.push((name, value)),
        }
    }

    fn unset(&mut self, name: &str) {
        self.set.retain(|(n, _)| *n != name);
    }

    /// Put the maps in the order of the names of the params, as `_resetUid` and `Params.copy` do.
    fn sort(&mut self) {
        self.set.sort_by_key(|(name, _)| *name);
        self.sorted_defaults = true;
    }

    fn clone_ref(&self, py: Python<'_>) -> Self {
        Self {
            set: self
                .set
                .iter()
                .map(|(name, value)| (*name, value.clone_ref(py)))
                .collect(),
            own_defaults: params_api::clone_own_defaults(py, &self.own_defaults),
            sorted_defaults: self.sorted_defaults,
            gc_ready: crate::gc::GcReady::new(),
        }
    }

    /// The names of the defaults of a class whose constructor sets them in the order `defaults`,
    /// in the order of `_defaultParamMap`.
    fn default_names(&self, defaults: &[&'static str]) -> Vec<&'static str> {
        let mut names = defaults.to_vec();
        if self.sorted_defaults {
            names.sort_unstable();
        }
        names
    }
}

/// The Python value of a converted value, as the converter returned it, which PySpark's
/// `_paramMap` holds.
fn converted_to_py(py: Python<'_>, value: Converted) -> PyResult<Py<PyAny>> {
    Ok(match value {
        Converted::Null => py.None(),
        Converted::Int(value) => value.into_py_any(py)?,
        // A value that PySpark cannot send, of the `repr` of the converted value.
        Converted::Unsendable(text) => py
            .import("ast")?
            .getattr("literal_eval")?
            .call1((text,))?
            .unbind(),
        Converted::Float(value) => value.into_py_any(py)?,
        Converted::Str(value) => value.into_py_any(py)?,
        Converted::Bool(value) => value.into_py_any(py)?,
        Converted::StrList(value) => value.into_py_any(py)?,
        Converted::FloatList(value) => value.into_py_any(py)?,
        Converted::IntList(literal) => {
            let value = spark_connect::ml::MlValue::from_literal(&literal).to_pyerr()?;
            object::ml_value_to_py(py, &value)?
        }
        Converted::FloatListList(value) => value.into_py_any(py)?,
        Converted::Raw(value) => value,
        Converted::Vector(_) | Converted::Matrix(_) => {
            return Err(PyTypeError::new_err(
                "a validator has no param of a vector or a matrix",
            ))
        }
    })
}

/// What the code of the four classes shares: their params, and the order in which the
/// constructor of each sets its defaults.
trait Validator: params_api::ParamsHolder + params_api::NativeInstance {
    /// The names of the defaults, in the order in which the constructor sets them (the MRO of
    /// PySpark's class: `HasCollectSubModels`, `HasParallelism`, `HasSeed`, then the class's).
    const DEFAULTS: &'static [&'static str];
    /// The name of the class of the metadata of a save.
    const METADATA_CLASS: &'static str;
    fn values(&self) -> &ParamValues;
    fn values_mut(&mut self) -> &mut ParamValues;
}

/// Implement the parameter map, UID and metadata shared by the tuning classes.
macro_rules! validator {
    ($ty:ty, $class:expr, [$($default:literal),*]) => {
        impl params_api::ParamsHolder for $ty {
            fn set_value(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
                Ok(self.values.get(py, name))
            }

            fn put(&mut self, py: Python<'_>, name: &'static str, value: Converted) -> PyResult<()> {
                let value = converted_to_py(py, value)?;
                self.values.put(name, value);
                Ok(())
            }

            fn own_default(&self, py: Python<'_>, name: &str) -> Option<Py<PyAny>> {
                params_api::own_default_of(py, &self.values.own_defaults, name)
            }

            fn put_own_default(&mut self, name: &'static str, value: Py<PyAny>) -> bool {
                params_api::put_own_default_in(&mut self.values.own_defaults, name, value);
                true
            }

            fn unset(&mut self, name: &'static str) -> PyResult<()> {
                self.values.unset(name);
                Ok(())
            }

            /// The maps in the order of PySpark's: the defaults in the order in which the
            /// constructor sets them (or of their names, of a load or a copy), and the set params
            /// in the order of their first setting.
            fn map_order(&self) -> Option<(Vec<&'static str>, Vec<&'static str>)> {
                let defaults = self.values.default_names(<Self as Validator>::DEFAULTS);
                let set = self.values.set.iter().map(|(name, _)| *name).collect();
                Some((defaults, set))
            }
        }

        impl params_api::NativeInstance for $ty {
            fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
                crate::ml::object::new_py(
                    py,
                    Self {
                        uid: self.uid.clone(),
                        values: self.values.clone_ref(py),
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

        impl $ty {
            /// Visit Python objects held in the native parameter maps.
            fn gc_traverse(&self, visit: &pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
                if !self.values.gc_ready.get() {
                    return Ok(());
                }
                params_api::visit_values(&self.values.set, visit)?;
                params_api::visit_values(&self.values.own_defaults, visit)
            }

            /// Release the native parameter values in an unreachable cycle.
            fn gc_clear(&mut self) {
                if !self.values.gc_ready.get() {
                    return;
                }
                self.values.set.clear();
                self.values.own_defaults.clear();
            }
        }

        impl Validator for $ty {
            const DEFAULTS: &'static [&'static str] = &[$($default),*];
            const METADATA_CLASS: &'static str = $class;

            fn values(&self) -> &ParamValues {
                &self.values
            }

            fn values_mut(&mut self) -> &mut ParamValues {
                &mut self.values
            }
        }
    };
}

mod cross_validator;
mod fit;
mod persistence;
mod train_validation_split;

/// `value or []`, of which PySpark's models keep their metrics.
fn or_empty_list(py: Python<'_>, value: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
    match value {
        Some(value) if value.is_truthy()? => Ok(value.clone().unbind()),
        _ => Ok(PyList::empty(py).into_any().unbind()),
    }
}

/// A validator of the uid of the class `class` and of the params `given` of its constructor
/// (`_set(**kwargs)`), as PySpark's `__init__`.
fn of_init_params<'py>(
    py: Python<'py>,
    class: &str,
    params: &[(&'static str, Kind)],
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<(String, ParamValues)> {
    let uid = params_api::random_uid(py, class)?;
    let mut values = ParamValues::new();
    for (name, kind, value) in bind_params("__init__", class, &[], params, args, kwargs)? {
        values.put(name, converted_to_py(py, convert(name, kind, &value)?)?);
    }
    Ok((uid, values))
}

/// Set the params `given` to `setParams` of `slf`, as `_set(**kwargs)`.
fn set_params_of<'py, T: Validator>(
    slf: Bound<'py, T>,
    class: &str,
    params: &[(&'static str, Kind)],
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, T>> {
    for (name, _, value) in bind_params("setParams", class, &[], params, args, kwargs)? {
        params_api::set_by_name(&slf, name, &value)?;
    }
    Ok(slf)
}

/// `self._set(name=value)` of a setter.
fn set_one<'py, T: Validator>(
    slf: Bound<'py, T>,
    name: &str,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, T>> {
    params_api::set_by_name(&slf, name, value)?;
    Ok(slf)
}

/// A copy of the estimator `slf`, as `CrossValidator.copy` and `TrainValidationSplit.copy`:
/// `Params.copy` (of the same uid, of the params of `slf` and of `extra`), with a copy of its
/// estimator and of its evaluator, if set, of `extra` (its param maps stay the same).
fn copy_validator<'py, T: Validator>(
    slf: &Bound<'py, T>,
    extra: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, T>> {
    let py = slf.py();
    let extra = extra_or_empty(py, extra);
    let that = params_api::copy(slf, Some(&extra))?;
    that.try_borrow_mut()?.values_mut().sort();
    for (name, setter) in [("estimator", "setEstimator"), ("evaluator", "setEvaluator")] {
        let value = slf.try_borrow()?.values().get(py, name);
        if let Some(value) = value {
            let copy = value.bind(py).call_method1("copy", (&extra,))?;
            that.as_any().call_method1(setter, (copy,))?;
        }
    }
    Ok(that)
}

/// `from._copyValues(to, extra)`, as PySpark's `Params._copyValues` of a validator `from` and a
/// new object `to` (its model, or a copy of its model): each default of `from` of a param that
/// `to` has is the default of `to`, and each set value of `from` (or the value of `extra`, a param
/// map of `from`) of a param that `to` has is set in `to`, in the order of the names of the params
/// of `from`.
fn copy_values<F: Validator, T: Validator>(
    from: &Bound<'_, F>,
    to: &Bound<'_, T>,
    extra: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let py = from.py();
    let extras = match extra {
        Some(extra) if !extra.is_none() => params_api::extra_values(from.as_any(), extra)?,
        _ => Vec::new(),
    };
    let mut names: Vec<&'static str> = F::DEFAULTS
        .iter()
        .copied()
        .chain(["estimator", "estimatorParamMaps", "evaluator"])
        .collect();
    names.sort_unstable();
    names.dedup();
    for name in names {
        if !to.as_any().call_method1("hasParam", (name,))?.is_truthy()? {
            continue;
        }
        if let Some(default) = params_api::default_of(from, name)? {
            to.try_borrow_mut()?.put_own_default(name, default);
        }
        let value = match extras.iter().find(|(n, _)| *n == name) {
            Some((_, value)) => Some(value.clone().unbind()),
            None => from.try_borrow()?.values().get(py, name),
        };
        if let Some(value) = value {
            params_api::set_by_name(to, name, value.bind(py))?;
        }
    }
    Ok(())
}

/// The end of a `with` of the context manager `cm` of the result of its block: `__exit__` of the
/// error of the block, if any, else of none. The context managers here (`_cache_spark_dataset`)
/// do not suppress an error.
pub(super) fn exit_context<T>(cm: &Bound<'_, PyAny>, result: PyResult<T>) -> PyResult<T> {
    let py = cm.py();
    match result {
        Ok(value) => {
            cm.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
            Ok(value)
        }
        Err(error) => {
            cm.call_method1(
                "__exit__",
                (error.get_type(py), error.value(py), error.traceback(py)),
            )?;
            Err(error)
        }
    }
}

/// The transform of `dataset` by the best model of a validator's model `slf`, as
/// `Transformer.transform` (a param map transforms of a copy, which has sub-models) and the
/// `_transform` of the models.
fn transform_best<'py>(
    slf: &Bound<'py, PyAny>,
    dataset: &Bound<'py, PyAny>,
    params: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(map) = params.filter(|p| p.cast::<PyDict>().is_ok_and(|d| !d.is_empty())) {
        let copy = slf.call_method1("copy", (map,))?;
        return copy.call_method1("transform", (dataset,));
    }
    check_params(params)?;
    slf.getattr("bestModel")?
        .call_method1("transform", (dataset,))
}

/// `[model.copy() for model in models]`.
fn copied_models<'py>(models: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    let copies = PyList::empty(models.py());
    for model in models.try_iter()? {
        copies.append(model?.call_method0("copy")?)?;
    }
    Ok(copies)
}

/// `list(value)`.
fn list_of<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    value
        .py()
        .import("builtins")?
        .getattr("list")?
        .call1((value,))
}

/// Register the validators and their models.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    cross_validator::register(m)?;
    train_validation_split::register(m)
}
