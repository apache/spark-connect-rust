// SPDX-License-Identifier: Apache-2.0
//! Bind Python parameters to native ML stages and snapshot them before execution.

use super::{convert, params_api, Converted, Kind};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::pyclass::boolean_struct::False;
use pyo3::types::{PyDict, PyTuple};
use pyo3::PyClass;
use spark_connect::ml::Params;

/// A wrapper of a core ML object, whose params Python sets.
pub(super) trait Native {
    type Core: Clone;
    fn inner(&self) -> &Self::Core;
    /// The params of the core object `core`, of a copy of [`Native::inner`] that a fit, transform
    /// or evaluate sends (see `snapshot`).
    fn core_params_mut(core: &mut Self::Core) -> &mut Params;
    fn raw_params_mut(&mut self) -> Option<&mut Vec<(&'static str, Py<PyAny>)>> {
        None
    }
    /// The Python values of the params of the converter `identity`, which are kept as they are.
    fn raw_params(&self) -> Option<&[(&'static str, Py<PyAny>)]> {
        None
    }
    fn params_mut(&mut self) -> &mut Params;
    /// The params whose value PySpark cannot send: a fit, transform or evaluate raises PySpark's
    /// error of its serialization of the params, before any request.
    fn params(&self) -> &Params;
    fn unsendable(&self) -> &[&'static str];
    fn unsendable_mut(&mut self) -> &mut Vec<&'static str>;
    /// The name of the param `name` in the JVM class, where it is not the name of PySpark's.
    fn jvm_name(name: &'static str) -> &'static str {
        name
    }
    /// The defaults that the object holds itself (see [`params_api::OwnDefaults`]), of a class
    /// whose objects hold them: of one with a default of its uid (`outputCol`), which a load
    /// keeps of the uid that the object was made of.
    fn own_defaults(&self) -> Option<&params_api::OwnDefaults> {
        None
    }
    fn own_defaults_mut(&mut self) -> Option<&mut params_api::OwnDefaults> {
        None
    }
}

/// Set the param `name` of `target` to `value`.
pub(super) fn apply<T: Native>(target: &mut T, name: &'static str, value: Converted) {
    target.unsendable_mut().retain(|unsent| *unsent != name);
    if let Some(raw) = target.raw_params_mut() {
        raw.retain(|(key, _)| *key != name);
    }
    let jvm = T::jvm_name(name);
    let params = std::mem::take(target.params_mut()).clear_param(&params_api::unsendable_key(jvm));
    let params = match value {
        Converted::Null => params.set_param_null(jvm),
        Converted::Unsendable(text) => {
            target.unsendable_mut().push(name);
            // Kept under a reserved key, which no request sends: a fit, transform or evaluate
            // raises PySpark's error of the value first (see `snapshot`).
            params
                .clear_param(jvm)
                .set_param_string(&params_api::unsendable_key(jvm), &text)
        }
        Converted::Int(value) => params.set_param_int_narrow(jvm, value),
        Converted::Float(value) => params.set_param_double(jvm, value),
        Converted::Str(value) => params.set_param_string(jvm, &value),
        Converted::Bool(value) => params.set_param_bool(jvm, value),
        Converted::StrList(values) => params.set_param_string_array(jvm, values),
        Converted::FloatList(values) => params.set_param_double_array(jvm, values),
        Converted::IntList(literal) => params.set_param_literal(jvm, literal),
        Converted::Vector(value) => params.set_param_vector(jvm, value),
        Converted::FloatListList(value) => params.set_param_double_arrays(jvm, value),
        Converted::Raw(value) => {
            target
                .raw_params_mut()
                .expect("identity parameters retain their Python values")
                .push((name, value));
            params.clear_param(jvm)
        }
        Converted::Matrix(value) => params.set_param_matrix(jvm, value),
    };
    *target.params_mut() = params;
}

/// A setter: set the param `name` of `slf` to `value` and return `slf`, as PySpark's `_set`.
pub(super) fn set_param<'py, T>(
    slf: Bound<'py, T>,
    name: &'static str,
    kind: Kind,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, T>>
where
    T: Native + PyClass<Frozen = False>,
{
    // Converted before the borrow: the conversion runs Python code.
    let converted = convert(name, kind, value)?;
    apply(&mut *slf.try_borrow_mut()?, name, converted);
    Ok(slf)
}

/// Bind the arguments of a call of `method` (`__init__` or `setParams`) of `class` to the params
/// that it takes, as Python binds them: `positional` names the params taken by position, which
/// are none for a keyword-only method, so that a positional argument raises the TypeError of
/// PySpark's `@keyword_only`. `params` are the params that it takes. The values are returned
/// with their kinds, unconverted, in the order that they are set.
pub(super) fn bind_params<'py>(
    method: &str,
    class: &str,
    positional: &[&'static str],
    params: &[(&'static str, Kind)],
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Vec<(&'static str, Kind, Bound<'py, PyAny>)>> {
    if positional.is_empty() && !args.is_empty() {
        return Err(PyTypeError::new_err(format!(
            "Method {method} forces keyword arguments."
        )));
    }
    if args.len() > positional.len() {
        return Err(PyTypeError::new_err(format!(
            "{class}.{method}() takes from 1 to {} positional arguments but {} were given",
            positional.len() + 1,
            args.len() + 1
        )));
    }
    let mut given: Vec<(&'static str, Bound<'py, PyAny>)> =
        positional.iter().copied().zip(args.iter()).collect();
    if let Some(kwargs) = kwargs {
        for (key, value) in kwargs.iter() {
            let key = key.extract::<String>()?;
            let Some(&(name, _)) = params.iter().find(|(name, _)| *name == key) else {
                return Err(PyTypeError::new_err(format!(
                    "{class}.{method}() got an unexpected keyword argument '{key}'"
                )));
            };
            if given.iter().any(|(set, _)| *set == name) {
                return Err(PyTypeError::new_err(format!(
                    "{class}.{method}() got multiple values for argument '{name}'"
                )));
            }
            given.push((name, value));
        }
    }
    Ok(given
        .into_iter()
        .map(|(name, value)| {
            let kind = params
                .iter()
                .find(|(param, _)| *param == name)
                .map(|(_, kind)| *kind)
                .expect("a bound param is a param");
            (name, kind, value)
        })
        .collect())
}

/// Set the params that a constructor of `class` is given, as PySpark's `__init__` binds and
/// `_set`s them (see [`bind_params`]). `positional` names the params taken by position, and
/// `params` are the params that it takes.
pub(super) fn init_params<T: Native>(
    target: &mut T,
    class: &str,
    positional: &[&'static str],
    params: &[(&'static str, Kind)],
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    for (name, kind, value) in bind_params("__init__", class, positional, params, args, kwargs)? {
        let converted = convert(name, kind, &value)?;
        apply(target, name, converted);
    }
    Ok(())
}

/// `setParams` of `class`: as PySpark's `@keyword_only` binds it to `_set` (see [`bind_params`]),
/// it sets the params that it is given, in order, and returns `slf`. As `_set`, a value that its
/// converter rejects raises the TypeError after the params before it are set.
pub(super) fn set_params_of<'py, T>(
    slf: Bound<'py, T>,
    class: &str,
    params: &[(&'static str, Kind)],
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, T>>
where
    T: Native + PyClass<Frozen = False>,
{
    for (name, kind, value) in bind_params("setParams", class, &[], params, args, kwargs)? {
        // Converted before the borrow: the conversion runs Python code.
        let converted = convert(name, kind, &value)?;
        apply(&mut *slf.try_borrow_mut()?, name, converted);
    }
    Ok(slf)
}

/// The core object of `slf`, cloned under a short borrow, so that a setter that another
/// thread calls while a fit, transform or evaluate waits for the server does not fail, of the
/// params that PySpark's `serialize_ml_params` sends of it (see [`params_api::sent_params`]): its
/// own, the values of its params of the converter `identity`, and the params of a Python subclass
/// that its `_paramMap` holds. As PySpark's serialization of the params, it first raises the
/// error of a value that PySpark cannot send, of the first of `_paramMap`: `VALUE_NOT_BETWEEN` of
/// an int beyond a long (see [`params_api::unsendable_error`]), `CANNOT_INFER_ARRAY_ELEMENT_TYPE`
/// of a list param without elements, whose element type PySpark cannot infer, and the error of a
/// value of no literal.
pub(super) fn snapshot<T: Native + PyClass>(slf: &Bound<'_, T>) -> PyResult<T::Core> {
    let py = slf.py();
    let (mut core, unsendable, raw) = {
        let this = slf.try_borrow()?;
        let unsendable: Vec<&'static str> = this
            .unsendable()
            .iter()
            .map(|name| T::jvm_name(name))
            .collect();
        (
            this.inner().clone(),
            unsendable,
            params_api::raw_values::<T>(py, &*this),
        )
    };
    // The serialization of the params runs Python code: of the copies, after the borrow.
    let params = T::core_params_mut(&mut core);
    let map = params_api::param_map_items(slf.as_any())?;
    let sent = params_api::sent_params(slf.as_any(), params, &unsendable, &raw, map)?;
    for (name, literal) in sent {
        *params = std::mem::take(params).set_param_literal(&name, literal);
    }
    Ok(core)
}
