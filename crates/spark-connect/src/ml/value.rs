// SPDX-License-Identifier: Apache-2.0
//! Shared fetches and conversions of server-side ML member values.

use super::object::{fetch, FetchArg, MlTarget, MlValue};
use super::{MlMatrix, MlVector};
use spark_connect_core::error::{Result, SparkError};

/// The value of the member `method` of `target`, of the arguments `args`.
pub(crate) fn fetch_value(target: &MlTarget, method: &str, args: Vec<FetchArg>) -> Result<MlValue> {
    fetch(target, method, args)?.into_value()
}

pub(crate) fn unexpected(method: &str, expected: &str, value: &MlValue) -> SparkError {
    SparkError::value_msg(format!("expected {expected} of `{method}`, got {value:?}"))
}

/// An int value of `method`, as PySpark reads an `Int` literal.
pub(crate) fn as_i32(method: &str, value: MlValue) -> Result<i32> {
    match value {
        MlValue::Int(v) | MlValue::Short(v) | MlValue::Byte(v) => Ok(v),
        other => Err(unexpected(method, "an int", &other)),
    }
}

/// A double value of `method`, of a `Double` or a `Float` literal.
pub(crate) fn as_f64(method: &str, value: MlValue) -> Result<f64> {
    match value {
        MlValue::Double(v) => Ok(v),
        MlValue::Float(v) => Ok(f64::from(v)),
        other => Err(unexpected(method, "a double", &other)),
    }
}

/// A string value of `method`.
pub(crate) fn as_string(method: &str, value: MlValue) -> Result<String> {
    match value {
        MlValue::String(v) => Ok(v),
        other => Err(unexpected(method, "a string", &other)),
    }
}

/// An ML vector value of `method`.
pub(crate) fn as_vector(method: &str, value: MlValue) -> Result<MlVector> {
    match value {
        MlValue::Vector(v) => Ok(v),
        other => Err(unexpected(method, "a vector", &other)),
    }
}

/// An array of doubles of `method`, as PySpark reads a list of floats.
pub(crate) fn as_f64s(method: &str, value: MlValue) -> Result<Vec<f64>> {
    match value {
        MlValue::Array(items) => items.into_iter().map(|item| as_f64(method, item)).collect(),
        other => Err(unexpected(method, "an array of doubles", &other)),
    }
}

/// A long value of `method`, as PySpark reads a `Long` (or a narrower) literal.
pub(crate) fn as_i64(method: &str, value: MlValue) -> Result<i64> {
    value
        .as_i64()
        .ok_or_else(|| unexpected(method, "a long", &value))
}

/// An ML matrix value of `method`.
pub(crate) fn as_matrix(method: &str, value: MlValue) -> Result<MlMatrix> {
    match value {
        MlValue::Matrix(m) => Ok(m),
        other => Err(unexpected(method, "a matrix", &other)),
    }
}
