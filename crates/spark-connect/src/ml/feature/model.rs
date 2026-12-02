// SPDX-License-Identifier: Apache-2.0
//! Server-side feature model attributes, result conversion and construction.
use super::*;

pub(super) type MlResult<T> = spark_connect_core::error::Result<T>;

/// The value of the method `name`, of no arguments, of the server-side model `object`, as
/// PySpark's `_call_java(name)` fetches it.
pub(super) fn model_value(object: &MlRef, name: &str) -> MlResult<MlValue> {
    fetch(&MlTarget::object(object), name, Vec::new())?.into_value()
}

/// The DataFrame of the method `name` of the server-side model `object`, of `args`, as PySpark's
/// `try_remote_attribute_relation` reads it.
pub(super) fn model_relation(
    object: &MlRef,
    name: &str,
    args: Vec<FetchArg>,
) -> MlResult<DataFrame> {
    attribute_relation(&MlTarget::object(object), name, args)
}

fn unexpected<T>(name: &str, expected: &str, value: &MlValue) -> MlResult<T> {
    Err(SparkError::connect_msg(format!(
        "{name}: the server returned {value:?}, not {expected}"
    )))
}

pub(super) fn vector_of(name: &str, value: MlValue) -> MlResult<MlVector> {
    match value {
        MlValue::Vector(vector) => Ok(vector),
        other => unexpected(name, "a vector", &other),
    }
}

pub(super) fn matrix_of(name: &str, value: MlValue) -> MlResult<MlMatrix> {
    match value {
        MlValue::Matrix(matrix) => Ok(matrix),
        other => unexpected(name, "a matrix", &other),
    }
}

pub(super) fn array_of(name: &str, value: MlValue) -> MlResult<Vec<MlValue>> {
    match value {
        MlValue::Array(values) => Ok(values),
        other => unexpected(name, "an array", &other),
    }
}

pub(super) fn long_of(name: &str, value: &MlValue) -> MlResult<i64> {
    value
        .as_i64()
        .map_or_else(|| unexpected(name, "an integer", value), Ok)
}

pub(super) fn int_of(name: &str, value: &MlValue) -> MlResult<i32> {
    i32::try_from(long_of(name, value)?)
        .map_or_else(|_| unexpected(name, "a 32-bit integer", value), Ok)
}

pub(super) fn strings_of(name: &str, value: MlValue) -> MlResult<Vec<String>> {
    array_of(name, value)?
        .into_iter()
        .map(|value| match value {
            MlValue::String(string) => Ok(string),
            other => unexpected(name, "an array of strings", &other),
        })
        .collect()
}

pub(super) fn ints_of(name: &str, value: MlValue) -> MlResult<Vec<i32>> {
    array_of(name, value)?
        .iter()
        .map(|value| int_of(name, value))
        .collect()
}

pub(super) fn longs_of(name: &str, value: MlValue) -> MlResult<Vec<i64>> {
    array_of(name, value)?
        .iter()
        .map(|value| long_of(name, value))
        .collect()
}

pub(super) fn doubles_of(name: &str, value: MlValue) -> MlResult<Vec<f64>> {
    array_of(name, value)?
        .iter()
        .map(|value| {
            value
                .as_f64()
                .map_or_else(|| unexpected(name, "an array of doubles", value), Ok)
        })
        .collect()
}

/// The value of an array argument of strings of a helper call.
pub(super) fn string_array(values: &[String]) -> MlValue {
    MlValue::Array(values.iter().cloned().map(MlValue::String).collect())
}

/// `StringType()`, of PySpark's default collation.
pub(super) fn string_type() -> DataType {
    DataType::String {
        collation: "UTF8_BINARY".to_string(),
    }
}

/// The `ArrayType` of `element_type`, the type that PySpark gives the labels of a helper call, so
/// that an empty array has a type.
pub(super) fn array_type(element_type: DataType) -> DataType {
    DataType::Array {
        element_type: Box::new(element_type),
        contains_null: true,
    }
}

/// Ask the ML helper to construct a cached feature model with the caller's UID.
pub(super) fn create_feature_model(
    session: &SparkSession,
    method: &str,
    uid: &str,
    arg: proto::expression::Literal,
) -> MlResult<MlRef> {
    fetch(
        &MlTarget::helper(session),
        method,
        vec![
            FetchArg::Value(MlValue::String(uid.to_string())),
            FetchArg::Literal(arg),
        ],
    )?
    .into_object()
}
