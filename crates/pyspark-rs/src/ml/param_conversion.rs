// SPDX-License-Identifier: Apache-2.0
//! Convert Python ML parameter values using PySpark type converters.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyType;
use spark_connect::ml::{MlMatrix, MlVector};

/// The kind of a param: the method of PySpark's `TypeConverters` that converts its value, and
/// the literal that PySpark sends of the converted value.
#[derive(Clone, Copy)]
pub(super) enum Kind {
    /// `toInt`: an `Integer` literal when the int fits 32 bits, else a `Long`.
    Int,
    /// `toFloat`: a `Double` literal.
    Float,
    /// `toString`: a `String` literal.
    Str,
    /// `toBoolean`: a `Boolean` literal.
    Bool,
    /// `toListString`: an array literal of strings.
    StrList,
    /// `toListFloat`: an array literal of doubles.
    FloatList,
    /// `toListInt`: the array literal of `LiteralExpression._from_value` of the list, of the type
    /// of its first element (see [`int_list`]).
    IntList,
    FloatListList,
    Identity,
    Vector,
    /// `toMatrix`: the MatrixUDT struct literal of a `DenseMatrix` or a `SparseMatrix`, as the
    /// `serialize_param` of `pyspark.ml.connect.serialize` sends it (see [`MlMatrix`]).
    Matrix,
}

impl Kind {
    fn converter(self) -> &'static str {
        match self {
            Kind::Int => "toInt",
            Kind::Float => "toFloat",
            Kind::Str => "toString",
            Kind::Bool => "toBoolean",
            Kind::StrList => "toListString",
            Kind::FloatList => "toListFloat",
            Kind::IntList => "toListInt",
            Kind::Vector => "toVector",
            Kind::FloatListList => "toListListFloat",
            Kind::Identity => "identity",
            Kind::Matrix => "toMatrix",
        }
    }
}

/// `pyspark.ml.param.TypeConverters`, which converts the values of the params of PySpark.
static TYPE_CONVERTERS: pyo3::sync::PyOnceLock<Py<PyType>> = pyo3::sync::PyOnceLock::new();

/// The value of a param, as PySpark's `Params._set` converts it.
pub(super) enum Converted {
    /// None, which PySpark sends as a null literal: the server rejects a null number (a
    /// NullPointerException), and reads a null bootstrap as false.
    Null,
    Int(i64),
    /// A value that PySpark's `LiteralExpression` cannot send, of the `repr` of the converted
    /// value, which its getter returns: an int beyond a long, or a list of ints whose literal
    /// fails (see [`int_list`]). The next fit, transform or save raises the error of its literal
    /// (see [`params_api::unsendable_error`](super::params_api::unsendable_error)).
    Unsendable(String),
    Float(f64),
    Str(String),
    Bool(bool),
    StrList(Vec<String>),
    FloatList(Vec<f64>),
    /// The array literal of a list of ints (see [`int_list`]).
    IntList(spark_connect_proto::expression::Literal),
    Vector(MlVector),
    FloatListList(Vec<Vec<f64>>),
    Raw(Py<PyAny>),
    Matrix(MlMatrix),
}

/// Convert `value` of the param `name` with its `TypeConverters` method, raising PySpark's
/// TypeError of `Params._set` for a value that it cannot convert.
pub(super) fn convert(name: &str, kind: Kind, value: &Bound<'_, PyAny>) -> PyResult<Converted> {
    if value.is_none() {
        return Ok(Converted::Null);
    }
    let py = value.py();
    let converters = TYPE_CONVERTERS.import(py, "pyspark.ml.param", "TypeConverters")?;
    let converted = converters
        .call_method1(kind.converter(), (value,))
        .map_err(|error| {
            if error.is_instance_of::<PyTypeError>(py) {
                PyTypeError::new_err(format!(
                    "Invalid param value given for param \"{name}\". {}",
                    error.value(py)
                ))
            } else {
                error
            }
        })?;
    Ok(match kind {
        Kind::Int => match converted.extract::<i64>() {
            Ok(value) => Converted::Int(value),
            Err(_) => Converted::Unsendable(converted.repr()?.to_string()),
        },
        Kind::Float => Converted::Float(converted.extract()?),
        Kind::Str => Converted::Str(converted.extract()?),
        Kind::Bool => Converted::Bool(converted.extract()?),
        Kind::StrList => Converted::StrList(converted.extract()?),
        Kind::FloatList => Converted::FloatList(converted.extract()?),
        Kind::IntList => int_list(&converted)?,
        Kind::FloatListList => Converted::FloatListList(converted.extract()?),
        Kind::Identity => Converted::Raw(converted.unbind()),
        Kind::Vector => {
            let linalg = py.import("pyspark.ml.linalg")?;
            let values = converted
                .getattr("values")?
                .call_method0("tolist")?
                .extract()?;
            if converted.is_instance(&linalg.getattr("SparseVector")?)? {
                Converted::Vector(MlVector::Sparse {
                    size: converted.getattr("size")?.extract()?,
                    indices: converted
                        .getattr("indices")?
                        .call_method0("tolist")?
                        .extract()?,
                    values,
                })
            } else {
                Converted::Vector(MlVector::Dense(values))
            }
        }
        Kind::Matrix => {
            let linalg = py.import("pyspark.ml.linalg")?;
            let num_rows = converted.getattr("numRows")?.extract()?;
            let num_cols = converted.getattr("numCols")?.extract()?;
            let values = converted
                .getattr("values")?
                .call_method0("tolist")?
                .extract()?;
            let is_transposed = converted.getattr("isTransposed")?.extract()?;
            let array = |name| -> PyResult<Vec<i32>> {
                converted.getattr(name)?.call_method0("tolist")?.extract()
            };
            if converted.is_instance(&linalg.getattr("SparseMatrix")?)? {
                Converted::Matrix(MlMatrix::Sparse {
                    num_rows,
                    num_cols,
                    col_ptrs: array("colPtrs")?,
                    row_indices: array("rowIndices")?,
                    values,
                    is_transposed,
                })
            } else {
                Converted::Matrix(MlMatrix::Dense {
                    num_rows,
                    num_cols,
                    values,
                    is_transposed,
                })
            }
        }
    })
}

/// The value of a `toListInt` param of the list `converted` that its converter returned, as
/// PySpark's serialization of the params sends it (`serialize_param`): the literal of
/// `LiteralExpression._from_value` of the list, as the values of the ML fetches are built
/// (`functions::to_value_column`). Its type is the type of its first element (`_infer_type`), an
/// integer, else a long, and each element is a `LiteralExpression` of that type. A list of which
/// it fails is unsendable, of the error of the literal at the next fit, transform or save: an
/// element out of the range of the first's type fails its `assert` (a bare `AssertionError`), a
/// first element beyond a long is `VALUE_NOT_BETWEEN`, and an empty list
/// `CANNOT_INFER_ARRAY_ELEMENT_TYPE`.
fn int_list(converted: &Bound<'_, PyAny>) -> PyResult<Converted> {
    let literal = crate::functions::to_value_column(converted)
        .ok()
        .and_then(|column| match column.expression().node() {
            spark_connect::expression::ExpressionNode::Literal(literal) => {
                Some(literal.to_literal_proto())
            }
            _ => None,
        });
    Ok(match literal {
        Some(literal) => Converted::IntList(literal),
        None => Converted::Unsendable(converted.repr()?.to_string()),
    })
}
