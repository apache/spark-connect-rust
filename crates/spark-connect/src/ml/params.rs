// SPDX-License-Identifier: Apache-2.0
//! ML parameter storage, typed accessors and protobuf conversion.

use super::{MlMatrix, MlVector};
use crate::expression::LiteralExpression;
use crate::types::DataType;
use spark_connect_core::error::{SparkError, SparkErrorKind};
use spark_connect_proto as proto;
use std::collections::HashMap;

/// The default `seed` of a class when the client sends none: Java's `String.hashCode` of the JVM
/// class name, which the server takes as `getClass.getName.hashCode`, sign-extended to `Long`.
pub(super) fn java_string_hash(class_name: &str) -> i64 {
    let mut hash: i32 = 0;
    for unit in class_name.encode_utf16() {
        hash = hash.wrapping_mul(31).wrapping_add(i32::from(unit));
    }
    i64::from(hash)
}

/// ML parameter handling: stores name -> literal value mappings.
///
/// Mirrors the structure of parameter handling in `pyspark.ml.param.Params`.
#[derive(Debug, Clone, Default)]
pub struct Params {
    /// User-supplied parameters as name -> Literal mappings
    pub(super) params: HashMap<String, proto::Expression>,
    /// The params of a value that PySpark cannot send, by name, of the error that PySpark's
    /// serialization of the params raises of it (see [`Params::sendable`]). The value stays in
    /// `params`, which its getter reads, as PySpark's `_paramMap` keeps it.
    unsendable: std::collections::BTreeMap<String, SparkError>,
}

/// The error of an `assert` of PySpark that fails, a bare `AssertionError` in PySpark (such as the
/// one of its `LiteralExpression` of a value that it does not take), of the message `message`,
/// which says what failed.
pub(super) fn assertion_error(message: String) -> SparkError {
    SparkError {
        kind: SparkErrorKind::AssertionError,
        ..SparkError::value_msg(message)
    }
}

impl Params {
    /// Create a new empty Params collection.
    pub fn new() -> Self {
        Params::default()
    }

    /// Set the param `name` to `expr`, a value that PySpark sends, in place of any value that it
    /// cannot send.
    fn put(&mut self, name: &str, expr: proto::Expression) {
        self.unsendable.remove(name);
        self.params.insert(name.to_string(), expr);
    }

    /// The params as [`Params::to_proto`] serializes them, to be sent, as PySpark's
    /// `serialize_ml_params` serializes a fit's, transform's, evaluate's or save's: the error that
    /// it raises of a param of a value that it cannot send (such as a list of ints of a
    /// [`Params::set_param_int_array`]), of the first of them by name, before any request.
    pub fn sendable(&self) -> spark_connect_core::error::Result<proto::MlParams> {
        match self.unsendable.values().next() {
            Some(error) => Err(error.clone()),
            None => Ok(self.to_proto()),
        }
    }

    /// Set a parameter to an integer value.
    pub fn set_param_int(mut self, name: &str, value: i64) -> Self {
        let mut literal = proto::Expression::default();
        let mut lit = proto::expression::Literal::default();
        lit.literal_type = Some(proto::expression::literal::LiteralType::Long(value));
        literal.expr_type = Some(proto::expression::ExprType::Literal(lit));
        self.put(name, literal);
        self
    }

    /// Set a parameter to a 32-bit integer (`Integer`) literal, as PySpark sends a Python int
    /// that fits 32 bits; for a parameter whose JVM type is `Int`, such as `maxIter`.
    pub fn set_param_int32(mut self, name: &str, value: i32) -> Self {
        let literal = proto::expression::Literal {
            literal_type: Some(proto::expression::literal::LiteralType::Integer(value)),
            ..Default::default()
        };
        self.put(
            name,
            proto::Expression {
                expr_type: Some(proto::expression::ExprType::Literal(literal)),
                ..Default::default()
            },
        );
        self
    }

    /// Set a parameter to the narrowest integer literal that holds `value`, as PySpark sends a
    /// Python int: an `Integer` literal when it fits 32 bits, else a `Long`. The server converts
    /// it to the JVM type of the parameter (`Int` or `Long`, such as `seed`), as it converts the
    /// ints of PySpark.
    pub fn set_param_int_narrow(self, name: &str, value: i64) -> Self {
        match i32::try_from(value) {
            Ok(value) => self.set_param_int32(name, value),
            Err(_) => self.set_param_int(name, value),
        }
    }

    /// Set a parameter whose JVM type is `Array[String]` (such as `inputCols`), as PySpark sends
    /// a list of strings: an array literal of `string` elements.
    pub fn set_param_string_array<I, S>(mut self, name: &str, values: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let elements = values
            .into_iter()
            .map(|v| LiteralExpression::String(v.into()))
            .collect();
        let literal = LiteralExpression::Array {
            element_type: Box::new(DataType::String {
                collation: "UTF8_BINARY".to_string(),
            }),
            elements,
        }
        .to_literal_proto();
        self.put(
            name,
            proto::Expression {
                expr_type: Some(proto::expression::ExprType::Literal(literal)),
                ..Default::default()
            },
        );
        self
    }

    /// Set a parameter to an array of 32-bit integers, as PySpark sends a list of ints that fit
    /// 32 bits: an array literal of `integer` elements.
    pub fn set_param_int32_array(self, name: &str, values: impl IntoIterator<Item = i32>) -> Self {
        self.set_param_int_array(name, values.into_iter().map(i64::from))
    }

    /// Set a parameter whose JVM type is `Array[Double]` (such as `thresholds`), as PySpark
    /// sends a list of floats: an array literal of `double` elements.
    pub fn set_param_double_array(
        mut self,
        name: &str,
        values: impl IntoIterator<Item = f64>,
    ) -> Self {
        let literal = LiteralExpression::Array {
            element_type: Box::new(DataType::Double),
            elements: values.into_iter().map(LiteralExpression::Double).collect(),
        }
        .to_literal_proto();
        self.put(
            name,
            proto::Expression {
                expr_type: Some(proto::expression::ExprType::Literal(literal)),
                ..Default::default()
            },
        );
        self
    }

    /// Set a parameter to an array of integers, as PySpark sends a list of ints: of the type of
    /// its first element, as `LiteralExpression._infer_type` types a list, so of `integer`
    /// elements when the first fits 32 bits, else of `long` ones (which the server reads as the 32
    /// bits of each, into a JVM `Array[Int]`, as it reads PySpark's). Each element is a
    /// `LiteralExpression` of that type, whose `assert` fails of an element out of its range: of
    /// a first element that fits 32 bits and another that does not, PySpark sends nothing, and
    /// neither does this. The list is kept, for its getter, and a fit, transform, evaluate or
    /// save returns the `AssertionError` (see [`Params::sendable`]). A list of no element has no
    /// type to infer, which PySpark refuses (`CANNOT_INFER_ARRAY_ELEMENT_TYPE`); it is sent as an
    /// array of `integer` elements.
    pub fn set_param_int_array(
        mut self,
        name: &str,
        values: impl IntoIterator<Item = i64>,
    ) -> Self {
        let values: Vec<i64> = values.into_iter().collect();
        // The type of the first element (`_infer_type`): an `integer` when it fits 32 bits.
        let narrow = values.first().is_none_or(|v| i32::try_from(*v).is_ok());
        let out_of_range = if narrow {
            values.iter().copied().find(|v| i32::try_from(*v).is_err())
        } else {
            None
        };
        let (element_type, elements) = match out_of_range {
            None if narrow => (
                DataType::Integer,
                values
                    .iter()
                    .map(|v| LiteralExpression::Integer(*v as i32))
                    .collect(),
            ),
            _ => (
                DataType::Long,
                values.iter().map(|v| LiteralExpression::Long(*v)).collect(),
            ),
        };
        let literal = LiteralExpression::Array {
            element_type: Box::new(element_type),
            elements,
        }
        .to_literal_proto();
        self.put(
            name,
            proto::Expression {
                expr_type: Some(proto::expression::ExprType::Literal(literal)),
                ..Default::default()
            },
        );
        if let Some(value) = out_of_range {
            let error = assertion_error(format!(
                "{name}: the element {value} of the list of ints is out of the range of an \
                 integer, the type of its first element, as PySpark's LiteralExpression asserts"
            ));
            self.unsendable.insert(name.to_string(), error);
        }
        self
    }

    /// Set a vector parameter using Spark's VectorUDT representation.
    pub fn set_param_vector(mut self, name: &str, value: impl Into<MlVector>) -> Self {
        self.put(
            name,
            proto::Expression {
                expr_type: Some(proto::expression::ExprType::Literal(
                    value.into().to_literal(),
                )),
                ..Default::default()
            },
        );
        self
    }

    /// Set a matrix parameter using Spark's MatrixUDT representation, as PySpark sends a
    /// `DenseMatrix` or a `SparseMatrix` (see [`MlMatrix`]).
    pub fn set_param_matrix(mut self, name: &str, value: impl Into<MlMatrix>) -> Self {
        self.put(
            name,
            proto::Expression {
                expr_type: Some(proto::expression::ExprType::Literal(
                    value.into().to_literal(),
                )),
                ..Default::default()
            },
        );
        self
    }

    /// Set a parameter to a double value.
    pub fn set_param_double(mut self, name: &str, value: f64) -> Self {
        let mut literal = proto::Expression::default();
        let mut lit = proto::expression::Literal::default();
        lit.literal_type = Some(proto::expression::literal::LiteralType::Double(value));
        literal.expr_type = Some(proto::expression::ExprType::Literal(lit));
        self.put(name, literal);
        self
    }

    /// Set a parameter to a string value.
    pub fn set_param_string(mut self, name: &str, value: &str) -> Self {
        let mut literal = proto::Expression::default();
        let mut lit = proto::expression::Literal::default();
        lit.literal_type = Some(proto::expression::literal::LiteralType::String(
            value.to_string(),
        ));
        literal.expr_type = Some(proto::expression::ExprType::Literal(lit));
        self.put(name, literal);
        self
    }

    /// Set a parameter to a boolean value.
    pub fn set_param_bool(mut self, name: &str, value: bool) -> Self {
        let mut literal = proto::Expression::default();
        let mut lit = proto::expression::Literal::default();
        lit.literal_type = Some(proto::expression::literal::LiteralType::Boolean(value));
        literal.expr_type = Some(proto::expression::ExprType::Literal(lit));
        self.put(name, literal);
        self
    }

    /// A copy of the params whose names `keep` keeps: the params that a stage's class has, of a
    /// fitted model (PySpark's `_copyValues` copies only those).
    pub fn retain_names(&self, keep: impl Fn(&str) -> bool) -> Self {
        Params {
            params: self
                .params
                .iter()
                .filter(|(name, _)| keep(name))
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect(),
            unsendable: self
                .unsendable
                .iter()
                .filter(|(name, _)| keep(name))
                .map(|(name, error)| (name.clone(), error.clone()))
                .collect(),
        }
    }

    /// The params of `self` with those of `other` set over them, as a copy of PySpark of a param
    /// map sets its values.
    pub fn extend_from(&mut self, other: &Params) {
        for (name, value) in &other.params {
            self.put(name, value.clone());
        }
        for (name, error) in &other.unsendable {
            self.unsendable.insert(name.clone(), error.clone());
        }
    }

    /// Remove a parameter, so that it is not sent and the server uses its default, as
    /// PySpark's `Params.clear` does.
    pub fn clear_param(mut self, name: &str) -> Self {
        self.params.remove(name);
        self.unsendable.remove(name);
        self
    }

    /// Set a parameter to a null, as PySpark sends a None value of a param it was given.
    pub fn set_param_null(mut self, name: &str) -> Self {
        let literal = proto::expression::Literal {
            literal_type: Some(proto::expression::literal::LiteralType::Null(
                DataType::Null.to_proto(),
            )),
            ..Default::default()
        };
        self.put(
            name,
            proto::Expression {
                expr_type: Some(proto::expression::ExprType::Literal(literal)),
                ..Default::default()
            },
        );
        self
    }

    /// Whether a parameter is an array without elements. PySpark cannot infer the element type
    /// of such an array, so it cannot send the params that hold one.
    pub fn has_empty_array(&self) -> bool {
        fn cannot_infer(lit: &proto::expression::Literal) -> bool {
            match &lit.literal_type {
                Some(proto::expression::literal::LiteralType::Array(array)) => {
                    array.elements.first().is_none_or(cannot_infer)
                }
                _ => false,
            }
        }
        self.params.values().any(|expr| match &expr.expr_type {
            Some(proto::expression::ExprType::Literal(lit)) => cannot_infer(lit),
            _ => false,
        })
    }

    /// Set a parameter to a literal, preserving its wire type.
    pub fn set_param_literal(mut self, name: &str, literal: proto::expression::Literal) -> Self {
        self.put(
            name,
            proto::Expression {
                expr_type: Some(proto::expression::ExprType::Literal(literal)),
                ..Default::default()
            },
        );
        self
    }

    /// Set nested double arrays, such as Bucketizer's per-column splits.
    pub fn set_param_double_arrays(
        self,
        name: &str,
        values: impl IntoIterator<Item = impl IntoIterator<Item = f64>>,
    ) -> Self {
        let literal = LiteralExpression::Array {
            element_type: Box::new(DataType::Array {
                element_type: Box::new(DataType::Double),
                contains_null: true,
            }),
            elements: values
                .into_iter()
                .map(|values| LiteralExpression::Array {
                    element_type: Box::new(DataType::Double),
                    elements: values.into_iter().map(LiteralExpression::Double).collect(),
                })
                .collect(),
        }
        .to_literal_proto();
        self.set_param_literal(name, literal)
    }

    /// Get a parameter value.
    pub fn get_param(&self, name: &str) -> Option<&proto::Expression> {
        self.params.get(name)
    }

    /// The literal value of the parameter `name`, if it is set.
    pub(super) fn literal(&self, name: &str) -> Option<&proto::expression::literal::LiteralType> {
        match &self.params.get(name)?.expr_type {
            Some(proto::expression::ExprType::Literal(literal)) => literal.literal_type.as_ref(),
            _ => None,
        }
    }

    /// The string parameter `name`, or `default` when it is not set.
    pub(super) fn string_or<'a>(&'a self, name: &str, default: &'a str) -> &'a str {
        self.string_opt(name).unwrap_or(default)
    }

    /// The `outputCol` parameter, or Spark's default of `HasOutputCol`, `<uid>__output`, of the
    /// object of `uid`, the column that the server writes when it is not set.
    pub(super) fn output_col_or_default(&self, uid: &str) -> String {
        self.string_opt("outputCol")
            .map_or_else(|| format!("{uid}__output"), str::to_string)
    }

    /// The string parameter `name`, if it is set.
    pub(super) fn string_opt(&self, name: &str) -> Option<&str> {
        match self.literal(name)? {
            proto::expression::literal::LiteralType::String(value) => Some(value),
            _ => None,
        }
    }

    /// The integer parameter `name`, if it is set, as the server reads it into a JVM `Long`.
    pub(super) fn long_opt(&self, name: &str) -> Option<i64> {
        use proto::expression::literal::LiteralType as L;
        match self.literal(name)? {
            L::Integer(value) => Some(i64::from(*value)),
            L::Long(value) => Some(*value),
            // As the JVM's `Double.longValue`, which saturates.
            L::Double(value) => Some(*value as i64),
            _ => None,
        }
    }

    /// The integer parameter `name`, or `default` when it is not set, as the server reads it
    /// into a JVM `Int`: a `Long` wraps to 32 bits, as the JVM's `Long.intValue` does.
    pub(super) fn int_or(&self, name: &str, default: i32) -> i32 {
        use proto::expression::literal::LiteralType as L;
        match self.literal(name) {
            Some(L::Integer(value)) => *value,
            Some(L::Long(value)) => *value as i32,
            Some(L::Double(value)) => *value as i32,
            _ => default,
        }
    }

    /// The floating-point parameter `name`, or `default` when it is not set.
    pub(super) fn double_or(&self, name: &str, default: f64) -> f64 {
        use proto::expression::literal::LiteralType as L;
        match self.literal(name) {
            Some(L::Double(value)) => *value,
            Some(L::Integer(value)) => f64::from(*value),
            Some(L::Long(value)) => *value as f64,
            _ => default,
        }
    }

    /// The boolean parameter `name`, or `default` when it is not set.
    pub(super) fn bool_or(&self, name: &str, default: bool) -> bool {
        match self.literal(name) {
            Some(proto::expression::literal::LiteralType::Boolean(value)) => *value,
            _ => default,
        }
    }

    /// The elements of the array parameter `name`, if it is set.
    pub(super) fn array_opt(&self, name: &str) -> Option<&[proto::expression::Literal]> {
        match self.literal(name)? {
            proto::expression::literal::LiteralType::Array(array) => Some(&array.elements),
            _ => None,
        }
    }

    /// The string array parameter `name`, empty when it is not set.
    pub(super) fn string_array(&self, name: &str) -> Vec<String> {
        self.array_opt(name)
            .unwrap_or_default()
            .iter()
            .filter_map(|element| match &element.literal_type {
                Some(proto::expression::literal::LiteralType::String(value)) => Some(value.clone()),
                _ => None,
            })
            .collect()
    }

    /// The floating-point array parameter `name`, if it is set.
    pub(super) fn double_array_opt(&self, name: &str) -> Option<Vec<f64>> {
        let elements = self.array_opt(name)?;
        Some(
            elements
                .iter()
                .filter_map(|element| match element.literal_type {
                    Some(proto::expression::literal::LiteralType::Double(value)) => Some(value),
                    _ => None,
                })
                .collect(),
        )
    }
}

// The optional getters below are read by the rows that scripts/gen_rust_params_table.py prints
// for each converted class. Some have no row of the classes converted so far, so the allow stays.
#[allow(dead_code)]
impl Params {
    /// The integer parameter `name`, if it is set, as the server reads it into a JVM `Int`.
    pub(super) fn int_opt(&self, name: &str) -> Option<i32> {
        use proto::expression::literal::LiteralType as L;
        match self.literal(name)? {
            L::Integer(value) => Some(*value),
            L::Long(value) => Some(*value as i32),
            L::Double(value) => Some(*value as i32),
            _ => None,
        }
    }

    /// The floating-point parameter `name`, if it is set.
    pub(super) fn double_opt(&self, name: &str) -> Option<f64> {
        use proto::expression::literal::LiteralType as L;
        match self.literal(name)? {
            L::Double(value) => Some(*value),
            L::Integer(value) => Some(f64::from(*value)),
            L::Long(value) => Some(*value as f64),
            _ => None,
        }
    }

    /// The boolean parameter `name`, if it is set.
    pub(super) fn bool_opt(&self, name: &str) -> Option<bool> {
        match self.literal(name)? {
            proto::expression::literal::LiteralType::Boolean(value) => Some(*value),
            _ => None,
        }
    }

    /// The string array parameter `name`, if it is set.
    pub(super) fn string_array_opt(&self, name: &str) -> Option<Vec<String>> {
        let elements = self.array_opt(name)?;
        Some(
            elements
                .iter()
                .filter_map(|element| match &element.literal_type {
                    Some(proto::expression::literal::LiteralType::String(value)) => {
                        Some(value.clone())
                    }
                    _ => None,
                })
                .collect(),
        )
    }

    /// The integer array parameter `name`, if it is set, as the server reads it into `Int`s.
    pub(super) fn int_array_opt(&self, name: &str) -> Option<Vec<i32>> {
        let elements = self.array_opt(name)?;
        Some(
            elements
                .iter()
                .filter_map(|element| match element.literal_type {
                    Some(proto::expression::literal::LiteralType::Integer(value)) => Some(value),
                    Some(proto::expression::literal::LiteralType::Long(value)) => {
                        Some(value as i32)
                    }
                    _ => None,
                })
                .collect(),
        )
    }

    /// The nested floating-point array parameter `name`, if it is set.
    pub(super) fn double_arrays_opt(&self, name: &str) -> Option<Vec<Vec<f64>>> {
        use proto::expression::literal::LiteralType as L;
        let outer = self.array_opt(name)?;
        Some(
            outer
                .iter()
                .map(|element| match &element.literal_type {
                    Some(L::Array(inner)) => inner
                        .elements
                        .iter()
                        .filter_map(|value| match value.literal_type {
                            Some(L::Double(value)) => Some(value),
                            _ => None,
                        })
                        .collect(),
                    _ => Vec::new(),
                })
                .collect(),
        )
    }
}

impl Params {
    /// Convert to proto MlParams for transmission. MlParams stores `Literal`
    /// values, so we unwrap the literal from each stored Expression.
    pub fn to_proto(&self) -> proto::MlParams {
        let mut ml_params = proto::MlParams::default();
        for (name, expr) in &self.params {
            if let Some(proto::expression::ExprType::Literal(lit)) = &expr.expr_type {
                ml_params.params.insert(name.clone(), lit.clone());
            }
        }
        ml_params
    }

    /// Convert from proto MlParams (wrapping each Literal back into an Expression).
    pub fn from_proto(proto_params: &proto::MlParams) -> Self {
        let mut params = HashMap::new();
        for (name, lit) in &proto_params.params {
            let mut e = proto::Expression::default();
            e.expr_type = Some(proto::expression::ExprType::Literal(lit.clone()));
            params.insert(name.clone(), e);
        }
        Params {
            params,
            unsendable: Default::default(),
        }
    }
}
