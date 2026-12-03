// SPDX-License-Identifier: Apache-2.0
//! ML vector conversions for DataFrame columns.

use crate::column::{expressions_of, lit_string, Column};
use crate::expression::Expression;

/// Convert a column of numeric arrays to dense ML vectors.
pub fn array_to_vector(column: impl Into<Column>) -> Column {
    Column::new(Expression::function(
        "array_to_vector",
        expressions_of([column]),
    ))
}

/// Convert dense or sparse ML vectors to arrays of doubles (`float64`).
/// Use [`vector_to_array_with_dtype`] to select the element type.
///
/// ```
/// use spark_connect::ml::{array_to_vector, vector_to_array};
/// # use spark_connect::DataFrame;
/// # fn round_trip(df: &DataFrame) -> DataFrame {
/// let df = df.with_column("features", array_to_vector("measurements"));
/// df.select([vector_to_array("features").alias("values")])
/// # }
/// ```
pub fn vector_to_array(column: impl Into<Column>) -> Column {
    vector_to_array_with_dtype(column, "float64")
}

/// Convert dense or sparse ML vectors to arrays with element type `"float32"` or `"float64"`.
/// Spark validates the dtype when it analyzes the expression.
pub fn vector_to_array_with_dtype(column: impl Into<Column>, dtype: &str) -> Column {
    Column::new(Expression::function(
        "vector_to_array",
        expressions_of([column.into(), lit_string(dtype)]),
    ))
}
