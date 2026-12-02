// SPDX-License-Identifier: Apache-2.0
//! SQL expression transformations.
use super::*;

feature_transformer!(PySQLTransformer,
    SQLTransformer,
    "SQLTransformer",
    "org.apache.spark.ml.feature.SQLTransformer",
    "{\"statement\": null}",
    [
        "statement" => ("getStatement", get_statement, param_statement),
    ],
    [("statement", Str)],
    [(set_statement, "setStatement", "statement", Str),]);

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PySQLTransformer>(m)?;
    Ok(())
}
