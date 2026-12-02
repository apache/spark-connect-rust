// SPDX-License-Identifier: Apache-2.0
//! Python bindings for regression estimators, fitted models and summaries.
use super::*;

mod aft;
mod fm;
mod generalized_linear;
mod isotonic;
mod linear;
mod tree;

pub(super) use tree::PyDecisionTreeRegressionModel;

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    aft::register(m)?;
    fm::register(m)?;
    generalized_linear::register(m)?;
    isotonic::register(m)?;
    linear::register(m)?;
    tree::register(m)?;
    Ok(())
}
