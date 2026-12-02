// SPDX-License-Identifier: Apache-2.0
//! Python bindings for classification estimators, fitted models and summaries.
use super::*;

mod fm;
mod linear_svc;
mod logistic;
mod mlp;
mod naive_bayes;
mod one_vs_rest;
mod tree;

/// Register the classification estimators, models and summaries.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    fm::register(m)?;
    linear_svc::register(m)?;
    logistic::register(m)?;
    mlp::register(m)?;
    naive_bayes::register(m)?;
    one_vs_rest::register(m)?;
    tree::register(m)?;
    Ok(())
}
