// SPDX-License-Identifier: Apache-2.0
//! Python bindings for clustering algorithms, fitted models and summaries.
use super::*;

mod bisecting_kmeans;
mod gaussian_mixture;
mod kmeans;
mod lda;
mod power_iteration;
pub(super) use power_iteration::PyPowerIterationClustering;

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    bisecting_kmeans::register(m)?;
    gaussian_mixture::register(m)?;
    kmeans::register(m)?;
    lda::register(m)?;
    power_iteration::register(m)?;
    Ok(())
}
