// SPDX-License-Identifier: Apache-2.0
//! Summary traits and accessors shared by ML algorithm families.

use super::object::MlTarget;
use super::value::{as_f64, as_f64s, as_i32, as_i64, as_string, fetch_value};
use spark_connect_core::error::{Result, SparkError};

/// A summary of a model: the target of its server-side summary, which every summary trait reads.
/// The summary traits of the other families build on it too.
pub trait MlSummary {
    /// The target of the summary's fetches.
    fn summary_target(&self) -> &MlTarget;
}

/// The members of a training summary (`_TrainingSummary`), which the regression training summaries
/// have too.
pub trait TrainingSummary: MlSummary {
    /// The objective function's value at each iteration (`objectiveHistory`).
    fn objective_history(&self) -> Result<Vec<f64>> {
        let value = fetch_value(self.summary_target(), "objectiveHistory", vec![])?;
        as_f64s("objectiveHistory", value)
    }

    /// The number of training iterations (`totalIterations`).
    fn total_iterations(&self) -> Result<i32> {
        let value = fetch_value(self.summary_target(), "totalIterations", vec![])?;
        as_i32("totalIterations", value)
    }
}

/// The training summary of a model of the class `class`, or the error of PySpark's `summary` of a
/// model that has none (a model that was loaded rather than fitted).
pub(crate) fn summary_or_error(summary: &Option<MlTarget>, class: &str) -> Result<MlTarget> {
    summary.clone().ok_or_else(|| {
        SparkError::value_msg(format!("No training summary available for this {class}"))
    })
}

pub(crate) fn string_of<S: MlSummary + ?Sized>(summary: &S, method: &str) -> Result<String> {
    as_string(
        method,
        fetch_value(summary.summary_target(), method, vec![])?,
    )
}

pub(crate) fn double_of<S: MlSummary + ?Sized>(summary: &S, method: &str) -> Result<f64> {
    as_f64(
        method,
        fetch_value(summary.summary_target(), method, vec![])?,
    )
}

pub(crate) fn doubles_of<S: MlSummary + ?Sized>(summary: &S, method: &str) -> Result<Vec<f64>> {
    as_f64s(
        method,
        fetch_value(summary.summary_target(), method, vec![])?,
    )
}

pub(crate) fn long_of<S: MlSummary + ?Sized>(summary: &S, method: &str) -> Result<i64> {
    as_i64(
        method,
        fetch_value(summary.summary_target(), method, vec![])?,
    )
}
