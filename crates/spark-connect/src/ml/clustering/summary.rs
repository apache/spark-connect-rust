// SPDX-License-Identifier: Apache-2.0
//! Shared accessors for clustering training summaries.

use crate::dataframe::DataFrame;
use crate::ml::object::{attribute_relation, MlValue};
use crate::ml::regression::{as_i64, unexpected};
use crate::ml::tree_api::{as_i32, as_string, fetch_value};
use crate::ml::MlSummary;
use spark_connect_core::error::Result;

/// The members of a clustering summary (`ClusteringSummary`): each a fetch of the summary's target,
/// and an attribute relation of a member that PySpark returns as a DataFrame.
pub trait ClusteringSummary: MlSummary {
    /// The name of the prediction column (`predictionCol`).
    fn prediction_col(&self) -> Result<String> {
        let value = fetch_value(self.summary_target(), "predictionCol", vec![])?;
        as_string("predictionCol", value)
    }

    /// The DataFrame of the predictions of the model (`predictions`).
    fn predictions(&self) -> Result<DataFrame> {
        attribute_relation(self.summary_target(), "predictions", vec![])
    }

    /// The name of the features column (`featuresCol`).
    fn features_col(&self) -> Result<String> {
        let value = fetch_value(self.summary_target(), "featuresCol", vec![])?;
        as_string("featuresCol", value)
    }

    /// The number of clusters of the model (`k`).
    fn k(&self) -> Result<i32> {
        as_i32("k", fetch_value(self.summary_target(), "k", vec![])?)
    }

    /// The DataFrame of the cluster of each training instance (`cluster`).
    fn cluster(&self) -> Result<DataFrame> {
        attribute_relation(self.summary_target(), "cluster", vec![])
    }

    /// The size of each cluster (`clusterSizes`).
    fn cluster_sizes(&self) -> Result<Vec<i64>> {
        let value = fetch_value(self.summary_target(), "clusterSizes", vec![])?;
        as_i64s("clusterSizes", value)
    }

    /// The number of iterations of the fit (`numIter`).
    fn num_iter(&self) -> Result<i32> {
        as_i32(
            "numIter",
            fetch_value(self.summary_target(), "numIter", vec![])?,
        )
    }
}

/// An array of longs of `method`, as PySpark reads a list of ints.
fn as_i64s(method: &str, value: MlValue) -> Result<Vec<i64>> {
    match value {
        MlValue::Array(items) => items.into_iter().map(|item| as_i64(method, item)).collect(),
        other => Err(unexpected(method, "an array of longs", &other)),
    }
}
