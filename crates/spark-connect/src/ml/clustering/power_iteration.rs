// SPDX-License-Identifier: Apache-2.0
//! Power iteration clustering and its graph assignment and persistence operations.

use crate::dataframe::DataFrame;
use crate::ml::{
    attribute_relation, read_operator, FetchArg, MlOperator, MlTarget, MlWriter, OperatorType,
    Params,
};
use crate::session::SparkSession;
use spark_connect_core::error::Result;
use spark_connect_proto as proto;

/// Power Iteration Clustering of a graph's nonnegative edge similarities.
///
/// Like PySpark's class, this is not an estimator or transformer. Use
/// [`PowerIterationClustering::assign_clusters`] to obtain `(id, cluster)` assignments.
#[derive(Debug, Clone)]
pub struct PowerIterationClustering {
    /// The operator that saves the algorithm: the server's `PowerIterationClusteringWrapper`, of
    /// the uid of the algorithm, as PySpark writes it.
    operator: MlOperator,
    params: Params,
}

impl Default for PowerIterationClustering {
    fn default() -> Self {
        let uid = MlOperator::new(
            "org.apache.spark.ml.clustering.PowerIterationClustering",
            OperatorType::Transformer,
        )
        .uid;
        Self {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.clustering.PowerIterationClusteringWrapper",
                &uid,
                OperatorType::Transformer,
            ),
            params: Params::new(),
        }
    }
}

impl PowerIterationClustering {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn params(&self) -> &Params {
        &self.params
    }

    pub fn params_mut(&mut self) -> &mut Params {
        &mut self.params
    }

    /// The arguments of the helper call of `assign_clusters` after the dataset, as PySpark's
    /// `assignClusters` passes them: `k`, `maxIter`, `initMode`, `srcCol`, `dstCol` and `weightCol`
    /// (an empty string when it is not set), each of its default when it is not set. A set param is
    /// sent as it is, of its explicit null and its integer width, as PySpark's helper call does.
    pub fn assign_clusters_arguments(&self) -> Vec<proto::expression::Literal> {
        use proto::expression::literal::LiteralType as L;

        let mut params = self.params.to_proto().params;
        [
            ("k", L::Integer(2)),
            ("maxIter", L::Integer(20)),
            ("initMode", L::String("random".into())),
            ("srcCol", L::String("src".into())),
            ("dstCol", L::String("dst".into())),
            ("weightCol", L::String(String::new())),
        ]
        .into_iter()
        .map(|(name, default)| {
            params
                .remove(name)
                .unwrap_or_else(|| proto::expression::Literal {
                    literal_type: Some(default),
                    ..Default::default()
                })
        })
        .collect()
    }

    /// Build the lazy assignment relation using Spark Connect's ML helper. The input plan
    /// is retained so cached models or other resources used by the graph remain alive.
    pub fn assign_clusters(
        &self,
        dataset: &DataFrame,
    ) -> spark_connect_core::error::Result<DataFrame> {
        Self::assign_clusters_with_args(
            &dataset.session,
            FetchArg::Input(dataset.clone()),
            self.assign_clusters_arguments()
                .into_iter()
                .map(FetchArg::Literal),
        )
    }

    /// Build the same helper relation for a client that resolves its own parameter getters.
    /// The arguments after the input are k, maxIter, initMode, srcCol, dstCol and weightCol.
    pub fn assign_clusters_with_args(
        session: &SparkSession,
        input: FetchArg,
        params: impl IntoIterator<Item = FetchArg>,
    ) -> spark_connect_core::error::Result<DataFrame> {
        attribute_relation(
            &MlTarget::helper(session),
            "powerIterationClusteringAssignClusters",
            std::iter::once(input).chain(params).collect(),
        )
    }
}

ml_params! {
    PowerIterationClustering {
        set_dst_col(value: &str) => "dstCol", set_param_string;
        dst_col -> &str = |this| this.params.string_or("dstCol", "dst");
        set_init_mode(value: &str) => "initMode", set_param_string;
        init_mode -> &str = |this| this.params.string_or("initMode", "random");
        set_k(value: i32) => "k", set_param_int32;
        k -> i32 = |this| this.params.int_or("k", 2);
        set_max_iter(value: i32) => "maxIter", set_param_int32;
        max_iter -> i32 = |this| this.params.int_or("maxIter", 20);
        set_src_col(value: &str) => "srcCol", set_param_string;
        src_col -> &str = |this| this.params.string_or("srcCol", "src");
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

const POWER_ITERATION_CLUSTERING_WRAPPER: &str =
    "org.apache.spark.ml.clustering.PowerIterationClusteringWrapper";

impl PowerIterationClustering {
    /// The uid of the algorithm (`uid`).
    pub fn uid(&self) -> &str {
        &self.operator.uid
    }

    /// A writer that saves the algorithm, of a session that [`MlWriter::session`] sets, as
    /// `PowerIterationClustering.write()` of PySpark.
    pub fn write(&self) -> MlWriter {
        MlWriter::operator(&self.operator, &self.params)
    }

    /// The algorithm saved at `path`, as `PowerIterationClustering.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(
            session,
            POWER_ITERATION_CLUSTERING_WRAPPER,
            OperatorType::Transformer,
            path,
        )?;
        Ok(Self { operator, params })
    }
}
