// SPDX-License-Identifier: Apache-2.0
//! Bisecting k-means estimator, fitted model and training summary.
//! The model predicts a cluster index.

use super::cluster_centers::matrix_rows;
use crate::dataframe::DataFrame;
use crate::ml::object::{summary_transform, FetchArg, MlValue};
use crate::ml::regression::{as_matrix, summary_or_error, training_summary};
use crate::ml::tree_api::{as_f64, as_i32, fetch_value};
use crate::ml::{
    fit_via_command, java_string_hash, read_model, read_operator, CachedModel, ClusteringSummary,
    Estimator, MlOperator, MlRef, MlSummary, MlTarget, MlVector, Model, OperatorType, Params,
    Transformer,
};
use crate::session::SparkSession;
use spark_connect_core::error::Result;
use spark_connect_proto as proto;

/// Hierarchical bisecting K-means using Spark's JVM implementation and ML vectors.
///
/// Starts with one cluster and repeatedly splits divisible leaf clusters until there
/// are k leaves or no further splits are possible. Supports Euclidean and cosine distance,
/// instance weights and seeded initialization. Unset parameters use Spark's defaults.
#[derive(Debug, Clone)]
pub struct BisectingKMeans {
    operator: MlOperator,
    params: Params,
}

impl BisectingKMeans {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.clustering.BisectingKMeans",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<BisectingKMeansModel> {
        let cached = CachedModel::from_info(&info, session, "BisectingKMeans")?;
        Ok(BisectingKMeansModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.clustering.BisectingKMeansModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
            training_summary: None,
        })
    }
}

ml_params! {
    BisectingKMeans {
        set_distance_measure(value: &str) => "distanceMeasure", set_param_string;
        distance_measure -> &str = |this| this.params.string_or("distanceMeasure", "euclidean");
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_k(value: i32) => "k", set_param_int32;
        k -> i32 = |this| this.params.int_or("k", 4);
        set_max_iter(value: i32) => "maxIter", set_param_int32;
        max_iter -> i32 = |this| this.params.int_or("maxIter", 20);
        set_min_divisible_cluster_size(value: f64) => "minDivisibleClusterSize", set_param_double;
        min_divisible_cluster_size -> f64 = |this| this.params.double_or("minDivisibleClusterSize",
            1.0);
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.clustering.BisectingKMeans"));
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl Default for BisectingKMeans {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(BisectingKMeans, BisectingKMeansModel);

impl Estimator for BisectingKMeans {
    fn operator(&self) -> &MlOperator {
        &self.operator
    }
    fn operator_mut(&mut self) -> &mut MlOperator {
        &mut self.operator
    }
    fn params(&self) -> &Params {
        &self.params
    }
    fn params_mut(&mut self) -> &mut Params {
        &mut self.params
    }

    fn fit_impl(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<Box<dyn Model>> {
        Ok(Box::new(BisectingKMeans::fit(self, df)?))
    }
}

/// A bisecting K-means model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the cached server model until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct BisectingKMeansModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
    /// The summary of the model of its training dataset, of a model that this client fitted.
    training_summary: Option<MlTarget>,
}

ml_params! {
    BisectingKMeansModel {
        distance_measure -> &str = |this| this.params.string_or("distanceMeasure", "euclidean") =>
            "distanceMeasure";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        k -> i32 = |this| this.params.int_or("k", 4) => "k";
        max_iter -> i32 = |this| this.params.int_or("maxIter", 20) => "maxIter";
        min_divisible_cluster_size -> f64 = |this| this.params.double_or("minDivisibleClusterSize",
            1.0) => "minDivisibleClusterSize";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.clustering.BisectingKMeansModel")) => "seed";
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl Transformer for BisectingKMeansModel {
    fn operator(&self) -> &MlOperator {
        &self.operator
    }
    fn operator_mut(&mut self) -> &mut MlOperator {
        &mut self.operator
    }
    fn params(&self) -> &Params {
        &self.params
    }
    fn params_mut(&mut self) -> &mut Params {
        &mut self.params
    }

    fn build_ml_relation(
        &self,
        input: &DataFrame,
    ) -> spark_connect_core::error::Result<proto::MlRelation> {
        self.cached.build_ml_relation(input, &self.params)
    }

    fn transform_impl(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<DataFrame> {
        self.cached.transform(df, &self.params)
    }
}

impl Model for BisectingKMeansModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
    training_summary_parts!(training_summary);
}

const BISECTING_KMEANS: &str = "org.apache.spark.ml.clustering.BisectingKMeans";
const BISECTING_KMEANS_MODEL: &str = "org.apache.spark.ml.clustering.BisectingKMeansModel";

impl BisectingKMeans {
    /// Fit the model of `df`, with its training summary, as PySpark's `fit` returns a
    /// `BisectingKMeansModel`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<BisectingKMeansModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        let mut model = self.model_from_info(info, &df.session)?;
        let summary_dataset = summary_transform(&model.cached, df)?;
        model.training_summary = Some(training_summary(&model.cached, &summary_dataset));
        Ok(model)
    }

    /// The estimator saved at `path`, as `BisectingKMeans.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) =
            read_operator(session, BISECTING_KMEANS, OperatorType::Estimator, path)?;
        Ok(Self { operator, params })
    }
}

impl BisectingKMeansModel {
    /// The centers of the clusters, each the array of its coordinates (`clusterCenters`), as
    /// PySpark reads the rows of the matrix of the centers (`clusterCenterMatrix`).
    pub fn cluster_centers(&self) -> Result<Vec<Vec<f64>>> {
        let value = fetch_value(&self.model_target()?, "clusterCenterMatrix", vec![])?;
        matrix_rows(&as_matrix("clusterCenterMatrix", value)?)
    }

    /// The sum of the squared distances of the points of `dataset` to their nearest center
    /// (`computeCost`). PySpark deprecates `computeCost` since 3.0.0, with a FutureWarning: it
    /// will be removed in future versions, in favor of `ClusteringEvaluator`, and the cost on
    /// the training dataset is also in the training summary (its `training_cost`).
    pub fn compute_cost(&self, dataset: &DataFrame) -> Result<f64> {
        let args = vec![FetchArg::Input(dataset.clone())];
        as_f64(
            "computeCost",
            fetch_value(&self.model_target()?, "computeCost", args)?,
        )
    }

    /// The number of features that the model was trained on (`numFeatures`).
    pub fn num_features(&self) -> Result<i32> {
        let value = fetch_value(&self.model_target()?, "numFeatures", vec![])?;
        as_i32("numFeatures", value)
    }

    /// The index of the cluster of `features` (`predict`).
    pub fn predict(&self, features: &MlVector) -> Result<i32> {
        let args = vec![FetchArg::Value(MlValue::Vector(features.clone()))];
        as_i32(
            "predict",
            fetch_value(&self.model_target()?, "predict", args)?,
        )
    }

    /// Whether the model has a training summary (`hasSummary`): a model that this client fitted
    /// has one, and a loaded model has none, as PySpark tells of a remote model.
    pub fn has_summary(&self) -> bool {
        self.training_summary.is_some()
    }

    /// The summary of the model of its training dataset (`summary`), or an error of a model that
    /// has none.
    pub fn summary(&self) -> Result<BisectingKMeansSummary> {
        let target = summary_or_error(&self.training_summary, "BisectingKMeansModel")?;
        Ok(BisectingKMeansSummary { target })
    }

    /// The model saved at `path`, as `BisectingKMeansModel.load` of PySpark. A loaded model has
    /// no training summary.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (cached, operator, params) = read_model(session, BISECTING_KMEANS_MODEL, path)?;
        Ok(Self {
            operator,
            params,
            cached,
            training_summary: None,
        })
    }
}

/// The summary of a bisecting k-means model of its training dataset (`BisectingKMeansSummary`), of
/// [`crate::ml::BisectingKMeansModel::summary`]: the members of [`ClusteringSummary`] and its
/// cost.
#[derive(Debug, Clone)]
pub struct BisectingKMeansSummary {
    target: MlTarget,
}

impl MlSummary for BisectingKMeansSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClusteringSummary for BisectingKMeansSummary {}

impl BisectingKMeansSummary {
    /// The sum of the squared distances of the points to their nearest center (`trainingCost`).
    pub fn training_cost(&self) -> Result<f64> {
        let value = fetch_value(&self.target, "trainingCost", vec![])?;
        as_f64("trainingCost", value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    #[test]
    fn bisecting_kmeans_getters_follow_defaults_builders_and_mutable_params() {
        let mut estimator = BisectingKMeans::default();
        assert_eq!(estimator.features_col(), "features");
        assert_eq!(estimator.prediction_col(), "prediction");
        assert_eq!(estimator.max_iter(), 20);
        assert_eq!(
            estimator.seed(),
            java_string_hash("org.apache.spark.ml.clustering.BisectingKMeans")
        );
        assert_eq!(estimator.k(), 4);
        assert_eq!(estimator.min_divisible_cluster_size(), 1.0);
        assert_eq!(estimator.distance_measure(), "euclidean");
        assert_eq!(estimator.weight_col(), None);
        let built = BisectingKMeans::new()
            .set_features_col("input")
            .set_prediction_col("cluster")
            .set_max_iter(30)
            .set_seed(1_i64 << 33)
            .set_k(3)
            .set_min_divisible_cluster_size(0.1)
            .set_distance_measure("cosine")
            .set_weight_col("weight");
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_string("featuresCol", "input");
        assert_eq!(estimator.features_col(), "input");
        assert_eq!(built.features_col(), estimator.features_col());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_string("predictionCol", "cluster");
        assert_eq!(estimator.prediction_col(), "cluster");
        assert_eq!(built.prediction_col(), estimator.prediction_col());
        *estimator.params_mut() = estimator.params().clone().set_param_int32("maxIter", 30);
        assert_eq!(estimator.max_iter(), 30);
        assert_eq!(built.max_iter(), estimator.max_iter());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_int_narrow("seed", 1_i64 << 33);
        assert_eq!(estimator.seed(), 1_i64 << 33);
        assert_eq!(built.seed(), estimator.seed());
        *estimator.params_mut() = estimator.params().clone().set_param_int32("k", 3);
        assert_eq!(estimator.k(), 3);
        assert_eq!(built.k(), estimator.k());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_double("minDivisibleClusterSize", 0.1);
        assert_eq!(estimator.min_divisible_cluster_size(), 0.1);
        assert_eq!(
            built.min_divisible_cluster_size(),
            estimator.min_divisible_cluster_size()
        );
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_string("distanceMeasure", "cosine");
        assert_eq!(estimator.distance_measure(), "cosine");
        assert_eq!(built.distance_measure(), estimator.distance_measure());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_string("weightCol", "weight");
        assert_eq!(estimator.weight_col(), Some("weight"));
        assert_eq!(built.weight_col(), estimator.weight_col());
        assert_eq!(built.params().to_proto(), estimator.params().to_proto());
        assert!(estimator.operator_mut().uid.starts_with("BisectingKMeans_"));
    }

    #[test]
    fn bisecting_kmeans_validates_fitted_references_and_model_metadata() {
        let session = offline_session();
        let estimator = BisectingKMeans::default().set_prediction_col("cluster");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.clustering.BisectingKMeans"
        );
        assert_eq!(estimator.operator().op_type, OperatorType::Estimator);
        for kind in [
            None,
            Some(proto::ml_command_result::ml_operator_info::Type::Name(
                "model".into(),
            )),
            Some(proto::ml_command_result::ml_operator_info::Type::ObjRef(
                proto::ObjectRef::default(),
            )),
        ] {
            assert!(estimator
                .model_from_info(
                    proto::ml_command_result::MlOperatorInfo {
                        r#type: kind,
                        ..Default::default()
                    },
                    &session
                )
                .is_err());
        }
        let info = |uid| proto::ml_command_result::MlOperatorInfo {
            r#type: Some(proto::ml_command_result::ml_operator_info::Type::ObjRef(
                proto::ObjectRef {
                    id: "trained-bisecting-kmeans".into(),
                },
            )),
            uid,
            ..Default::default()
        };
        let mut model = estimator
            .model_from_info(info(Some("returned-uid".into())), &session)
            .unwrap();
        assert_eq!(model.operator().uid, "returned-uid");
        assert_eq!(
            model.operator().name,
            "org.apache.spark.ml.clustering.BisectingKMeansModel"
        );
        assert_eq!(model.operator().op_type, OperatorType::Model);
        let fallback = estimator.model_from_info(info(None), &session).unwrap();
        assert_eq!(fallback.operator().uid, estimator.operator().uid);
        let df = session.range(2).unwrap();
        let proto::ml_relation::MlType::Transform(t) =
            model.build_ml_relation(&df).unwrap().ml_type.unwrap()
        else {
            panic!("transform")
        };
        assert_eq!(
            t.operator,
            Some(proto::ml_relation::transform::Operator::ObjRef(
                proto::ObjectRef {
                    id: "trained-bisecting-kmeans".into()
                }
            ))
        );
        assert_eq!(*t.input.unwrap(), df.relation().unwrap());
        assert_eq!(t.params.unwrap(), estimator.params().to_proto());
        assert!(model
            .transform(&session.new_session().range(2).unwrap())
            .is_err());
        assert!(model.clone_box().transform(&df).is_ok());
    }
}
