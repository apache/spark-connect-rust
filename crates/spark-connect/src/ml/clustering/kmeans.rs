// SPDX-License-Identifier: Apache-2.0
//! K-means estimator, fitted model and training summary.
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

/// K-means clustering using Spark's JVM implementation and ML vector features.
///
/// Supports Euclidean and cosine distance. Unset parameters use Spark's defaults. Without a
/// seed, the initialization uses the server's default seed (the Java hash of the class name,
/// which the client does not send, as PySpark does not send its default), so fits are
/// reproducible; set a seed to start from other centers.
#[derive(Debug, Clone)]
pub struct KMeans {
    operator: MlOperator,
    params: Params,
}

impl KMeans {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.clustering.KMeans",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<KMeansModel> {
        let cached = CachedModel::from_info(&info, session, "KMeans")?;
        Ok(KMeansModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.clustering.KMeansModel",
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
    KMeans {
        set_distance_measure(value: &str) => "distanceMeasure", set_param_string;
        distance_measure -> &str = |this| this.params.string_or("distanceMeasure", "euclidean");
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_init_mode(value: &str) => "initMode", set_param_string;
        init_mode -> &str = |this| this.params.string_or("initMode", "k-means||");
        set_init_steps(value: i32) => "initSteps", set_param_int32;
        init_steps -> i32 = |this| this.params.int_or("initSteps", 2);
        set_intermediate_storage_level(value: &str) => "intermediateStorageLevel", set_param_string;
        intermediate_storage_level -> &str = |this| this.params.string_or(
            "intermediateStorageLevel", "MEMORY_AND_DISK");
        set_k(value: i32) => "k", set_param_int32;
        k -> i32 = |this| this.params.int_or("k", 2);
        set_max_block_size_in_mb(value: f64) => "maxBlockSizeInMB", set_param_double;
        max_block_size_in_mb -> f64 = |this| this.params.double_or("maxBlockSizeInMB", 0.0);
        set_max_iter(value: i32) => "maxIter", set_param_int32;
        max_iter -> i32 = |this| this.params.int_or("maxIter", 20);
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.clustering.KMeans"));
        set_solver(value: &str) => "solver", set_param_string;
        solver -> &str = |this| this.params.string_or("solver", "auto");
        set_tol(value: f64) => "tol", set_param_double;
        tol -> f64 = |this| this.params.double_or("tol", 0.0001);
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl Default for KMeans {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(KMeans, KMeansModel);

impl Estimator for KMeans {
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
        Ok(Box::new(KMeans::fit(self, df)?))
    }
}

/// A K-means model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the cached server model until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct KMeansModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
    /// The summary of the model of its training dataset, of a model that this client fitted.
    training_summary: Option<MlTarget>,
}

ml_params! {
    KMeansModel {
        distance_measure -> &str = |this| this.params.string_or("distanceMeasure", "euclidean") =>
            "distanceMeasure";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        init_mode -> &str = |this| this.params.string_or("initMode", "k-means||") => "initMode";
        init_steps -> i32 = |this| this.params.int_or("initSteps", 2) => "initSteps";
        intermediate_storage_level -> &str = |this| this.params.string_or(
            "intermediateStorageLevel", "MEMORY_AND_DISK") => "intermediateStorageLevel";
        k -> i32 = |this| this.params.int_or("k", 2) => "k";
        max_block_size_in_mb -> f64 = |this| this.params.double_or("maxBlockSizeInMB", 0.0) =>
            "maxBlockSizeInMB";
        max_iter -> i32 = |this| this.params.int_or("maxIter", 20) => "maxIter";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.clustering.KMeansModel")) => "seed";
        solver -> &str = |this| this.params.string_or("solver", "auto") => "solver";
        tol -> f64 = |this| this.params.double_or("tol", 0.0001) => "tol";
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl Transformer for KMeansModel {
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

impl Model for KMeansModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
    training_summary_parts!(training_summary);
}

const KMEANS: &str = "org.apache.spark.ml.clustering.KMeans";
const KMEANS_MODEL: &str = "org.apache.spark.ml.clustering.KMeansModel";

impl KMeans {
    /// Fit the model of `df`, with its training summary, as PySpark's `fit` returns a
    /// `KMeansModel`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<KMeansModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        let mut model = self.model_from_info(info, &df.session)?;
        let summary_dataset = summary_transform(&model.cached, df)?;
        model.training_summary = Some(training_summary(&model.cached, &summary_dataset));
        Ok(model)
    }

    /// The estimator saved at `path`, as `KMeans.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(session, KMEANS, OperatorType::Estimator, path)?;
        Ok(Self { operator, params })
    }
}

impl KMeansModel {
    /// The centers of the clusters, each the array of its coordinates (`clusterCenters`), as
    /// PySpark reads the rows of the matrix of the centers (`clusterCenterMatrix`).
    pub fn cluster_centers(&self) -> Result<Vec<Vec<f64>>> {
        let value = fetch_value(&self.model_target()?, "clusterCenterMatrix", vec![])?;
        matrix_rows(&as_matrix("clusterCenterMatrix", value)?)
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
    pub fn summary(&self) -> Result<KMeansSummary> {
        let target = summary_or_error(&self.training_summary, "KMeansModel")?;
        Ok(KMeansSummary { target })
    }

    /// The model saved at `path`, as `KMeansModel.load` of PySpark. A loaded model has no training
    /// summary.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (cached, operator, params) = read_model(session, KMEANS_MODEL, path)?;
        Ok(Self {
            operator,
            params,
            cached,
            training_summary: None,
        })
    }
}

/// The summary of a k-means model of its training dataset (`KMeansSummary`), of
/// [`crate::ml::KMeansModel::summary`]: the members of [`ClusteringSummary`] and its cost.
#[derive(Debug, Clone)]
pub struct KMeansSummary {
    target: MlTarget,
}

impl MlSummary for KMeansSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClusteringSummary for KMeansSummary {}

impl KMeansSummary {
    /// The k-means cost, the sum of the squared distances of the points to their nearest center
    /// (`trainingCost`).
    pub fn training_cost(&self) -> Result<f64> {
        let value = fetch_value(&self.target, "trainingCost", vec![])?;
        as_f64("trainingCost", value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    impl KMeansModel {
        pub(in crate::ml) fn with_test_summary(train: &DataFrame) -> Self {
            let cached = MlRef::from_id(&train.session, "kmeans");
            Self {
                operator: MlOperator::new(KMEANS_MODEL, OperatorType::Model),
                params: Params::new(),
                training_summary: Some(training_summary(&cached, train)),
                cached,
            }
        }
    }

    #[test]
    fn kmeans_validates_fitted_references_and_model_metadata() {
        let session = offline_session();
        let estimator = KMeans::default().set_prediction_col("cluster");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.clustering.KMeans"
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
                    id: "trained-kmeans".into(),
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
            "org.apache.spark.ml.clustering.KMeansModel"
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
                    id: "trained-kmeans".into()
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
