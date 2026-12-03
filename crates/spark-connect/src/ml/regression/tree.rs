// SPDX-License-Identifier: Apache-2.0
//! Decision tree, random forest and gradient-boosted regressors and their fitted models.
//! Their models implement [`DecisionTreeModel`] or [`TreeEnsembleModel`] as well as [`PredictionModel`].

use crate::dataframe::DataFrame;
use crate::ml::object::{FetchArg, MlValue};
use crate::ml::tree_api::{as_f64s, fetch_value};
use crate::ml::{
    fit_via_command, java_string_hash, read_model, read_operator, CachedModel, DecisionTreeModel,
    Estimator, MlOperator, MlRef, Model, OperatorType, Params, PredictionModel, Transformer,
    TreeEnsembleModel,
};
use crate::session::SparkSession;
use spark_connect_core::error::Result;
use spark_connect_proto as proto;

/// Gradient-boosted regression using Spark's JVM implementation and ML vectors.
///
/// Labels are continuous numeric values. Unset parameters use Spark's defaults. A seed controls row sampling
/// for split candidates and subsampling, and feature sampling when a subset is requested.
#[derive(Debug, Clone)]
pub struct GBTRegressor {
    operator: MlOperator,
    params: Params,
}

impl GBTRegressor {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.regression.GBTRegressor",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<GBTRegressionModel> {
        let cached = CachedModel::from_info(&info, session, "GBTRegressor")?;
        Ok(GBTRegressionModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.regression.GBTRegressionModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

ml_params! {
    GBTRegressor {
        set_cache_node_ids(value: bool) => "cacheNodeIds", set_param_bool;
        cache_node_ids -> bool = |this| this.params.bool_or("cacheNodeIds", false);
        set_checkpoint_interval(value: i32) => "checkpointInterval", set_param_int32;
        checkpoint_interval -> i32 = |this| this.params.int_or("checkpointInterval", 10);
        set_feature_subset_strategy(value: &str) => "featureSubsetStrategy", set_param_string;
        feature_subset_strategy -> &str = |this| this.params.string_or("featureSubsetStrategy",
            "all");
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_impurity(value: &str) => "impurity", set_param_string;
        impurity -> &str = |this| this.params.string_or("impurity", "variance");
        set_label_col(value: &str) => "labelCol", set_param_string;
        label_col -> &str = |this| this.params.string_or("labelCol", "label");
        set_leaf_col(value: &str) => "leafCol", set_param_string;
        leaf_col -> &str = |this| this.params.string_or("leafCol", "");
        set_loss_type(value: &str) => "lossType", set_param_string;
        loss_type -> &str = |this| this.params.string_or("lossType", "squared");
        set_max_bins(value: i32) => "maxBins", set_param_int32;
        max_bins -> i32 = |this| this.params.int_or("maxBins", 32);
        set_max_depth(value: i32) => "maxDepth", set_param_int32;
        max_depth -> i32 = |this| this.params.int_or("maxDepth", 5);
        set_max_iter(value: i32) => "maxIter", set_param_int32;
        max_iter -> i32 = |this| this.params.int_or("maxIter", 20);
        set_max_memory_in_mb(value: i32) => "maxMemoryInMB", set_param_int32;
        max_memory_in_mb -> i32 = |this| this.params.int_or("maxMemoryInMB", 256);
        set_min_info_gain(value: f64) => "minInfoGain", set_param_double;
        min_info_gain -> f64 = |this| this.params.double_or("minInfoGain", 0.0);
        set_min_instances_per_node(value: i32) => "minInstancesPerNode", set_param_int32;
        min_instances_per_node -> i32 = |this| this.params.int_or("minInstancesPerNode", 1);
        set_min_weight_fraction_per_node(value: f64) => "minWeightFractionPerNode",
            set_param_double;
        min_weight_fraction_per_node -> f64 = |this| this.params.double_or(
            "minWeightFractionPerNode", 0.0);
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.regression.GBTRegressor"));
        set_step_size(value: f64) => "stepSize", set_param_double;
        step_size -> f64 = |this| this.params.double_or("stepSize", 0.1);
        set_subsampling_rate(value: f64) => "subsamplingRate", set_param_double;
        subsampling_rate -> f64 = |this| this.params.double_or("subsamplingRate", 1.0);
        set_validation_indicator_col(value: &str) => "validationIndicatorCol", set_param_string;
        validation_indicator_col -> Option<&str> = |this| this.params.string_opt(
            "validationIndicatorCol");
        set_validation_tol(value: f64) => "validationTol", set_param_double;
        validation_tol -> f64 = |this| this.params.double_or("validationTol", 0.01);
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl Default for GBTRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(GBTRegressor, GBTRegressionModel);

impl Estimator for GBTRegressor {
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
        Ok(Box::new(GBTRegressor::fit(self, df)?))
    }
}

/// A gradient-boosted regression model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the cached server model until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct GBTRegressionModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

ml_params! {
    GBTRegressionModel {
        cache_node_ids -> bool = |this| this.params.bool_or("cacheNodeIds", false) =>
            "cacheNodeIds";
        checkpoint_interval -> i32 = |this| this.params.int_or("checkpointInterval", 10) =>
            "checkpointInterval";
        feature_subset_strategy -> &str = |this| this.params.string_or("featureSubsetStrategy",
            "all") => "featureSubsetStrategy";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        impurity -> &str = |this| this.params.string_or("impurity", "variance") => "impurity";
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        set_leaf_col(value: &str) => "leafCol", set_param_string;
        leaf_col -> &str = |this| this.params.string_or("leafCol", "");
        loss_type -> &str = |this| this.params.string_or("lossType", "squared") => "lossType";
        max_bins -> i32 = |this| this.params.int_or("maxBins", 32) => "maxBins";
        max_depth -> i32 = |this| this.params.int_or("maxDepth", 5) => "maxDepth";
        max_iter -> i32 = |this| this.params.int_or("maxIter", 20) => "maxIter";
        max_memory_in_mb -> i32 = |this| this.params.int_or("maxMemoryInMB", 256) =>
            "maxMemoryInMB";
        min_info_gain -> f64 = |this| this.params.double_or("minInfoGain", 0.0) => "minInfoGain";
        min_instances_per_node -> i32 = |this| this.params.int_or("minInstancesPerNode", 1) =>
            "minInstancesPerNode";
        min_weight_fraction_per_node -> f64 = |this| this.params.double_or(
            "minWeightFractionPerNode", 0.0) => "minWeightFractionPerNode";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.regression.GBTRegressionModel")) => "seed";
        step_size -> f64 = |this| this.params.double_or("stepSize", 0.1) => "stepSize";
        subsampling_rate -> f64 = |this| this.params.double_or("subsamplingRate", 1.0) =>
            "subsamplingRate";
        validation_indicator_col -> Option<&str> = |this| this.params.string_opt(
            "validationIndicatorCol") => "validationIndicatorCol";
        validation_tol -> f64 = |this| this.params.double_or("validationTol", 0.01) =>
            "validationTol";
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl Transformer for GBTRegressionModel {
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

impl Model for GBTRegressionModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

/// Decision tree regression using Spark's JVM implementation and ML vector features.
///
/// Supports continuous numeric labels. Unset parameters use Spark's defaults. A single tree
/// samples its rows to find split candidates only when there are more than
/// max(maxBins^2, 10000) rows; the seed picks that sample, or else the server's default
/// seed (the Java hash of the class name, which the client does not send, as PySpark does not
/// send its default), so fits are reproducible. Equal-gain splits are chosen deterministically,
/// so the seed does not break ties.
#[derive(Debug, Clone)]
pub struct DecisionTreeRegressor {
    operator: MlOperator,
    params: Params,
}

impl DecisionTreeRegressor {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.regression.DecisionTreeRegressor",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<DecisionTreeRegressionModel> {
        let cached = CachedModel::from_info(&info, session, "DecisionTreeRegressor")?;
        Ok(DecisionTreeRegressionModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.regression.DecisionTreeRegressionModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

ml_params! {
    DecisionTreeRegressor {
        set_cache_node_ids(value: bool) => "cacheNodeIds", set_param_bool;
        cache_node_ids -> bool = |this| this.params.bool_or("cacheNodeIds", false);
        set_checkpoint_interval(value: i32) => "checkpointInterval", set_param_int32;
        checkpoint_interval -> i32 = |this| this.params.int_or("checkpointInterval", 10);
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_impurity(value: &str) => "impurity", set_param_string;
        impurity -> &str = |this| this.params.string_or("impurity", "variance");
        set_label_col(value: &str) => "labelCol", set_param_string;
        label_col -> &str = |this| this.params.string_or("labelCol", "label");
        set_leaf_col(value: &str) => "leafCol", set_param_string;
        leaf_col -> &str = |this| this.params.string_or("leafCol", "");
        set_max_bins(value: i32) => "maxBins", set_param_int32;
        max_bins -> i32 = |this| this.params.int_or("maxBins", 32);
        set_max_depth(value: i32) => "maxDepth", set_param_int32;
        max_depth -> i32 = |this| this.params.int_or("maxDepth", 5);
        set_max_memory_in_mb(value: i32) => "maxMemoryInMB", set_param_int32;
        max_memory_in_mb -> i32 = |this| this.params.int_or("maxMemoryInMB", 256);
        set_min_info_gain(value: f64) => "minInfoGain", set_param_double;
        min_info_gain -> f64 = |this| this.params.double_or("minInfoGain", 0.0);
        set_min_instances_per_node(value: i32) => "minInstancesPerNode", set_param_int32;
        min_instances_per_node -> i32 = |this| this.params.int_or("minInstancesPerNode", 1);
        set_min_weight_fraction_per_node(value: f64) => "minWeightFractionPerNode",
            set_param_double;
        min_weight_fraction_per_node -> f64 = |this| this.params.double_or(
            "minWeightFractionPerNode", 0.0);
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.regression.DecisionTreeRegressor"));
        set_variance_col(value: &str) => "varianceCol", set_param_string;
        variance_col -> Option<&str> = |this| this.params.string_opt("varianceCol");
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl Default for DecisionTreeRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(DecisionTreeRegressor, DecisionTreeRegressionModel);

impl Estimator for DecisionTreeRegressor {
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
        Ok(Box::new(DecisionTreeRegressor::fit(self, df)?))
    }
}

/// A decision tree regression model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the cached server model until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct DecisionTreeRegressionModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

ml_params! {
    DecisionTreeRegressionModel {
        cache_node_ids -> bool = |this| this.params.bool_or("cacheNodeIds", false) =>
            "cacheNodeIds";
        checkpoint_interval -> i32 = |this| this.params.int_or("checkpointInterval", 10) =>
            "checkpointInterval";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        impurity -> &str = |this| this.params.string_or("impurity", "variance") => "impurity";
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        set_leaf_col(value: &str) => "leafCol", set_param_string;
        leaf_col -> &str = |this| this.params.string_or("leafCol", "");
        max_bins -> i32 = |this| this.params.int_or("maxBins", 32) => "maxBins";
        max_depth -> i32 = |this| this.params.int_or("maxDepth", 5) => "maxDepth";
        max_memory_in_mb -> i32 = |this| this.params.int_or("maxMemoryInMB", 256) =>
            "maxMemoryInMB";
        min_info_gain -> f64 = |this| this.params.double_or("minInfoGain", 0.0) => "minInfoGain";
        min_instances_per_node -> i32 = |this| this.params.int_or("minInstancesPerNode", 1) =>
            "minInstancesPerNode";
        min_weight_fraction_per_node -> f64 = |this| this.params.double_or(
            "minWeightFractionPerNode", 0.0) => "minWeightFractionPerNode";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.regression.DecisionTreeRegressionModel")) => "seed";
        set_variance_col(value: &str) => "varianceCol", set_param_string;
        variance_col -> Option<&str> = |this| this.params.string_opt("varianceCol");
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl Transformer for DecisionTreeRegressionModel {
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

impl Model for DecisionTreeRegressionModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}
/// Random forest regression using Spark's JVM implementation and ML vector features.
///
/// Supports continuous numeric labels. Unset parameters use Spark's defaults. Without a
/// seed, the sampling uses the server's default seed (the Java hash of the class name, which
/// the client does not send, as PySpark does not send its default), so fits are reproducible;
/// set a seed to draw other samples.
#[derive(Debug, Clone)]
pub struct RandomForestRegressor {
    operator: MlOperator,
    params: Params,
}

impl RandomForestRegressor {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.regression.RandomForestRegressor",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<RandomForestRegressionModel> {
        let cached = CachedModel::from_info(&info, session, "RandomForestRegressor")?;
        Ok(RandomForestRegressionModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.regression.RandomForestRegressionModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

ml_params! {
    RandomForestRegressor {
        set_bootstrap(value: bool) => "bootstrap", set_param_bool;
        bootstrap -> bool = |this| this.params.bool_or("bootstrap", true);
        set_cache_node_ids(value: bool) => "cacheNodeIds", set_param_bool;
        cache_node_ids -> bool = |this| this.params.bool_or("cacheNodeIds", false);
        set_checkpoint_interval(value: i32) => "checkpointInterval", set_param_int32;
        checkpoint_interval -> i32 = |this| this.params.int_or("checkpointInterval", 10);
        set_feature_subset_strategy(value: &str) => "featureSubsetStrategy", set_param_string;
        feature_subset_strategy -> &str = |this| this.params.string_or("featureSubsetStrategy",
            "auto");
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_impurity(value: &str) => "impurity", set_param_string;
        impurity -> &str = |this| this.params.string_or("impurity", "variance");
        set_label_col(value: &str) => "labelCol", set_param_string;
        label_col -> &str = |this| this.params.string_or("labelCol", "label");
        set_leaf_col(value: &str) => "leafCol", set_param_string;
        leaf_col -> &str = |this| this.params.string_or("leafCol", "");
        set_max_bins(value: i32) => "maxBins", set_param_int32;
        max_bins -> i32 = |this| this.params.int_or("maxBins", 32);
        set_max_depth(value: i32) => "maxDepth", set_param_int32;
        max_depth -> i32 = |this| this.params.int_or("maxDepth", 5);
        set_max_memory_in_mb(value: i32) => "maxMemoryInMB", set_param_int32;
        max_memory_in_mb -> i32 = |this| this.params.int_or("maxMemoryInMB", 256);
        set_min_info_gain(value: f64) => "minInfoGain", set_param_double;
        min_info_gain -> f64 = |this| this.params.double_or("minInfoGain", 0.0);
        set_min_instances_per_node(value: i32) => "minInstancesPerNode", set_param_int32;
        min_instances_per_node -> i32 = |this| this.params.int_or("minInstancesPerNode", 1);
        set_min_weight_fraction_per_node(value: f64) => "minWeightFractionPerNode",
            set_param_double;
        min_weight_fraction_per_node -> f64 = |this| this.params.double_or(
            "minWeightFractionPerNode", 0.0);
        set_num_trees(value: i32) => "numTrees", set_param_int32;
        num_trees -> i32 = |this| this.params.int_or("numTrees", 20);
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.regression.RandomForestRegressor"));
        set_subsampling_rate(value: f64) => "subsamplingRate", set_param_double;
        subsampling_rate -> f64 = |this| this.params.double_or("subsamplingRate", 1.0);
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl Default for RandomForestRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(RandomForestRegressor, RandomForestRegressionModel);

impl Estimator for RandomForestRegressor {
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
        Ok(Box::new(RandomForestRegressor::fit(self, df)?))
    }
}

/// A random forest regression model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the cached server model until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct RandomForestRegressionModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

ml_params! {
    RandomForestRegressionModel {
        bootstrap -> bool = |this| this.params.bool_or("bootstrap", true) => "bootstrap";
        cache_node_ids -> bool = |this| this.params.bool_or("cacheNodeIds", false) =>
            "cacheNodeIds";
        checkpoint_interval -> i32 = |this| this.params.int_or("checkpointInterval", 10) =>
            "checkpointInterval";
        feature_subset_strategy -> &str = |this| this.params.string_or("featureSubsetStrategy",
            "auto") => "featureSubsetStrategy";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        impurity -> &str = |this| this.params.string_or("impurity", "variance") => "impurity";
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        set_leaf_col(value: &str) => "leafCol", set_param_string;
        leaf_col -> &str = |this| this.params.string_or("leafCol", "");
        max_bins -> i32 = |this| this.params.int_or("maxBins", 32) => "maxBins";
        max_depth -> i32 = |this| this.params.int_or("maxDepth", 5) => "maxDepth";
        max_memory_in_mb -> i32 = |this| this.params.int_or("maxMemoryInMB", 256) =>
            "maxMemoryInMB";
        min_info_gain -> f64 = |this| this.params.double_or("minInfoGain", 0.0) => "minInfoGain";
        min_instances_per_node -> i32 = |this| this.params.int_or("minInstancesPerNode", 1) =>
            "minInstancesPerNode";
        min_weight_fraction_per_node -> f64 = |this| this.params.double_or(
            "minWeightFractionPerNode", 0.0) => "minWeightFractionPerNode";
        num_trees -> i32 = |this| this.params.int_or("numTrees", 20) => "numTrees";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.regression.RandomForestRegressionModel")) => "seed";
        subsampling_rate -> f64 = |this| this.params.double_or("subsamplingRate", 1.0) =>
            "subsamplingRate";
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl Transformer for RandomForestRegressionModel {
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

impl Model for RandomForestRegressionModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

const DECISION_TREE_REGRESSOR: &str = "org.apache.spark.ml.regression.DecisionTreeRegressor";
const DECISION_TREE_REGRESSION_MODEL: &str =
    "org.apache.spark.ml.regression.DecisionTreeRegressionModel";
const RANDOM_FOREST_REGRESSOR: &str = "org.apache.spark.ml.regression.RandomForestRegressor";
const RANDOM_FOREST_REGRESSION_MODEL: &str =
    "org.apache.spark.ml.regression.RandomForestRegressionModel";
const GBT_REGRESSOR: &str = "org.apache.spark.ml.regression.GBTRegressor";
const GBT_REGRESSION_MODEL: &str = "org.apache.spark.ml.regression.GBTRegressionModel";

impl DecisionTreeRegressor {
    /// Fit the decision tree of `df`, as PySpark's `fit` returns a `DecisionTreeRegressionModel`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<DecisionTreeRegressionModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        self.model_from_info(info, &df.session)
    }

    /// The estimator saved at `path`, as `DecisionTreeRegressor.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(
            session,
            DECISION_TREE_REGRESSOR,
            OperatorType::Estimator,
            path,
        )?;
        Ok(Self { operator, params })
    }
}

impl DecisionTreeRegressionModel {
    /// The tree of the server-side object `ml_ref`, of the params `params` and of a new uid, as
    /// PySpark's `DecisionTreeRegressionModel(RemoteModelRef(id))` of a tree of an ensemble (whose
    /// params are its defaults).
    pub(crate) fn from_ml_ref(ml_ref: MlRef, params: Params) -> Self {
        Self {
            operator: MlOperator::new(DECISION_TREE_REGRESSION_MODEL, OperatorType::Model),
            params,
            cached: ml_ref,
        }
    }

    /// The model saved at `path`, as `DecisionTreeRegressionModel.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (cached, operator, params) = read_model(session, DECISION_TREE_REGRESSION_MODEL, path)?;
        Ok(Self {
            operator,
            params,
            cached,
        })
    }
}

impl PredictionModel for DecisionTreeRegressionModel {}

impl DecisionTreeModel for DecisionTreeRegressionModel {}

impl RandomForestRegressor {
    /// Fit the random forest of `df`, as PySpark's `fit` returns a `RandomForestRegressionModel`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<RandomForestRegressionModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        self.model_from_info(info, &df.session)
    }

    /// The estimator saved at `path`, as `RandomForestRegressor.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(
            session,
            RANDOM_FOREST_REGRESSOR,
            OperatorType::Estimator,
            path,
        )?;
        Ok(Self { operator, params })
    }
}

impl RandomForestRegressionModel {
    /// The model saved at `path`, as `RandomForestRegressionModel.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (cached, operator, params) = read_model(session, RANDOM_FOREST_REGRESSION_MODEL, path)?;
        Ok(Self {
            operator,
            params,
            cached,
        })
    }
}

impl PredictionModel for RandomForestRegressionModel {}

impl TreeEnsembleModel for RandomForestRegressionModel {
    type Tree = DecisionTreeRegressionModel;

    fn tree_of(&self, tree: MlRef) -> DecisionTreeRegressionModel {
        DecisionTreeRegressionModel::from_ml_ref(tree, Params::new())
    }
}

impl GBTRegressor {
    /// Fit the gradient-boosted trees of `df`, as PySpark's `fit` returns a `GBTRegressionModel`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<GBTRegressionModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        self.model_from_info(info, &df.session)
    }

    /// The estimator saved at `path`, as `GBTRegressor.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) =
            read_operator(session, GBT_REGRESSOR, OperatorType::Estimator, path)?;
        Ok(Self { operator, params })
    }
}

impl GBTRegressionModel {
    /// The error of the model of `dataset` after each boosting iteration, of the loss `loss`
    /// ("squared" or "absolute"), as `GBTRegressionModel.evaluateEachIteration` of PySpark.
    pub fn evaluate_each_iteration(&self, dataset: &DataFrame, loss: &str) -> Result<Vec<f64>> {
        let args = vec![
            FetchArg::Input(dataset.clone()),
            FetchArg::Value(MlValue::String(loss.to_string())),
        ];
        let value = fetch_value(&self.model_target()?, "evaluateEachIteration", args)?;
        as_f64s("evaluateEachIteration", value)
    }

    /// The model saved at `path`, as `GBTRegressionModel.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (cached, operator, params) = read_model(session, GBT_REGRESSION_MODEL, path)?;
        Ok(Self {
            operator,
            params,
            cached,
        })
    }
}

impl PredictionModel for GBTRegressionModel {}

impl TreeEnsembleModel for GBTRegressionModel {
    type Tree = DecisionTreeRegressionModel;

    fn tree_of(&self, tree: MlRef) -> DecisionTreeRegressionModel {
        DecisionTreeRegressionModel::from_ml_ref(tree, Params::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    #[test]
    fn gbt_regressor_getters_follow_defaults_builders_and_mutable_params() {
        let mut tree = GBTRegressor::default();
        assert_eq!(tree.features_col(), "features");
        assert_eq!(tree.label_col(), "label");
        assert_eq!(tree.prediction_col(), "prediction");
        assert_eq!(tree.max_depth(), 5);
        assert_eq!(tree.max_bins(), 32);
        assert_eq!(tree.min_instances_per_node(), 1);
        assert_eq!(tree.min_info_gain(), 0.0);
        assert_eq!(tree.max_memory_in_mb(), 256);
        assert!(!tree.cache_node_ids());
        assert_eq!(tree.checkpoint_interval(), 10);
        assert_eq!(tree.impurity(), "variance");
        assert_eq!(tree.feature_subset_strategy(), "all");
        assert_eq!(
            tree.seed(),
            java_string_hash("org.apache.spark.ml.regression.GBTRegressor")
        );
        assert_eq!(tree.subsampling_rate(), 1.0);
        assert_eq!(tree.leaf_col(), "");
        assert_eq!(tree.min_weight_fraction_per_node(), 0.0);
        assert_eq!(tree.weight_col(), None);
        assert_eq!(tree.loss_type(), "squared");
        assert_eq!(tree.max_iter(), 20);
        assert_eq!(tree.step_size(), 0.1);
        assert_eq!(tree.validation_tol(), 0.01);
        assert_eq!(tree.validation_indicator_col(), None);
        let mut built = GBTRegressor::new()
            .set_features_col("input")
            .set_label_col("target")
            .set_prediction_col("value")
            .set_max_depth(3)
            .set_max_bins(16)
            .set_min_instances_per_node(2)
            .set_min_info_gain(0.01)
            .set_max_memory_in_mb(64)
            .set_cache_node_ids(true)
            .set_checkpoint_interval(-1)
            .set_impurity("variance")
            .set_feature_subset_strategy("sqrt")
            .set_seed(1_i64 << 33)
            .set_subsampling_rate(0.75)
            .set_leaf_col("leaves")
            .set_min_weight_fraction_per_node(0.1)
            .set_weight_col("weight")
            .set_loss_type("absolute")
            .set_max_iter(4)
            .set_step_size(0.2)
            .set_validation_tol(0.05)
            .set_validation_indicator_col("validation");
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("featuresCol", "input");
        assert_eq!(tree.features_col(), "input");
        assert_eq!(built.features_col(), tree.features_col());
        *tree.params_mut() = tree.params().clone().set_param_string("labelCol", "target");
        assert_eq!(tree.label_col(), "target");
        assert_eq!(built.label_col(), tree.label_col());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("predictionCol", "value");
        assert_eq!(tree.prediction_col(), "value");
        assert_eq!(built.prediction_col(), tree.prediction_col());
        *tree.params_mut() = tree.params().clone().set_param_int32("maxDepth", 3);
        assert_eq!(tree.max_depth(), 3);
        assert_eq!(built.max_depth(), tree.max_depth());
        *tree.params_mut() = tree.params().clone().set_param_int32("maxBins", 16);
        assert_eq!(tree.max_bins(), 16);
        assert_eq!(built.max_bins(), tree.max_bins());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_int32("minInstancesPerNode", 2);
        assert_eq!(tree.min_instances_per_node(), 2);
        assert_eq!(
            built.min_instances_per_node(),
            tree.min_instances_per_node()
        );
        *tree.params_mut() = tree.params().clone().set_param_double("minInfoGain", 0.01);
        assert_eq!(tree.min_info_gain(), 0.01);
        assert_eq!(built.min_info_gain(), tree.min_info_gain());
        *tree.params_mut() = tree.params().clone().set_param_int32("maxMemoryInMB", 64);
        assert_eq!(tree.max_memory_in_mb(), 64);
        assert_eq!(built.max_memory_in_mb(), tree.max_memory_in_mb());
        *tree.params_mut() = tree.params().clone().set_param_bool("cacheNodeIds", true);
        assert!(tree.cache_node_ids());
        assert_eq!(built.cache_node_ids(), tree.cache_node_ids());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_int32("checkpointInterval", -1);
        assert_eq!(tree.checkpoint_interval(), -1);
        assert_eq!(built.checkpoint_interval(), tree.checkpoint_interval());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("impurity", "variance");
        assert_eq!(tree.impurity(), "variance");
        assert_eq!(built.impurity(), tree.impurity());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("featureSubsetStrategy", "sqrt");
        assert_eq!(tree.feature_subset_strategy(), "sqrt");
        assert_eq!(
            built.feature_subset_strategy(),
            tree.feature_subset_strategy()
        );
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_int_narrow("seed", 1_i64 << 33);
        assert_eq!(tree.seed(), 1_i64 << 33);
        assert_eq!(built.seed(), tree.seed());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_double("subsamplingRate", 0.75);
        assert_eq!(tree.subsampling_rate(), 0.75);
        assert_eq!(built.subsampling_rate(), tree.subsampling_rate());
        *tree.params_mut() = tree.params().clone().set_param_string("leafCol", "leaves");
        assert_eq!(tree.leaf_col(), "leaves");
        assert_eq!(built.leaf_col(), tree.leaf_col());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_double("minWeightFractionPerNode", 0.1);
        assert_eq!(tree.min_weight_fraction_per_node(), 0.1);
        assert_eq!(
            built.min_weight_fraction_per_node(),
            tree.min_weight_fraction_per_node()
        );
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("weightCol", "weight");
        assert_eq!(tree.weight_col(), Some("weight"));
        assert_eq!(built.weight_col(), tree.weight_col());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("lossType", "absolute");
        assert_eq!(tree.loss_type(), "absolute");
        assert_eq!(built.loss_type(), tree.loss_type());
        *tree.params_mut() = tree.params().clone().set_param_int32("maxIter", 4);
        assert_eq!(tree.max_iter(), 4);
        assert_eq!(built.max_iter(), tree.max_iter());
        *tree.params_mut() = tree.params().clone().set_param_double("stepSize", 0.2);
        assert_eq!(tree.step_size(), 0.2);
        assert_eq!(built.step_size(), tree.step_size());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_double("validationTol", 0.05);
        assert_eq!(tree.validation_tol(), 0.05);
        assert_eq!(built.validation_tol(), tree.validation_tol());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("validationIndicatorCol", "validation");
        assert_eq!(tree.validation_indicator_col(), Some("validation"));
        assert_eq!(
            built.validation_indicator_col(),
            tree.validation_indicator_col()
        );
        assert_eq!(tree.params().to_proto(), built.params().to_proto());
        assert!(built.operator_mut().uid.starts_with("GBTRegressor_"));
    }

    #[test]
    fn gbt_regressor_validates_fitted_references_and_model_metadata() {
        let session = offline_session();
        let estimator = GBTRegressor::default().set_prediction_col("class");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.regression.GBTRegressor"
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
                    id: "trained-gbt-regressor".into(),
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
            "org.apache.spark.ml.regression.GBTRegressionModel"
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
                    id: "trained-gbt-regressor".into()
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

    #[test]
    fn decision_tree_regressor_getters_follow_defaults_builders_and_mutable_params() {
        let mut tree = DecisionTreeRegressor::default();
        assert_eq!(tree.features_col(), "features");
        assert_eq!(tree.label_col(), "label");
        assert_eq!(tree.prediction_col(), "prediction");
        assert_eq!(tree.max_depth(), 5);
        assert_eq!(tree.max_bins(), 32);
        assert_eq!(tree.min_instances_per_node(), 1);
        assert_eq!(tree.min_info_gain(), 0.0);
        assert_eq!(tree.max_memory_in_mb(), 256);
        assert!(!tree.cache_node_ids());
        assert_eq!(tree.checkpoint_interval(), 10);
        assert_eq!(tree.impurity(), "variance");
        assert_eq!(
            tree.seed(),
            java_string_hash("org.apache.spark.ml.regression.DecisionTreeRegressor")
        );
        assert_eq!(tree.variance_col(), None);
        assert_eq!(tree.weight_col(), None);
        assert_eq!(tree.leaf_col(), "");
        assert_eq!(tree.min_weight_fraction_per_node(), 0.0);
        let mut built = DecisionTreeRegressor::new()
            .set_features_col("input")
            .set_label_col("target")
            .set_prediction_col("value")
            .set_max_depth(3)
            .set_max_bins(16)
            .set_min_instances_per_node(2)
            .set_min_info_gain(0.01)
            .set_max_memory_in_mb(64)
            .set_cache_node_ids(true)
            .set_checkpoint_interval(-1)
            .set_impurity("variance")
            .set_seed(1_i64 << 33)
            .set_variance_col("uncertainty")
            .set_weight_col("weight")
            .set_leaf_col("leaf")
            .set_min_weight_fraction_per_node(0.1);
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("featuresCol", "input");
        assert_eq!(tree.features_col(), "input");
        assert_eq!(built.features_col(), tree.features_col());
        *tree.params_mut() = tree.params().clone().set_param_string("labelCol", "target");
        assert_eq!(tree.label_col(), "target");
        assert_eq!(built.label_col(), tree.label_col());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("predictionCol", "value");
        assert_eq!(tree.prediction_col(), "value");
        assert_eq!(built.prediction_col(), tree.prediction_col());
        *tree.params_mut() = tree.params().clone().set_param_int32("maxDepth", 3);
        assert_eq!(tree.max_depth(), 3);
        assert_eq!(built.max_depth(), tree.max_depth());
        *tree.params_mut() = tree.params().clone().set_param_int32("maxBins", 16);
        assert_eq!(tree.max_bins(), 16);
        assert_eq!(built.max_bins(), tree.max_bins());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_int32("minInstancesPerNode", 2);
        assert_eq!(tree.min_instances_per_node(), 2);
        assert_eq!(
            built.min_instances_per_node(),
            tree.min_instances_per_node()
        );
        *tree.params_mut() = tree.params().clone().set_param_double("minInfoGain", 0.01);
        assert_eq!(tree.min_info_gain(), 0.01);
        assert_eq!(built.min_info_gain(), tree.min_info_gain());
        *tree.params_mut() = tree.params().clone().set_param_int32("maxMemoryInMB", 64);
        assert_eq!(tree.max_memory_in_mb(), 64);
        assert_eq!(built.max_memory_in_mb(), tree.max_memory_in_mb());
        *tree.params_mut() = tree.params().clone().set_param_bool("cacheNodeIds", true);
        assert!(tree.cache_node_ids());
        assert_eq!(built.cache_node_ids(), tree.cache_node_ids());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_int32("checkpointInterval", -1);
        assert_eq!(tree.checkpoint_interval(), -1);
        assert_eq!(built.checkpoint_interval(), tree.checkpoint_interval());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("impurity", "variance");
        assert_eq!(tree.impurity(), "variance");
        assert_eq!(built.impurity(), tree.impurity());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_int_narrow("seed", 1_i64 << 33);
        assert_eq!(tree.seed(), 1_i64 << 33);
        assert_eq!(built.seed(), tree.seed());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("varianceCol", "uncertainty");
        assert_eq!(tree.variance_col(), Some("uncertainty"));
        assert_eq!(built.variance_col(), tree.variance_col());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("weightCol", "weight");
        assert_eq!(tree.weight_col(), Some("weight"));
        assert_eq!(built.weight_col(), tree.weight_col());
        *tree.params_mut() = tree.params().clone().set_param_string("leafCol", "leaf");
        assert_eq!(tree.leaf_col(), "leaf");
        assert_eq!(built.leaf_col(), tree.leaf_col());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_double("minWeightFractionPerNode", 0.1);
        assert_eq!(tree.min_weight_fraction_per_node(), 0.1);
        assert_eq!(
            built.min_weight_fraction_per_node(),
            tree.min_weight_fraction_per_node()
        );
        assert_eq!(tree.params().to_proto(), built.params().to_proto());
        assert!(built
            .operator_mut()
            .uid
            .starts_with("DecisionTreeRegressor_"));
    }

    #[test]
    fn decision_tree_regressor_validates_fitted_references_and_model_metadata() {
        let session = offline_session();
        let estimator = DecisionTreeRegressor::default().set_prediction_col("value");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.regression.DecisionTreeRegressor"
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
                    id: "trained-decision-tree-regressor".into(),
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
            "org.apache.spark.ml.regression.DecisionTreeRegressionModel"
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
                    id: "trained-decision-tree-regressor".into()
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

    #[test]
    fn random_forest_regressor_validates_fitted_references_and_model_metadata() {
        let session = offline_session();
        let estimator = RandomForestRegressor::default().set_prediction_col("value");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.regression.RandomForestRegressor"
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
                    id: "trained-random-forest-regressor".into(),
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
            "org.apache.spark.ml.regression.RandomForestRegressionModel"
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
                    id: "trained-random-forest-regressor".into()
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
