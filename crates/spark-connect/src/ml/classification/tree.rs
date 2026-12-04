// SPDX-License-Identifier: Apache-2.0
//! Decision tree, random forest and gradient-boosted classifiers, fitted models and forest summaries.
//!
//! A random forest's and a gradient-boosted model's trees are server-side objects of their own
//! ([`TreeEnsembleModel::tree_of`]). A fit of a random forest sets its training summary to the
//! `<model>.summary` object, with the training dataset itself (as PySpark's `_summary_dataset`
//! returns it), from which the server recreates the summary when it has lost it.

#[cfg(test)]
mod golden_tests;

use spark_connect_core::error::Result;

use super::{
    BinaryClassificationSummary, ClassificationModel, ClassificationSummary, MlSummary,
    ProbabilisticClassificationModel, TrainingSummary,
};
use crate::dataframe::DataFrame;
use crate::ml::regression::summary_or_error;
use crate::ml::tree_api::{as_f64s, fetch_value};
use crate::ml::{
    fetch, fit_via_command, java_string_hash, read_model, read_operator, CachedModel,
    DecisionTreeModel, DecisionTreeRegressionModel, Estimator, FetchArg, MlOperator, MlRef,
    MlTarget, Model, OperatorType, Params, PredictionModel, Transformer, TreeEnsembleModel,
};
use crate::SparkSession;
use spark_connect_proto as proto;

/// Decision tree classification using Spark's JVM implementation and ML vector features.
///
/// Supports binary and multiclass labels. Unset parameters use Spark's defaults. A single
/// tree samples its rows to find split candidates only when there are more than
/// max(maxBins^2, 10000) rows; the seed picks that sample, or else the server's default
/// seed (the Java hash of the class name, which the client does not send, as PySpark does not
/// send its default), so fits are reproducible. Equal-gain splits are chosen deterministically,
/// so the seed does not break ties.
#[derive(Debug, Clone)]
pub struct DecisionTreeClassifier {
    pub(super) operator: MlOperator,
    pub(super) params: Params,
}

impl DecisionTreeClassifier {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.classification.DecisionTreeClassifier",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<DecisionTreeClassificationModel> {
        let cached = CachedModel::from_info(&info, session, "DecisionTreeClassifier")?;
        Ok(DecisionTreeClassificationModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.classification.DecisionTreeClassificationModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

impl Default for DecisionTreeClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(DecisionTreeClassifier, DecisionTreeClassificationModel);

impl Estimator for DecisionTreeClassifier {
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
        Ok(Box::new(self.fit(df)?))
    }
}

/// A decision tree classification model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the cached server model until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct DecisionTreeClassificationModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

impl Transformer for DecisionTreeClassificationModel {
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

impl Model for DecisionTreeClassificationModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

/// Gradient-boosted binary classification using Spark's JVM implementation and ML vectors.
///
/// Labels must be 0 or 1. Unset parameters use Spark's defaults. A seed controls row sampling
/// for split candidates and subsampling, and feature sampling when a subset is requested.
#[derive(Debug, Clone)]
pub struct GBTClassifier {
    pub(super) operator: MlOperator,
    pub(super) params: Params,
}

impl GBTClassifier {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.classification.GBTClassifier",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    /// Relative improvement tolerance for validation-set early stopping.
    pub fn set_validation_tol(mut self, value: f64) -> Self {
        self.params = self.params.set_param_double("validationTol", value);
        self
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<GBTClassificationModel> {
        let cached = CachedModel::from_info(&info, session, "GBTClassifier")?;
        Ok(GBTClassificationModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.classification.GBTClassificationModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

impl Default for GBTClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(GBTClassifier, GBTClassificationModel);

impl Estimator for GBTClassifier {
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
        Ok(Box::new(self.fit(df)?))
    }
}

/// A gradient-boosted classification model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the cached server model until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct GBTClassificationModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

impl Transformer for GBTClassificationModel {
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

impl Model for GBTClassificationModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

/// Random forest classification using Spark's JVM implementation and ML vector features.
///
/// Supports binary and multiclass labels. Unset parameters use Spark's defaults. Without a
/// seed, the sampling uses the server's default seed (the Java hash of the class name, which
/// the client does not send, as PySpark does not send its default), so fits are reproducible;
/// set a seed to draw other samples.
#[derive(Debug, Clone)]
pub struct RandomForestClassifier {
    pub(super) operator: MlOperator,
    pub(super) params: Params,
}

impl RandomForestClassifier {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.classification.RandomForestClassifier",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<RandomForestClassificationModel> {
        let cached = CachedModel::from_info(&info, session, "RandomForestClassifier")?;
        Ok(RandomForestClassificationModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.classification.RandomForestClassificationModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
            training_summary: None,
        })
    }
}

impl Default for RandomForestClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(RandomForestClassifier, RandomForestClassificationModel);

impl Estimator for RandomForestClassifier {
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
        Ok(Box::new(self.fit(df)?))
    }
}

/// A random forest classification model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the cached server model until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct RandomForestClassificationModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
    /// The target of the training summary (`<model>.summary`), which a fit sets with the transform
    /// of its training dataset, so that the server can recreate the summary; None otherwise.
    training_summary: Option<MlTarget>,
}

impl Transformer for RandomForestClassificationModel {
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

impl Model for RandomForestClassificationModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
    training_summary_parts!(training_summary);
}

const DECISION_TREE_CLASSIFIER: &str = "org.apache.spark.ml.classification.DecisionTreeClassifier";
const DECISION_TREE_MODEL: &str =
    "org.apache.spark.ml.classification.DecisionTreeClassificationModel";
const GBT_CLASSIFIER: &str = "org.apache.spark.ml.classification.GBTClassifier";
const GBT_MODEL: &str = "org.apache.spark.ml.classification.GBTClassificationModel";
const RANDOM_FOREST_CLASSIFIER: &str = "org.apache.spark.ml.classification.RandomForestClassifier";
const RANDOM_FOREST_MODEL: &str =
    "org.apache.spark.ml.classification.RandomForestClassificationModel";

/// The impurities of a classification tree (`_TreeClassifierParams.supportedImpurities`).
const CLASSIFIER_IMPURITIES: &[&str] = &["entropy", "gini"];
/// The impurity of a gradient-boosted tree (`_HasVarianceImpurity.supportedImpurities`).
const VARIANCE_IMPURITY: &[&str] = &["variance"];
/// The strategies of the features of each tree of an ensemble
/// (`_TreeEnsembleParams.supportedFeatureSubsetStrategies`).
const FEATURE_SUBSET_STRATEGIES: &[&str] = &["auto", "all", "onethird", "sqrt", "log2"];
/// The loss types of a gradient-boosted classifier (`_GBTClassifierParams.supportedLossTypes`).
const LOSS_TYPES: &[&str] = &["logistic"];

// The estimators: the typed fit, the persistence and the client-side lists of PySpark.

ml_params! {
    DecisionTreeClassifier {
        set_cache_node_ids(value: bool) => "cacheNodeIds", set_param_bool;
        cache_node_ids -> bool = |this| this.params.bool_or("cacheNodeIds", false);
        set_checkpoint_interval(value: i32) => "checkpointInterval", set_param_int32;
        checkpoint_interval -> i32 = |this| this.params.int_or("checkpointInterval", 10);
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_impurity(value: &str) => "impurity", set_param_string;
        impurity -> &str = |this| this.params.string_or("impurity", "gini");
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
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        set_prune_tree(value: bool) => "pruneTree", set_param_bool;
        prune_tree -> bool = |this| this.params.bool_or("pruneTree", true);
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str = |this| this.params.string_or("rawPredictionCol",
            "rawPrediction");
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.classification.DecisionTreeClassifier"));
        set_thresholds(value: impl IntoIterator<Item = f64>) => "thresholds",
            set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl DecisionTreeClassifier {
    /// Fit the decision tree classification model of `df` (`fit`), typed.
    pub fn fit(&mut self, df: &DataFrame) -> Result<DecisionTreeClassificationModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        self.model_from_info(info, &df.session)
    }

    /// The estimator that `path` was saved with (`DecisionTreeClassifier.load`).
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(
            session,
            DECISION_TREE_CLASSIFIER,
            OperatorType::Estimator,
            path,
        )?;
        Ok(Self { operator, params })
    }

    /// The impurities that the tree supports (`supportedImpurities`).
    pub fn supported_impurities(&self) -> &'static [&'static str] {
        CLASSIFIER_IMPURITIES
    }
}

ml_params! {
    RandomForestClassifier {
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
        impurity -> &str = |this| this.params.string_or("impurity", "gini");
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
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        set_prune_tree(value: bool) => "pruneTree", set_param_bool;
        prune_tree -> bool = |this| this.params.bool_or("pruneTree", true);
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str = |this| this.params.string_or("rawPredictionCol",
            "rawPrediction");
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.classification.RandomForestClassifier"));
        set_subsampling_rate(value: f64) => "subsamplingRate", set_param_double;
        subsampling_rate -> f64 = |this| this.params.double_or("subsamplingRate", 1.0);
        set_thresholds(value: impl IntoIterator<Item = f64>) => "thresholds",
            set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl RandomForestClassifier {
    /// Fit the random forest classification model of `df` (`fit`), typed. Its training summary
    /// is the summary of its `<model>.summary` object, which the server recreates from `df`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<RandomForestClassificationModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        let mut model = self.model_from_info(info, &df.session)?;
        model.training_summary = Some(
            MlTarget::object(&model.cached)
                .child("summary")
                .with_summary_dataset(df),
        );
        Ok(model)
    }

    /// The estimator that `path` was saved with (`RandomForestClassifier.load`).
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(
            session,
            RANDOM_FOREST_CLASSIFIER,
            OperatorType::Estimator,
            path,
        )?;
        Ok(Self { operator, params })
    }

    /// The strategies of the features of each tree (`supportedFeatureSubsetStrategies`).
    pub fn supported_feature_subset_strategies(&self) -> &'static [&'static str] {
        FEATURE_SUBSET_STRATEGIES
    }

    /// The impurities that the trees support (`supportedImpurities`).
    pub fn supported_impurities(&self) -> &'static [&'static str] {
        CLASSIFIER_IMPURITIES
    }
}

ml_params! {
    GBTClassifier {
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
        loss_type -> &str = |this| this.params.string_or("lossType", "logistic");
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
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str = |this| this.params.string_or("rawPredictionCol",
            "rawPrediction");
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.classification.GBTClassifier"));
        set_step_size(value: f64) => "stepSize", set_param_double;
        step_size -> f64 = |this| this.params.double_or("stepSize", 0.1);
        set_subsampling_rate(value: f64) => "subsamplingRate", set_param_double;
        subsampling_rate -> f64 = |this| this.params.double_or("subsamplingRate", 1.0);
        set_thresholds(value: impl IntoIterator<Item = f64>) => "thresholds",
            set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        set_validation_indicator_col(value: &str) => "validationIndicatorCol", set_param_string;
        validation_indicator_col -> Option<&str> = |this| this.params.string_opt(
            "validationIndicatorCol");
        validation_tol -> f64 = |this| this.params.double_or("validationTol", 0.01) =>
            "validationTol";
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl GBTClassifier {
    /// Fit the gradient-boosted classification model of `df` (`fit`), typed.
    pub fn fit(&mut self, df: &DataFrame) -> Result<GBTClassificationModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        self.model_from_info(info, &df.session)
    }

    /// The estimator that `path` was saved with (`GBTClassifier.load`).
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) =
            read_operator(session, GBT_CLASSIFIER, OperatorType::Estimator, path)?;
        Ok(Self { operator, params })
    }

    /// The strategies of the features of each tree (`supportedFeatureSubsetStrategies`).
    pub fn supported_feature_subset_strategies(&self) -> &'static [&'static str] {
        FEATURE_SUBSET_STRATEGIES
    }

    /// The impurity that the trees support (`supportedImpurities`).
    pub fn supported_impurities(&self) -> &'static [&'static str] {
        VARIANCE_IMPURITY
    }

    /// The loss types that the classifier supports (`supportedLossTypes`).
    pub fn supported_loss_types(&self) -> &'static [&'static str] {
        LOSS_TYPES
    }
}

// The decision tree classification model.

ml_params! {
    DecisionTreeClassificationModel {
        cache_node_ids -> bool = |this| this.params.bool_or("cacheNodeIds", false) =>
            "cacheNodeIds";
        checkpoint_interval -> i32 = |this| this.params.int_or("checkpointInterval", 10) =>
            "checkpointInterval";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        impurity -> &str = |this| this.params.string_or("impurity", "gini") => "impurity";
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
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        prune_tree -> bool = |this| this.params.bool_or("pruneTree", true) => "pruneTree";
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str = |this| this.params.string_or("rawPredictionCol",
            "rawPrediction");
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.classification.DecisionTreeClassificationModel")) => "seed";
        set_thresholds(value: impl IntoIterator<Item = f64>) => "thresholds",
            set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl DecisionTreeClassificationModel {
    /// The model of the server-side object `ml_ref`, with the params `params`, which the trees of
    /// a forest are built of. It has a new uid.
    pub(crate) fn from_ml_ref(ml_ref: MlRef, params: Params) -> Self {
        Self {
            operator: MlOperator::new(DECISION_TREE_MODEL, OperatorType::Model),
            params,
            cached: ml_ref,
        }
    }

    /// The model that `path` was saved with (`DecisionTreeClassificationModel.load`).
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (object, operator, params) = read_model(session, DECISION_TREE_MODEL, path)?;
        Ok(Self {
            operator,
            ..Self::from_ml_ref(object, params)
        })
    }

    /// The impurities that the tree supports (`supportedImpurities`).
    pub fn supported_impurities(&self) -> &'static [&'static str] {
        CLASSIFIER_IMPURITIES
    }
}

impl DecisionTreeModel for DecisionTreeClassificationModel {}

impl ClassificationModel for DecisionTreeClassificationModel {}

impl ProbabilisticClassificationModel for DecisionTreeClassificationModel {}

impl PredictionModel for DecisionTreeClassificationModel {}

// The random forest classification model and its summaries.

ml_params! {
    RandomForestClassificationModel {
        bootstrap -> bool = |this| this.params.bool_or("bootstrap", true) => "bootstrap";
        cache_node_ids -> bool = |this| this.params.bool_or("cacheNodeIds", false) =>
            "cacheNodeIds";
        checkpoint_interval -> i32 = |this| this.params.int_or("checkpointInterval", 10) =>
            "checkpointInterval";
        feature_subset_strategy -> &str = |this| this.params.string_or("featureSubsetStrategy",
            "auto") => "featureSubsetStrategy";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        impurity -> &str = |this| this.params.string_or("impurity", "gini") => "impurity";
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
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        prune_tree -> bool = |this| this.params.bool_or("pruneTree", true) => "pruneTree";
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str = |this| this.params.string_or("rawPredictionCol",
            "rawPrediction");
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.classification.RandomForestClassificationModel")) => "seed";
        subsampling_rate -> f64 = |this| this.params.double_or("subsamplingRate", 1.0) =>
            "subsamplingRate";
        set_thresholds(value: impl IntoIterator<Item = f64>) => "thresholds",
            set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl RandomForestClassificationModel {
    /// The model of the server-side object `ml_ref`, with the params `params`. It has a new uid
    /// and no training summary.
    pub(crate) fn from_ml_ref(ml_ref: MlRef, params: Params) -> Self {
        Self {
            operator: MlOperator::new(RANDOM_FOREST_MODEL, OperatorType::Model),
            params,
            cached: ml_ref,
            training_summary: None,
        }
    }

    /// The model that `path` was saved with (`RandomForestClassificationModel.load`). It has no
    /// training summary.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (object, operator, params) = read_model(session, RANDOM_FOREST_MODEL, path)?;
        Ok(Self {
            operator,
            ..Self::from_ml_ref(object, params)
        })
    }

    /// Whether the model has a training summary (`hasSummary`): only a model that a fit returned
    /// has one.
    pub fn has_summary(&self) -> bool {
        self.training_summary.is_some()
    }

    /// The training summary (`summary`): the binary one when the model has two classes or fewer,
    /// as PySpark chooses it by `numClasses`. A model without one (a loaded model) is the error of
    /// PySpark's `summary`, before any request.
    pub fn summary(&self) -> Result<RandomForestTrainingSummary> {
        let target = summary_or_error(&self.training_summary, "RandomForestClassificationModel")?;
        if self.num_classes()? <= 2 {
            Ok(RandomForestTrainingSummary::Binary(
                BinaryRandomForestClassificationTrainingSummary::new(target),
            ))
        } else {
            Ok(RandomForestTrainingSummary::Multiclass(
                RandomForestClassificationTrainingSummary::new(target),
            ))
        }
    }

    /// The summary of the model on `dataset` (`evaluate`), of the class that `summary` chooses.
    pub fn evaluate(&self, dataset: &DataFrame) -> Result<RandomForestSummary> {
        let model = self.model_target()?;
        let id =
            fetch(&model, "evaluate", vec![FetchArg::Input(dataset.clone())])?.into_string()?;
        let target = MlTarget::unowned(model.session(), &id);
        if self.num_classes()? <= 2 {
            Ok(RandomForestSummary::Binary(
                BinaryRandomForestClassificationSummary::new(target),
            ))
        } else {
            Ok(RandomForestSummary::Multiclass(
                RandomForestClassificationSummary::new(target),
            ))
        }
    }

    /// The strategies of the features of each tree (`supportedFeatureSubsetStrategies`).
    pub fn supported_feature_subset_strategies(&self) -> &'static [&'static str] {
        FEATURE_SUBSET_STRATEGIES
    }

    /// The impurities that the trees support (`supportedImpurities`).
    pub fn supported_impurities(&self) -> &'static [&'static str] {
        CLASSIFIER_IMPURITIES
    }
}

impl TreeEnsembleModel for RandomForestClassificationModel {
    type Tree = DecisionTreeClassificationModel;

    fn tree_of(&self, tree: MlRef) -> DecisionTreeClassificationModel {
        DecisionTreeClassificationModel::from_ml_ref(tree, Params::new())
    }
}

impl ClassificationModel for RandomForestClassificationModel {}

impl ProbabilisticClassificationModel for RandomForestClassificationModel {}

impl PredictionModel for RandomForestClassificationModel {}

/// The training summary of a random forest classification model, of the class that PySpark
/// chooses by `numClasses`: binary for two classes or fewer.
#[derive(Debug, Clone)]
pub enum RandomForestTrainingSummary {
    /// The summary of a binary model (`BinaryRandomForestClassificationTrainingSummary`).
    Binary(BinaryRandomForestClassificationTrainingSummary),
    /// The summary of a model with more than two classes
    /// (`RandomForestClassificationTrainingSummary`).
    Multiclass(RandomForestClassificationTrainingSummary),
}

/// The summary of a random forest classification model on a dataset, of the class that PySpark
/// chooses by `numClasses`: binary for two classes or fewer.
#[derive(Debug, Clone)]
pub enum RandomForestSummary {
    /// The summary of a binary model (`BinaryRandomForestClassificationSummary`).
    Binary(BinaryRandomForestClassificationSummary),
    /// The summary of a model with more than two classes (`RandomForestClassificationSummary`).
    Multiclass(RandomForestClassificationSummary),
}

/// The summary of a random forest classification model on a dataset
/// (`RandomForestClassificationSummary`): the members of a classification summary.
#[derive(Debug, Clone)]
pub struct RandomForestClassificationSummary {
    target: MlTarget,
}

impl RandomForestClassificationSummary {
    /// The summary of `target`, the target of the summary's server-side object (as PySpark's
    /// summary constructors take the object of the summary).
    pub fn new(target: MlTarget) -> Self {
        Self { target }
    }
}

impl MlSummary for RandomForestClassificationSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClassificationSummary for RandomForestClassificationSummary {}

/// The training summary of a random forest classification model with more than two classes
/// (`RandomForestClassificationTrainingSummary`).
#[derive(Debug, Clone)]
pub struct RandomForestClassificationTrainingSummary {
    target: MlTarget,
}

impl RandomForestClassificationTrainingSummary {
    /// The summary of `target`, the target of the summary's server-side object (as PySpark's
    /// summary constructors take the object of the summary).
    pub fn new(target: MlTarget) -> Self {
        Self { target }
    }
}

impl MlSummary for RandomForestClassificationTrainingSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClassificationSummary for RandomForestClassificationTrainingSummary {}

impl TrainingSummary for RandomForestClassificationTrainingSummary {}

/// The summary of a binary random forest classification model on a dataset
/// (`BinaryRandomForestClassificationSummary`): the members of a binary classification summary.
#[derive(Debug, Clone)]
pub struct BinaryRandomForestClassificationSummary {
    target: MlTarget,
}

impl BinaryRandomForestClassificationSummary {
    /// The summary of `target`, the target of the summary's server-side object (as PySpark's
    /// summary constructors take the object of the summary).
    pub fn new(target: MlTarget) -> Self {
        Self { target }
    }
}

impl MlSummary for BinaryRandomForestClassificationSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClassificationSummary for BinaryRandomForestClassificationSummary {}

impl BinaryClassificationSummary for BinaryRandomForestClassificationSummary {}

/// The training summary of a binary random forest classification model
/// (`BinaryRandomForestClassificationTrainingSummary`).
#[derive(Debug, Clone)]
pub struct BinaryRandomForestClassificationTrainingSummary {
    target: MlTarget,
}

impl BinaryRandomForestClassificationTrainingSummary {
    /// The summary of `target`, the target of the summary's server-side object (as PySpark's
    /// summary constructors take the object of the summary).
    pub fn new(target: MlTarget) -> Self {
        Self { target }
    }
}

impl MlSummary for BinaryRandomForestClassificationTrainingSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClassificationSummary for BinaryRandomForestClassificationTrainingSummary {}

impl BinaryClassificationSummary for BinaryRandomForestClassificationTrainingSummary {}

impl TrainingSummary for BinaryRandomForestClassificationTrainingSummary {}

// The gradient-boosted classification model.

ml_params! {
    GBTClassificationModel {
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
        loss_type -> &str = |this| this.params.string_or("lossType", "logistic") => "lossType";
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
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str = |this| this.params.string_or("rawPredictionCol",
            "rawPrediction");
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.classification.GBTClassificationModel")) => "seed";
        step_size -> f64 = |this| this.params.double_or("stepSize", 0.1) => "stepSize";
        subsampling_rate -> f64 = |this| this.params.double_or("subsamplingRate", 1.0) =>
            "subsamplingRate";
        set_thresholds(value: impl IntoIterator<Item = f64>) => "thresholds",
            set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        validation_indicator_col -> Option<&str> = |this| this.params.string_opt(
            "validationIndicatorCol") => "validationIndicatorCol";
        validation_tol -> f64 = |this| this.params.double_or("validationTol", 0.01) =>
            "validationTol";
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl GBTClassificationModel {
    /// The model of the server-side object `ml_ref`, with the params `params`. It has a new uid.
    pub(crate) fn from_ml_ref(ml_ref: MlRef, params: Params) -> Self {
        Self {
            operator: MlOperator::new(GBT_MODEL, OperatorType::Model),
            params,
            cached: ml_ref,
        }
    }

    /// The model that `path` was saved with (`GBTClassificationModel.load`).
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (object, operator, params) = read_model(session, GBT_MODEL, path)?;
        Ok(Self {
            operator,
            ..Self::from_ml_ref(object, params)
        })
    }

    /// The loss of the model after each boosting iteration, on `dataset`
    /// (`evaluateEachIteration`).
    pub fn evaluate_each_iteration(&self, dataset: &DataFrame) -> Result<Vec<f64>> {
        let value = fetch_value(
            &self.model_target()?,
            "evaluateEachIteration",
            vec![FetchArg::Input(dataset.clone())],
        )?;
        as_f64s("evaluateEachIteration", value)
    }

    /// The strategies of the features of each tree (`supportedFeatureSubsetStrategies`).
    pub fn supported_feature_subset_strategies(&self) -> &'static [&'static str] {
        FEATURE_SUBSET_STRATEGIES
    }

    /// The impurity that the trees support (`supportedImpurities`).
    pub fn supported_impurities(&self) -> &'static [&'static str] {
        VARIANCE_IMPURITY
    }

    /// The loss types that the model supports (`supportedLossTypes`).
    pub fn supported_loss_types(&self) -> &'static [&'static str] {
        LOSS_TYPES
    }
}

impl TreeEnsembleModel for GBTClassificationModel {
    type Tree = DecisionTreeRegressionModel;

    fn tree_of(&self, tree: MlRef) -> DecisionTreeRegressionModel {
        DecisionTreeRegressionModel::from_ml_ref(tree, Params::new())
    }
}

impl ClassificationModel for GBTClassificationModel {}

impl ProbabilisticClassificationModel for GBTClassificationModel {}

impl PredictionModel for GBTClassificationModel {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    #[test]
    fn decision_tree_classifier_getters_follow_defaults_builders_and_mutable_params() {
        let mut tree = DecisionTreeClassifier::default();
        assert_eq!(tree.features_col(), "features");
        assert_eq!(tree.label_col(), "label");
        assert_eq!(tree.prediction_col(), "prediction");
        assert_eq!(tree.probability_col(), "probability");
        assert_eq!(tree.raw_prediction_col(), "rawPrediction");
        assert_eq!(tree.max_depth(), 5);
        assert_eq!(tree.max_bins(), 32);
        assert_eq!(tree.min_instances_per_node(), 1);
        assert_eq!(tree.min_info_gain(), 0.0);
        assert!(tree.prune_tree());
        assert_eq!(tree.max_memory_in_mb(), 256);
        assert!(!tree.cache_node_ids());
        assert_eq!(tree.checkpoint_interval(), 10);
        assert_eq!(tree.impurity(), "gini");
        assert_eq!(
            tree.seed(),
            java_string_hash("org.apache.spark.ml.classification.DecisionTreeClassifier")
        );
        assert_eq!(tree.weight_col(), None);
        assert_eq!(tree.leaf_col(), "");
        assert_eq!(tree.min_weight_fraction_per_node(), 0.0);
        assert_eq!(tree.thresholds(), None);
        let mut built = DecisionTreeClassifier::new()
            .set_features_col("input")
            .set_label_col("target")
            .set_prediction_col("class")
            .set_probability_col("probs")
            .set_raw_prediction_col("counts")
            .set_max_depth(3)
            .set_max_bins(16)
            .set_min_instances_per_node(2)
            .set_min_info_gain(0.01)
            .set_prune_tree(false)
            .set_max_memory_in_mb(64)
            .set_cache_node_ids(true)
            .set_checkpoint_interval(-1)
            .set_impurity("entropy")
            .set_seed(1_i64 << 33)
            .set_weight_col("weight")
            .set_leaf_col("leaf")
            .set_min_weight_fraction_per_node(0.1)
            .set_thresholds([0.25, 0.75]);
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
            .set_param_string("predictionCol", "class");
        assert_eq!(tree.prediction_col(), "class");
        assert_eq!(built.prediction_col(), tree.prediction_col());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("probabilityCol", "probs");
        assert_eq!(tree.probability_col(), "probs");
        assert_eq!(built.probability_col(), tree.probability_col());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("rawPredictionCol", "counts");
        assert_eq!(tree.raw_prediction_col(), "counts");
        assert_eq!(built.raw_prediction_col(), tree.raw_prediction_col());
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
        *tree.params_mut() = tree.params().clone().set_param_bool("pruneTree", false);
        assert!(!tree.prune_tree());
        assert_eq!(built.prune_tree(), tree.prune_tree());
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
            .set_param_string("impurity", "entropy");
        assert_eq!(tree.impurity(), "entropy");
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
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_double_array("thresholds", [0.25, 0.75]);
        assert_eq!(tree.thresholds(), Some(vec![0.25, 0.75]));
        assert_eq!(built.thresholds(), tree.thresholds());
        assert_eq!(tree.params().to_proto(), built.params().to_proto());
        assert!(built
            .operator_mut()
            .uid
            .starts_with("DecisionTreeClassifier_"));
    }

    #[test]
    fn decision_tree_classifier_validates_fitted_references_and_model_metadata() {
        let session = offline_session();
        let estimator = DecisionTreeClassifier::default().set_prediction_col("class");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.classification.DecisionTreeClassifier"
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
                    id: "trained-decision-tree-classifier".into(),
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
            "org.apache.spark.ml.classification.DecisionTreeClassificationModel"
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
                    id: "trained-decision-tree-classifier".into()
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
    fn gbt_classifier_getters_follow_defaults_builders_and_mutable_params() {
        let mut tree = GBTClassifier::default();
        assert_eq!(tree.features_col(), "features");
        assert_eq!(tree.label_col(), "label");
        assert_eq!(tree.prediction_col(), "prediction");
        assert_eq!(tree.probability_col(), "probability");
        assert_eq!(tree.raw_prediction_col(), "rawPrediction");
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
            java_string_hash("org.apache.spark.ml.classification.GBTClassifier")
        );
        assert_eq!(tree.subsampling_rate(), 1.0);
        assert_eq!(tree.leaf_col(), "");
        assert_eq!(tree.min_weight_fraction_per_node(), 0.0);
        assert_eq!(tree.weight_col(), None);
        assert_eq!(tree.thresholds(), None);
        assert_eq!(tree.loss_type(), "logistic");
        assert_eq!(tree.max_iter(), 20);
        assert_eq!(tree.step_size(), 0.1);
        assert_eq!(tree.validation_tol(), 0.01);
        assert_eq!(tree.validation_indicator_col(), None);
        let mut built = GBTClassifier::new()
            .set_features_col("input")
            .set_label_col("target")
            .set_prediction_col("class")
            .set_probability_col("probs")
            .set_raw_prediction_col("margin")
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
            .set_thresholds([0.25, 0.75])
            .set_loss_type("logistic")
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
            .set_param_string("predictionCol", "class");
        assert_eq!(tree.prediction_col(), "class");
        assert_eq!(built.prediction_col(), tree.prediction_col());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("probabilityCol", "probs");
        assert_eq!(tree.probability_col(), "probs");
        assert_eq!(built.probability_col(), tree.probability_col());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("rawPredictionCol", "margin");
        assert_eq!(tree.raw_prediction_col(), "margin");
        assert_eq!(built.raw_prediction_col(), tree.raw_prediction_col());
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
            .set_param_double_array("thresholds", [0.25, 0.75]);
        assert_eq!(tree.thresholds(), Some(vec![0.25, 0.75]));
        assert_eq!(built.thresholds(), tree.thresholds());
        *tree.params_mut() = tree
            .params()
            .clone()
            .set_param_string("lossType", "logistic");
        assert_eq!(tree.loss_type(), "logistic");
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
        assert!(built.operator_mut().uid.starts_with("GBTClassifier_"));
    }

    #[test]
    fn gbt_classifier_validates_fitted_references_and_model_metadata() {
        let session = offline_session();
        let estimator = GBTClassifier::default().set_prediction_col("class");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.classification.GBTClassifier"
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
                    id: "trained-gbt-classifier".into(),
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
            "org.apache.spark.ml.classification.GBTClassificationModel"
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
                    id: "trained-gbt-classifier".into()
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
    fn random_forest_validates_fitted_references_and_model_metadata() {
        let session = offline_session();
        let estimator = RandomForestClassifier::default().set_prediction_col("class");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.classification.RandomForestClassifier"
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
                    id: "trained-random-forest".into(),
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
            "org.apache.spark.ml.classification.RandomForestClassificationModel"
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
                    id: "trained-random-forest".into()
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
