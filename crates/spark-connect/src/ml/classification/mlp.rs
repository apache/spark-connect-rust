// SPDX-License-Identifier: Apache-2.0
//! Multilayer perceptron classifier, fitted model and summaries.
//!
//! The model has a training summary when a fit made it (`hasSummary`, client side, as PySpark's
//! `HasTrainingSummary`). Its evaluation summary is the summary that `evaluate` returns.

use super::{
    ClassificationModel, ClassificationSummary, MlSummary, ProbabilisticClassificationModel,
    TrainingSummary,
};
use crate::dataframe::DataFrame;
use crate::ml::object::{fetch, read_model, read_operator, FetchArg, MlTarget};
use crate::ml::tree_api::{as_vector, fetch_value};
use crate::ml::{
    fit_via_command, java_string_hash, CachedModel, Estimator, MlOperator, MlRef, MlVector, Model,
    OperatorType, Params, PredictionModel, Transformer,
};
use crate::session::SparkSession;
use spark_connect_core::error::{Result, SparkError};
use spark_connect_proto as proto;

/// MultilayerPerceptronClassifier using Spark's JVM implementation and ML vectors.
/// Unset parameters use Spark's defaults.
#[derive(Debug, Clone)]
pub struct MultilayerPerceptronClassifier {
    pub(super) operator: MlOperator,
    pub(super) params: Params,
}

impl MultilayerPerceptronClassifier {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.classification.MultilayerPerceptronClassifier",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    /// Fit the typed MLP classification model, whose training summary the model holds.
    pub fn fit(
        &mut self,
        df: &DataFrame,
    ) -> spark_connect_core::error::Result<MultilayerPerceptronClassificationModel> {
        let info = fit_via_command(&self.operator, &self.params, df)?;
        let mut model = self.model_from_info(info, &df.session)?;
        model.summary_target = Some(
            MlTarget::object(&model.cached)
                .child("summary")
                .with_summary_dataset(df),
        );
        Ok(model)
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<MultilayerPerceptronClassificationModel> {
        let cached = CachedModel::from_info(&info, session, "MultilayerPerceptronClassifier")?;
        Ok(MultilayerPerceptronClassificationModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.classification.MultilayerPerceptronClassificationModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
            summary_target: None,
        })
    }
}

impl Default for MultilayerPerceptronClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(
    MultilayerPerceptronClassifier,
    MultilayerPerceptronClassificationModel
);

impl Estimator for MultilayerPerceptronClassifier {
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

/// A MultilayerPerceptronClassifier model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the server-cached object until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct MultilayerPerceptronClassificationModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
    /// The target of the training summary, which a fit sets (`hasSummary` of PySpark's
    /// `HasTrainingSummary`); None of a loaded model.
    summary_target: Option<MlTarget>,
}

impl Transformer for MultilayerPerceptronClassificationModel {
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

impl Model for MultilayerPerceptronClassificationModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
    training_summary_parts!(summary_target);
}

impl MultilayerPerceptronClassifier {
    /// The estimator that `write().save(path)` saved, as `MultilayerPerceptronClassifier.load` of
    /// PySpark reads it: one ML Read of the estimator.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(
            session,
            "org.apache.spark.ml.classification.MultilayerPerceptronClassifier",
            OperatorType::Estimator,
            path,
        )?;
        Ok(Self { operator, params })
    }
}

impl MultilayerPerceptronClassificationModel {
    /// The weights of the layers, as one vector (`weights`).
    pub fn weights(&self) -> Result<MlVector> {
        as_vector(
            "weights",
            fetch_value(&self.model_target()?, "weights", vec![])?,
        )
    }

    /// Whether a training summary exists for the model (`hasSummary`), which a fit gives it.
    pub fn has_summary(&self) -> bool {
        self.summary_target.is_some()
    }

    /// The training summary of the model (`summary()`), which is an error of a model without one.
    pub fn summary(&self) -> Result<MultilayerPerceptronClassificationTrainingSummary> {
        match &self.summary_target {
            Some(target) => Ok(MultilayerPerceptronClassificationTrainingSummary {
                target: target.clone(),
            }),
            None => Err(SparkError::value_msg(
                "No training summary available for this MultilayerPerceptronClassificationModel",
            )),
        }
    }

    /// The summary of the model on `df` (`evaluate`), whose server-side summary this client does
    /// not release, as PySpark does not release it.
    pub fn evaluate(&self, df: &DataFrame) -> Result<MultilayerPerceptronClassificationSummary> {
        let target = self.model_target()?;
        let id = fetch(&target, "evaluate", vec![FetchArg::Input(df.clone())])?.into_string()?;
        Ok(MultilayerPerceptronClassificationSummary {
            target: MlTarget::unowned(target.session(), &id),
        })
    }

    /// The model that `path` saves (`MultilayerPerceptronClassificationModel.load`), of the
    /// session `session`. A loaded model has no training summary.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (object, operator, params) = read_model(
            session,
            "org.apache.spark.ml.classification.MultilayerPerceptronClassificationModel",
            path,
        )?;
        let mut model = Self::from_ml_ref(object, params);
        model.operator = operator;
        Ok(model)
    }

    /// The model of the server-side object `ml_ref`, with the params `params`.
    pub(crate) fn from_ml_ref(ml_ref: MlRef, params: Params) -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.classification.MultilayerPerceptronClassificationModel",
                OperatorType::Model,
            ),
            params,
            cached: ml_ref,
            summary_target: None,
        }
    }
}

impl PredictionModel for MultilayerPerceptronClassificationModel {}

impl ClassificationModel for MultilayerPerceptronClassificationModel {}

impl ProbabilisticClassificationModel for MultilayerPerceptronClassificationModel {}

/// The summary of a multilayer perceptron model on a dataset (`evaluate`), as PySpark's
/// `MultilayerPerceptronClassificationSummary`: a multiclass classification summary.
#[derive(Debug, Clone)]
pub struct MultilayerPerceptronClassificationSummary {
    target: MlTarget,
}

impl MlSummary for MultilayerPerceptronClassificationSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClassificationSummary for MultilayerPerceptronClassificationSummary {}

/// The training summary of a multilayer perceptron model, as PySpark's
/// `MultilayerPerceptronClassificationTrainingSummary`.
#[derive(Debug, Clone)]
pub struct MultilayerPerceptronClassificationTrainingSummary {
    target: MlTarget,
}

impl MlSummary for MultilayerPerceptronClassificationTrainingSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClassificationSummary for MultilayerPerceptronClassificationTrainingSummary {}

impl TrainingSummary for MultilayerPerceptronClassificationTrainingSummary {}

ml_params! {
    MultilayerPerceptronClassifier {
        set_block_size(value: i32) => "blockSize", set_param_int32;
        block_size -> i32 = |this| this.params.int_or("blockSize", 128);
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_initial_weights(value: impl Into<MlVector>) => "initialWeights", set_param_vector;
        initial_weights -> Option<MlVector> =
            |this| this.params.literal("initialWeights").and_then(MlVector::from_literal);
        set_label_col(value: &str) => "labelCol", set_param_string;
        label_col -> &str = |this| this.params.string_or("labelCol", "label");
        set_layers(value: impl IntoIterator<Item = i32>) => "layers", set_param_int32_array;
        layers -> Option<Vec<i32>> = |this| this.params.int_array_opt("layers");
        set_max_iter(value: i32) => "maxIter", set_param_int32;
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100);
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str =
            |this| this.params.string_or("rawPredictionCol", "rawPrediction");
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| {
            this.params.long_opt("seed").unwrap_or(java_string_hash(
                "org.apache.spark.ml.classification.MultilayerPerceptronClassifier",
            ))
        };
        set_solver(value: &str) => "solver", set_param_string;
        solver -> &str = |this| this.params.string_or("solver", "l-bfgs");
        set_step_size(value: f64) => "stepSize", set_param_double;
        step_size -> f64 = |this| this.params.double_or("stepSize", 0.03);
        set_thresholds(value: impl IntoIterator<Item = f64>) =>
            "thresholds", set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        set_tol(value: f64) => "tol", set_param_double;
        tol -> f64 = |this| this.params.double_or("tol", 1e-06);
    }
}

ml_params! {
    MultilayerPerceptronClassificationModel {
        block_size -> i32 = |this| this.params.int_or("blockSize", 128) => "blockSize";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        initial_weights -> Option<MlVector> =
            |this| this.params.literal(
                "initialWeights").and_then(MlVector::from_literal) => "initialWeights";
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        layers -> Option<Vec<i32>> = |this| this.params.int_array_opt("layers") => "layers";
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100) => "maxIter";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str =
            |this| this.params.string_or("rawPredictionCol", "rawPrediction");
        seed -> i64 = |this| {
            this.params.long_opt("seed").unwrap_or(java_string_hash(
                "org.apache.spark.ml.classification.MultilayerPerceptronClassificationModel",
            ))
        } => "seed";
        solver -> &str = |this| this.params.string_or("solver", "l-bfgs") => "solver";
        step_size -> f64 = |this| this.params.double_or("stepSize", 0.03) => "stepSize";
        set_thresholds(value: impl IntoIterator<Item = f64>) =>
            "thresholds", set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        tol -> f64 = |this| this.params.double_or("tol", 1e-06) => "tol";
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    #[test]
    fn multilayer_perceptron_classifier_model_validates_the_reference_and_retains_its_metadata() {
        let session = offline_session();
        let estimator = MultilayerPerceptronClassifier::default().set_prediction_col("pred");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.classification.MultilayerPerceptronClassifier"
        );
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
        let mut model = estimator
            .model_from_info(
                proto::ml_command_result::MlOperatorInfo {
                    r#type: Some(proto::ml_command_result::ml_operator_info::Type::ObjRef(
                        proto::ObjectRef {
                            id: "trained-model".into(),
                        },
                    )),
                    uid: Some("returned-uid".into()),
                    ..Default::default()
                },
                &session,
            )
            .unwrap();
        assert_eq!(model.operator().uid, "returned-uid");
        assert_eq!(
            model.operator().name,
            "org.apache.spark.ml.classification.MultilayerPerceptronClassificationModel"
        );
        assert_eq!(model.operator().op_type, OperatorType::Model);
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
                    id: "trained-model".into()
                }
            ))
        );
        assert_eq!(*t.input.unwrap(), df.relation().unwrap());
        assert!(t.params.unwrap().params.contains_key("predictionCol"));
        assert!(model
            .transform(&session.new_session().range(2).unwrap())
            .is_err());
        assert!(model.clone_box().transform(&df).is_ok());
    }

    #[test]
    fn multilayer_perceptron_classifier_defaults_and_configured_getters() {
        let default = MultilayerPerceptronClassifier::new();
        assert_eq!(default.features_col(), "features");
        assert_eq!(default.label_col(), "label");
        assert_eq!(default.prediction_col(), "prediction");
        assert_eq!(default.max_iter(), 100);
        assert_eq!(default.tol(), 1e-06);
        assert_eq!(
            default.seed(),
            java_string_hash("org.apache.spark.ml.classification.MultilayerPerceptronClassifier")
        );
        assert_eq!(default.layers(), None);
        assert_eq!(default.block_size(), 128);
        assert_eq!(default.step_size(), 0.03);
        assert_eq!(default.solver(), "l-bfgs");
        assert_eq!(default.initial_weights(), None);
        assert_eq!(default.probability_col(), "probability");
        assert_eq!(default.raw_prediction_col(), "rawPrediction");
        assert_eq!(default.thresholds(), None);
        let configured = MultilayerPerceptronClassifier::new()
            .set_features_col("input")
            .set_label_col("target")
            .set_prediction_col("pred")
            .set_max_iter(50)
            .set_tol(1e-08)
            .set_seed(8589934592)
            .set_layers([2, 3, 2])
            .set_block_size(4)
            .set_step_size(0.1)
            .set_solver("gd")
            .set_initial_weights(MlVector::Dense(vec![
                0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13,
                0.14, 0.15, 0.16,
            ]))
            .set_probability_col("prob")
            .set_raw_prediction_col("scores")
            .set_thresholds([1.0, 2.0]);
        assert_eq!(configured.features_col(), "input");
        assert_eq!(configured.label_col(), "target");
        assert_eq!(configured.prediction_col(), "pred");
        assert_eq!(configured.max_iter(), 50);
        assert_eq!(configured.tol(), 1e-08);
        assert_eq!(configured.seed(), 8589934592);
        assert_eq!(configured.layers(), Some(vec![2, 3, 2]));
        assert_eq!(configured.block_size(), 4);
        assert_eq!(configured.step_size(), 0.1);
        assert_eq!(configured.solver(), "gd");
        assert_eq!(
            configured.initial_weights(),
            Some(MlVector::Dense(vec![
                0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13,
                0.14, 0.15, 0.16
            ]))
        );
        assert_eq!(configured.probability_col(), "prob");
        assert_eq!(configured.raw_prediction_col(), "scores");
        assert_eq!(configured.thresholds(), Some(vec![1.0, 2.0]));
    }
}
