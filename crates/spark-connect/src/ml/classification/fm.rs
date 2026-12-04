// SPDX-License-Identifier: Apache-2.0
//! Factorization machine classifier, fitted model and binary classification summaries.
//!
//! The model has a training summary when a fit made it (`hasSummary`, client side, as PySpark's
//! `HasTrainingSummary`). Both summaries are binary classification summaries, as PySpark's.

use super::naive_bayes::as_matrix;
use super::{
    BinaryClassificationSummary, ClassificationModel, ClassificationSummary, MlSummary,
    ProbabilisticClassificationModel, TrainingSummary,
};
use crate::dataframe::DataFrame;
use crate::ml::object::{fetch, read_model, read_operator, FetchArg, MlTarget};
use crate::ml::tree_api::{as_f64, as_vector, fetch_value};
use crate::ml::{
    fit_via_command, java_string_hash, CachedModel, Estimator, MlMatrix, MlOperator, MlRef,
    MlVector, Model, OperatorType, Params, PredictionModel, Transformer,
};
use crate::session::SparkSession;
use spark_connect_core::error::{Result, SparkError};
use spark_connect_proto as proto;

/// FMClassifier using Spark's JVM implementation and ML vectors.
/// Unset parameters use Spark's defaults.
#[derive(Debug, Clone)]
pub struct FMClassifier {
    pub(super) operator: MlOperator,
    pub(super) params: Params,
}

impl FMClassifier {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.classification.FMClassifier",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    /// Fit the typed FM classification model, whose training summary the model holds.
    pub fn fit(
        &mut self,
        df: &DataFrame,
    ) -> spark_connect_core::error::Result<FMClassificationModel> {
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
    ) -> spark_connect_core::error::Result<FMClassificationModel> {
        let cached = CachedModel::from_info(&info, session, "FMClassifier")?;
        Ok(FMClassificationModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.classification.FMClassificationModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
            summary_target: None,
        })
    }
}

impl Default for FMClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(FMClassifier, FMClassificationModel);

impl Estimator for FMClassifier {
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

/// A FMClassifier model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the server-cached object until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct FMClassificationModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
    /// The target of the training summary, which a fit sets (`hasSummary` of PySpark's
    /// `HasTrainingSummary`); None of a loaded model.
    summary_target: Option<MlTarget>,
}

impl Transformer for FMClassificationModel {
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

impl Model for FMClassificationModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
    training_summary_parts!(summary_target);
}

impl FMClassifier {
    /// The estimator that `write().save(path)` saved, as `FMClassifier.load` of PySpark reads it:
    /// one ML Read of the estimator.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(
            session,
            "org.apache.spark.ml.classification.FMClassifier",
            OperatorType::Estimator,
            path,
        )?;
        Ok(Self { operator, params })
    }
}

impl FMClassificationModel {
    /// The factor matrix of the model, one row per feature (`factors`).
    pub fn factors(&self) -> Result<MlMatrix> {
        as_matrix(
            "factors",
            fetch_value(&self.model_target()?, "factors", vec![])?,
        )
    }

    /// The linear coefficients of the model (`linear`).
    pub fn linear(&self) -> Result<MlVector> {
        as_vector(
            "linear",
            fetch_value(&self.model_target()?, "linear", vec![])?,
        )
    }

    /// The intercept of the model (`intercept`).
    pub fn intercept(&self) -> Result<f64> {
        as_f64(
            "intercept",
            fetch_value(&self.model_target()?, "intercept", vec![])?,
        )
    }

    /// Whether a training summary exists for the model (`hasSummary`), which a fit gives it.
    pub fn has_summary(&self) -> bool {
        self.summary_target.is_some()
    }

    /// The training summary of the model (`summary()`), which is an error of a model without one.
    pub fn summary(&self) -> Result<FMClassificationTrainingSummary> {
        match &self.summary_target {
            Some(target) => Ok(FMClassificationTrainingSummary {
                target: target.clone(),
            }),
            None => Err(SparkError::value_msg(
                "No training summary available for this FMClassificationModel",
            )),
        }
    }

    /// The summary of the model on `df` (`evaluate`), whose server-side summary this client does
    /// not release, as PySpark does not release it.
    pub fn evaluate(&self, df: &DataFrame) -> Result<FMClassificationSummary> {
        let target = self.model_target()?;
        let id = fetch(&target, "evaluate", vec![FetchArg::Input(df.clone())])?.into_string()?;
        Ok(FMClassificationSummary {
            target: MlTarget::unowned(target.session(), &id),
        })
    }

    /// The model that `path` saves (`FMClassificationModel.load`), of the session `session`. A
    /// loaded model has no training summary.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (object, operator, params) = read_model(
            session,
            "org.apache.spark.ml.classification.FMClassificationModel",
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
                "org.apache.spark.ml.classification.FMClassificationModel",
                OperatorType::Model,
            ),
            params,
            cached: ml_ref,
            summary_target: None,
        }
    }
}

impl PredictionModel for FMClassificationModel {}

impl ClassificationModel for FMClassificationModel {}

impl ProbabilisticClassificationModel for FMClassificationModel {}

/// The summary of a factorization machines model on a dataset (`evaluate`), as PySpark's
/// `FMClassificationSummary`: a binary classification summary.
#[derive(Debug, Clone)]
pub struct FMClassificationSummary {
    target: MlTarget,
}

impl MlSummary for FMClassificationSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClassificationSummary for FMClassificationSummary {}

impl BinaryClassificationSummary for FMClassificationSummary {}

/// The training summary of a factorization machines model, as PySpark's
/// `FMClassificationTrainingSummary`.
#[derive(Debug, Clone)]
pub struct FMClassificationTrainingSummary {
    target: MlTarget,
}

impl MlSummary for FMClassificationTrainingSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClassificationSummary for FMClassificationTrainingSummary {}

impl BinaryClassificationSummary for FMClassificationTrainingSummary {}

impl TrainingSummary for FMClassificationTrainingSummary {}

ml_params! {
    FMClassifier {
        set_factor_size(value: i32) => "factorSize", set_param_int32;
        factor_size -> i32 = |this| this.params.int_or("factorSize", 8);
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_fit_intercept(value: bool) => "fitIntercept", set_param_bool;
        fit_intercept -> bool = |this| this.params.bool_or("fitIntercept", true);
        set_fit_linear(value: bool) => "fitLinear", set_param_bool;
        fit_linear -> bool = |this| this.params.bool_or("fitLinear", true);
        set_init_std(value: f64) => "initStd", set_param_double;
        init_std -> f64 = |this| this.params.double_or("initStd", 0.01);
        set_label_col(value: &str) => "labelCol", set_param_string;
        label_col -> &str = |this| this.params.string_or("labelCol", "label");
        set_max_iter(value: i32) => "maxIter", set_param_int32;
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100);
        set_mini_batch_fraction(value: f64) => "miniBatchFraction", set_param_double;
        mini_batch_fraction -> f64 = |this| this.params.double_or("miniBatchFraction", 1.0);
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str =
            |this| this.params.string_or("rawPredictionCol", "rawPrediction");
        set_reg_param(value: f64) => "regParam", set_param_double;
        reg_param -> f64 = |this| this.params.double_or("regParam", 0.0);
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| {
            this.params.long_opt("seed").unwrap_or(java_string_hash(
                "org.apache.spark.ml.classification.FMClassifier",
            ))
        };
        set_solver(value: &str) => "solver", set_param_string;
        solver -> &str = |this| this.params.string_or("solver", "adamW");
        set_step_size(value: f64) => "stepSize", set_param_double;
        step_size -> f64 = |this| this.params.double_or("stepSize", 1.0);
        set_thresholds(value: impl IntoIterator<Item = f64>) =>
            "thresholds", set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        set_tol(value: f64) => "tol", set_param_double;
        tol -> f64 = |this| this.params.double_or("tol", 1e-06);
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

ml_params! {
    FMClassificationModel {
        factor_size -> i32 = |this| this.params.int_or("factorSize", 8) => "factorSize";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        fit_intercept -> bool = |this| this.params.bool_or("fitIntercept", true) => "fitIntercept";
        fit_linear -> bool = |this| this.params.bool_or("fitLinear", true) => "fitLinear";
        init_std -> f64 = |this| this.params.double_or("initStd", 0.01) => "initStd";
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100) => "maxIter";
        mini_batch_fraction -> f64 =
            |this| this.params.double_or("miniBatchFraction", 1.0) => "miniBatchFraction";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str =
            |this| this.params.string_or("rawPredictionCol", "rawPrediction");
        reg_param -> f64 = |this| this.params.double_or("regParam", 0.0) => "regParam";
        seed -> i64 = |this| {
            this.params.long_opt("seed").unwrap_or(java_string_hash(
                "org.apache.spark.ml.classification.FMClassificationModel",
            ))
        } => "seed";
        solver -> &str = |this| this.params.string_or("solver", "adamW") => "solver";
        step_size -> f64 = |this| this.params.double_or("stepSize", 1.0) => "stepSize";
        set_thresholds(value: impl IntoIterator<Item = f64>) =>
            "thresholds", set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        tol -> f64 = |this| this.params.double_or("tol", 1e-06) => "tol";
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    #[test]
    fn fmclassifier_model_validates_the_reference_and_retains_its_metadata() {
        let session = offline_session();
        let estimator = FMClassifier::default().set_prediction_col("pred");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.classification.FMClassifier"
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
            "org.apache.spark.ml.classification.FMClassificationModel"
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
    fn fmclassifier_defaults_and_configured_getters() {
        let default = FMClassifier::new();
        assert_eq!(default.features_col(), "features");
        assert_eq!(default.label_col(), "label");
        assert_eq!(default.prediction_col(), "prediction");
        assert_eq!(default.probability_col(), "probability");
        assert_eq!(default.raw_prediction_col(), "rawPrediction");
        assert_eq!(default.factor_size(), 8);
        assert!(default.fit_intercept());
        assert!(default.fit_linear());
        assert_eq!(default.reg_param(), 0.0);
        assert_eq!(default.mini_batch_fraction(), 1.0);
        assert_eq!(default.init_std(), 0.01);
        assert_eq!(default.max_iter(), 100);
        assert_eq!(default.step_size(), 1.0);
        assert_eq!(default.tol(), 1e-06);
        assert_eq!(default.solver(), "adamW");
        assert_eq!(default.thresholds(), None);
        assert_eq!(
            default.seed(),
            java_string_hash("org.apache.spark.ml.classification.FMClassifier")
        );
        let configured = FMClassifier::new()
            .set_features_col("input")
            .set_label_col("target")
            .set_prediction_col("pred")
            .set_probability_col("prob")
            .set_raw_prediction_col("scores")
            .set_factor_size(2)
            .set_fit_intercept(false)
            .set_fit_linear(false)
            .set_reg_param(0.1)
            .set_mini_batch_fraction(0.5)
            .set_init_std(0.2)
            .set_max_iter(50)
            .set_step_size(0.3)
            .set_tol(1e-08)
            .set_solver("gd")
            .set_thresholds([1.0, 2.0])
            .set_seed(8589934592);
        assert_eq!(configured.features_col(), "input");
        assert_eq!(configured.label_col(), "target");
        assert_eq!(configured.prediction_col(), "pred");
        assert_eq!(configured.probability_col(), "prob");
        assert_eq!(configured.raw_prediction_col(), "scores");
        assert_eq!(configured.factor_size(), 2);
        assert!(!configured.fit_intercept());
        assert!(!configured.fit_linear());
        assert_eq!(configured.reg_param(), 0.1);
        assert_eq!(configured.mini_batch_fraction(), 0.5);
        assert_eq!(configured.init_std(), 0.2);
        assert_eq!(configured.max_iter(), 50);
        assert_eq!(configured.step_size(), 0.3);
        assert_eq!(configured.tol(), 1e-08);
        assert_eq!(configured.solver(), "gd");
        assert_eq!(configured.thresholds(), Some(vec![1.0, 2.0]));
        assert_eq!(configured.seed(), 8589934592);
    }
}
