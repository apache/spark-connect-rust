// SPDX-License-Identifier: Apache-2.0
//! Linear support vector classifier, fitted model and training summary.
//!
//! A model that a fit returns holds the target of its training summary (`_summary`), so that
//! `has_summary` is client side. Its summary is always the training summary, and its dataset is
//! the training dataset itself, as `_summary_dataset` of PySpark returns it.

use crate::dataframe::DataFrame;
use crate::ml::tree_api::{as_f64, as_vector, fetch_value};
use crate::ml::{
    fetch, read_model, read_operator, BinaryClassificationSummary, CachedModel,
    ClassificationModel, ClassificationSummary, Estimator, FetchArg, MlOperator, MlRef, MlSummary,
    MlTarget, MlVector, Model, OperatorType, Params, PredictionModel, TrainingSummary, Transformer,
};
use crate::session::SparkSession;
use spark_connect_core::error::{Result, SparkError};
use spark_connect_proto as proto;

/// Linear support vector classifier using Spark's JVM implementation.
///
/// Supports binary labels (0 and 1), ML vector features and L2 regularization.
/// Unset parameters use Spark's defaults: 100 iterations, no regularization,
/// tolerance 1e-6, an intercept, standardization and threshold 0.
#[derive(Debug, Clone)]
pub struct LinearSVC {
    pub(super) operator: MlOperator,
    pub(super) params: Params,
}

impl LinearSVC {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.classification.LinearSVC",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<LinearSVCModel> {
        let cached = CachedModel::from_info(&info, session, "LinearSVC")?;
        Ok(LinearSVCModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.classification.LinearSVCModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
            summary: None,
        })
    }
}

impl Default for LinearSVC {
    fn default() -> Self {
        Self::new()
    }
}

impl Estimator for LinearSVC {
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

/// A LinearSVC model fitted by Spark Connect and cached for its fitting session.
/// Obtain it through [`Estimator::fit`]; prediction uses the cached model object,
/// which the server deletes once no model, clone or transformed DataFrame refers to it.
#[derive(Debug, Clone)]
pub struct LinearSVCModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
    /// The target of the training summary, which a fit sets (`_summary`); None of a model that the
    /// server returns without a fit, such as a loaded one.
    summary: Option<MlTarget>,
}

impl Transformer for LinearSVCModel {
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

impl Model for LinearSVCModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
    training_summary_parts!(summary);
}

/// The JVM class of the estimator, as PySpark saves and reads it.
const LINEAR_SVC: &str = "org.apache.spark.ml.classification.LinearSVC";
/// The JVM class of the model.
const LINEAR_SVC_MODEL: &str = "org.apache.spark.ml.classification.LinearSVCModel";

/// The summary of a LinearSVCModel (`LinearSVCSummary`), which is binary.
#[derive(Debug, Clone)]
pub struct LinearSVCSummary {
    target: MlTarget,
}

impl LinearSVCSummary {
    /// The summary of the target `target`, of a summary that the server holds.
    pub(crate) fn from_target(target: MlTarget) -> Self {
        Self { target }
    }
}

impl MlSummary for LinearSVCSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClassificationSummary for LinearSVCSummary {}
impl BinaryClassificationSummary for LinearSVCSummary {}

/// The training summary of a LinearSVCModel (`LinearSVCTrainingSummary`).
#[derive(Debug, Clone)]
pub struct LinearSVCTrainingSummary {
    target: MlTarget,
}

impl LinearSVCTrainingSummary {
    /// The summary of the target `target`, of a summary that the server holds.
    pub(crate) fn from_target(target: MlTarget) -> Self {
        Self { target }
    }
}

impl MlSummary for LinearSVCTrainingSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClassificationSummary for LinearSVCTrainingSummary {}
impl BinaryClassificationSummary for LinearSVCTrainingSummary {}
impl TrainingSummary for LinearSVCTrainingSummary {}

// The param accessors of the two classes, generated by `scripts/gen_rust_params_table.py` and
// checked by the completeness test of `tests/ml_params_table.rs`.
ml_params! {
    LinearSVC {
        set_aggregation_depth(value: i32) => "aggregationDepth", set_param_int32;
        aggregation_depth -> i32 = |this| this.params.int_or("aggregationDepth", 2);
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_fit_intercept(value: bool) => "fitIntercept", set_param_bool;
        fit_intercept -> bool = |this| this.params.bool_or("fitIntercept", true);
        set_label_col(value: &str) => "labelCol", set_param_string;
        label_col -> &str = |this| this.params.string_or("labelCol", "label");
        set_max_block_size_in_mb(value: f64) => "maxBlockSizeInMB", set_param_double;
        max_block_size_in_mb -> f64 = |this| this.params.double_or("maxBlockSizeInMB", 0.0);
        set_max_iter(value: i32) => "maxIter", set_param_int32;
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100);
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str =
            |this| this.params.string_or("rawPredictionCol", "rawPrediction");
        set_reg_param(value: f64) => "regParam", set_param_double;
        reg_param -> f64 = |this| this.params.double_or("regParam", 0.0);
        set_standardization(value: bool) => "standardization", set_param_bool;
        standardization -> bool = |this| this.params.bool_or("standardization", true);
        set_threshold(value: f64) => "threshold", set_param_double;
        threshold -> f64 = |this| this.params.double_or("threshold", 0.0);
        set_tol(value: f64) => "tol", set_param_double;
        tol -> f64 = |this| this.params.double_or("tol", 1e-06);
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

ml_params! {
    LinearSVCModel {
        aggregation_depth -> i32 =
            |this| this.params.int_or("aggregationDepth", 2) => "aggregationDepth";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        fit_intercept -> bool = |this| this.params.bool_or("fitIntercept", true) => "fitIntercept";
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        max_block_size_in_mb -> f64 =
            |this| this.params.double_or("maxBlockSizeInMB", 0.0) => "maxBlockSizeInMB";
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100) => "maxIter";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str =
            |this| this.params.string_or("rawPredictionCol", "rawPrediction");
        reg_param -> f64 = |this| this.params.double_or("regParam", 0.0) => "regParam";
        standardization -> bool =
            |this| this.params.bool_or("standardization", true) => "standardization";
        set_threshold(value: f64) => "threshold", set_param_double;
        threshold -> f64 = |this| this.params.double_or("threshold", 0.0);
        tol -> f64 = |this| this.params.double_or("tol", 1e-06) => "tol";
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl LinearSVC {
    /// Fit the typed model, which holds the target of its training summary (`_summary` of
    /// PySpark's `_fit`). The summary's dataset is the training dataset itself.
    pub fn fit(&mut self, df: &DataFrame) -> Result<LinearSVCModel> {
        self.ensure_operator();
        let info = crate::ml::fit_via_command(&self.operator, &self.params, df)?;
        let mut model = self.model_from_info(info, &df.session)?;
        model.summary = Some(
            model
                .model_target()?
                .child("summary")
                .with_summary_dataset(df),
        );
        Ok(model)
    }

    /// Fit one model per param map, in order: each a copy of this estimator with the map's params
    /// set over its own, as `Estimator.fitMultiple` of PySpark does with `copy` and `fit`.
    pub fn fit_multiple(
        &self,
        df: &DataFrame,
        param_maps: &[Params],
    ) -> Result<Vec<LinearSVCModel>> {
        param_maps
            .iter()
            .map(|map| {
                let mut estimator = self.clone();
                estimator.params.extend_from(map);
                estimator.fit(df)
            })
            .collect()
    }

    /// The estimator that `write().save(path)` saved, as `LinearSVC.load` of PySpark reads it.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(session, LINEAR_SVC, OperatorType::Estimator, path)?;
        Ok(Self { operator, params })
    }
}

impl LinearSVCModel {
    /// The model of the server-side object `ml_ref` with the params `params`, of no training
    /// summary, as a read that returns a model gives it.
    pub(crate) fn from_ml_ref(ml_ref: MlRef, params: Params) -> Self {
        Self {
            operator: MlOperator::new(LINEAR_SVC_MODEL, OperatorType::Model),
            params,
            cached: ml_ref,
            summary: None,
        }
    }

    /// The model that `write().save(path)` saved, as `LinearSVCModel.load` of PySpark reads it.
    /// A loaded model has no training summary.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (object, operator, params) = read_model(session, LINEAR_SVC_MODEL, path)?;
        let mut model = Self::from_ml_ref(object, params);
        model.operator = operator;
        Ok(model)
    }

    /// The coefficients of the model (`coefficients`).
    pub fn coefficients(&self) -> Result<MlVector> {
        as_vector(
            "coefficients",
            fetch_value(&self.model_target()?, "coefficients", vec![])?,
        )
    }

    /// The intercept of the model (`intercept`).
    pub fn intercept(&self) -> Result<f64> {
        as_f64(
            "intercept",
            fetch_value(&self.model_target()?, "intercept", vec![])?,
        )
    }

    /// Whether the model has a training summary, which a fit gives and a loaded model lacks
    /// (`hasSummary`). It is client side, as PySpark's is under Spark Connect.
    pub fn has_summary(&self) -> bool {
        self.summary.is_some()
    }

    /// The training summary of the model (`summary()`, a method in PySpark 4.3.0). An error when
    /// the model has no training summary.
    pub fn summary(&self) -> Result<LinearSVCTrainingSummary> {
        let target = self.summary.clone().ok_or_else(|| {
            SparkError::value_msg("No training summary available for this LinearSVCModel")
        })?;
        Ok(LinearSVCTrainingSummary::from_target(target))
    }

    /// The summary of the model on `df` (`evaluate`). The summary is the server's own object,
    /// which this client does not release, as PySpark does not release it.
    pub fn evaluate(&self, df: &DataFrame) -> Result<LinearSVCSummary> {
        let target = self.model_target()?;
        let id = fetch(&target, "evaluate", vec![FetchArg::Input(df.clone())])?.into_string()?;
        Ok(LinearSVCSummary::from_target(MlTarget::unowned(
            target.session(),
            &id,
        )))
    }
}

impl PredictionModel for LinearSVCModel {}
impl ClassificationModel for LinearSVCModel {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    #[test]
    fn linear_svc_parameters_use_the_spark_names_and_literal_types() {
        use proto::expression::literal::LiteralType as L;
        let svc = LinearSVC::new()
            .set_features_col("input")
            .set_label_col("target")
            .set_prediction_col("pred")
            .set_raw_prediction_col("margin")
            .set_max_iter(50)
            .set_reg_param(0.1)
            .set_tol(1e-5)
            .set_fit_intercept(false)
            .set_standardization(false)
            .set_threshold(0.5)
            .set_weight_col("weight")
            .set_aggregation_depth(3)
            .set_max_block_size_in_mb(1.0);
        let params = svc.params().to_proto().params;
        let expected = [
            ("featuresCol", L::String("input".into())),
            ("labelCol", L::String("target".into())),
            ("predictionCol", L::String("pred".into())),
            ("rawPredictionCol", L::String("margin".into())),
            ("maxIter", L::Integer(50)),
            ("regParam", L::Double(0.1)),
            ("tol", L::Double(1e-5)),
            ("fitIntercept", L::Boolean(false)),
            ("standardization", L::Boolean(false)),
            ("threshold", L::Double(0.5)),
            ("weightCol", L::String("weight".into())),
            ("aggregationDepth", L::Integer(3)),
            ("maxBlockSizeInMB", L::Double(1.0)),
        ];
        assert_eq!(params.len(), expected.len());
        for (name, literal) in expected {
            assert_eq!(params[name].literal_type.as_ref(), Some(&literal), "{name}");
        }
    }

    #[test]
    fn linear_svc_model_uses_its_cached_reference_and_fitting_session() {
        let session = offline_session();
        let estimator = LinearSVC::default();
        assert!(estimator.params().to_proto().params.is_empty());
        assert_eq!(estimator.operator().op_type, OperatorType::Estimator);
        let info = proto::ml_command_result::MlOperatorInfo {
            r#type: Some(proto::ml_command_result::ml_operator_info::Type::ObjRef(
                proto::ObjectRef {
                    id: "svc-model-object".into(),
                },
            )),
            ..Default::default()
        };
        let mut model = estimator.model_from_info(info, &session).unwrap();
        assert_eq!(model.operator().uid, estimator.operator().uid);
        assert_eq!(
            model.operator().name,
            "org.apache.spark.ml.classification.LinearSVCModel"
        );
        assert_eq!(model.operator().op_type, OperatorType::Model);
        let df = session.range(2).unwrap();
        let proto::ml_relation::MlType::Transform(transform) =
            model.build_ml_relation(&df).unwrap().ml_type.unwrap()
        else {
            panic!("expected transform");
        };
        assert_eq!(
            transform.operator,
            Some(proto::ml_relation::transform::Operator::ObjRef(
                proto::ObjectRef {
                    id: "svc-model-object".into()
                },
            ))
        );
        assert_eq!(*transform.input.unwrap(), df.relation().unwrap());
        assert!(model
            .transform(&session.new_session().range(2).unwrap())
            .is_err());
        assert!(model.clone_box().transform(&df).is_ok());
        assert!(estimator
            .model_from_info(Default::default(), &session)
            .is_err());
    }
}
