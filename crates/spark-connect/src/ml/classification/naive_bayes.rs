// SPDX-License-Identifier: Apache-2.0
//! Naive Bayes classifier and fitted model. The model exposes class priors (`pi`),
//! feature probabilities (`theta`) and variances (`sigma`).

use super::{ClassificationModel, ProbabilisticClassificationModel};
use crate::dataframe::DataFrame;
use crate::ml::object::{read_model, read_operator, MlValue};
use crate::ml::tree_api::{as_vector, fetch_value};
use crate::ml::{
    fit_via_command, CachedModel, Estimator, MlMatrix, MlOperator, MlRef, MlVector, Model,
    OperatorType, Params, PredictionModel, Transformer,
};
use crate::session::SparkSession;
use spark_connect_core::error::{Result, SparkError};
use spark_connect_proto as proto;

/// Naive Bayes classification using Spark's JVM implementation and ML vectors.
///
/// Supports multinomial, Bernoulli, complement and Gaussian models. Multinomial and
/// complement features must be nonnegative, Bernoulli features must be 0 or 1, and
/// Gaussian features may be continuous and negative. Unset parameters use Spark's defaults.
#[derive(Debug, Clone)]
pub struct NaiveBayes {
    pub(super) operator: MlOperator,
    pub(super) params: Params,
}

impl NaiveBayes {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.classification.NaiveBayes",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    /// Fit the typed Naive Bayes model, which holds the server-side model object.
    pub fn fit(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<NaiveBayesModel> {
        let info = fit_via_command(&self.operator, &self.params, df)?;
        self.model_from_info(info, &df.session)
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<NaiveBayesModel> {
        let cached = CachedModel::from_info(&info, session, "NaiveBayes")?;
        Ok(NaiveBayesModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.classification.NaiveBayesModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

impl Default for NaiveBayes {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(NaiveBayes, NaiveBayesModel);

impl Estimator for NaiveBayes {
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

/// A Naive Bayes classification model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the cached server model until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct NaiveBayesModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

impl Transformer for NaiveBayesModel {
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

impl Model for NaiveBayesModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

impl NaiveBayes {
    /// The estimator that `write().save(path)` saved, as `NaiveBayes.load` of PySpark reads it:
    /// one ML Read of the estimator.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(
            session,
            "org.apache.spark.ml.classification.NaiveBayes",
            OperatorType::Estimator,
            path,
        )?;
        Ok(Self { operator, params })
    }
}

impl NaiveBayesModel {
    /// The log of the class priors (`pi`), one value per class.
    pub fn pi(&self) -> Result<MlVector> {
        as_vector("pi", fetch_value(&self.model_target()?, "pi", vec![])?)
    }

    /// The log of the conditional probabilities of the features, one row per class (`theta`).
    pub fn theta(&self) -> Result<MlMatrix> {
        as_matrix(
            "theta",
            fetch_value(&self.model_target()?, "theta", vec![])?,
        )
    }

    /// The variance of each feature of each class (`sigma`): a 0 by 0 matrix for a multinomial,
    /// complement or Bernoulli model.
    pub fn sigma(&self) -> Result<MlMatrix> {
        as_matrix(
            "sigma",
            fetch_value(&self.model_target()?, "sigma", vec![])?,
        )
    }

    /// The model that `path` saves (`NaiveBayesModel.load`), of the session `session`.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (object, operator, params) = read_model(
            session,
            "org.apache.spark.ml.classification.NaiveBayesModel",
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
                "org.apache.spark.ml.classification.NaiveBayesModel",
                OperatorType::Model,
            ),
            params,
            cached: ml_ref,
        }
    }
}

impl PredictionModel for NaiveBayesModel {}

impl ClassificationModel for NaiveBayesModel {}

impl ProbabilisticClassificationModel for NaiveBayesModel {}

/// The matrix `value` of `method`, as PySpark reads a `Matrix` of `deserialize_param`.
pub(super) fn as_matrix(method: &str, value: MlValue) -> Result<MlMatrix> {
    value.as_matrix().cloned().ok_or_else(|| {
        SparkError::value_msg(format!("expected a matrix of `{method}`, got {value:?}"))
    })
}

ml_params! {
    NaiveBayes {
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_label_col(value: &str) => "labelCol", set_param_string;
        label_col -> &str = |this| this.params.string_or("labelCol", "label");
        set_model_type(value: &str) => "modelType", set_param_string;
        model_type -> &str = |this| this.params.string_or("modelType", "multinomial");
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str =
            |this| this.params.string_or("rawPredictionCol", "rawPrediction");
        set_smoothing(value: f64) => "smoothing", set_param_double;
        smoothing -> f64 = |this| this.params.double_or("smoothing", 1.0);
        set_thresholds(value: impl IntoIterator<Item = f64>) =>
            "thresholds", set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

ml_params! {
    NaiveBayesModel {
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        model_type -> &str =
            |this| this.params.string_or("modelType", "multinomial") => "modelType";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str =
            |this| this.params.string_or("rawPredictionCol", "rawPrediction");
        smoothing -> f64 = |this| this.params.double_or("smoothing", 1.0) => "smoothing";
        set_thresholds(value: impl IntoIterator<Item = f64>) =>
            "thresholds", set_param_double_array;
        thresholds -> Option<Vec<f64>> = |this| this.params.double_array_opt("thresholds");
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    #[test]
    fn naive_bayes_getters_follow_defaults_builders_and_mutable_params() {
        let mut estimator = NaiveBayes::default();
        assert_eq!(estimator.features_col(), "features");
        assert_eq!(estimator.label_col(), "label");
        assert_eq!(estimator.prediction_col(), "prediction");
        assert_eq!(estimator.probability_col(), "probability");
        assert_eq!(estimator.raw_prediction_col(), "rawPrediction");
        assert_eq!(estimator.smoothing(), 1.0);
        assert_eq!(estimator.model_type(), "multinomial");
        assert_eq!(estimator.thresholds(), None);
        assert_eq!(estimator.weight_col(), None);
        let built = NaiveBayes::new()
            .set_features_col("input")
            .set_label_col("target")
            .set_prediction_col("class")
            .set_probability_col("probs")
            .set_raw_prediction_col("scores")
            .set_smoothing(0.5)
            .set_model_type("gaussian")
            .set_thresholds(vec![0.5, 1.5])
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
            .set_param_string("labelCol", "target");
        assert_eq!(estimator.label_col(), "target");
        assert_eq!(built.label_col(), estimator.label_col());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_string("predictionCol", "class");
        assert_eq!(estimator.prediction_col(), "class");
        assert_eq!(built.prediction_col(), estimator.prediction_col());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_string("probabilityCol", "probs");
        assert_eq!(estimator.probability_col(), "probs");
        assert_eq!(built.probability_col(), estimator.probability_col());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_string("rawPredictionCol", "scores");
        assert_eq!(estimator.raw_prediction_col(), "scores");
        assert_eq!(built.raw_prediction_col(), estimator.raw_prediction_col());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_double("smoothing", 0.5);
        assert_eq!(estimator.smoothing(), 0.5);
        assert_eq!(built.smoothing(), estimator.smoothing());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_string("modelType", "gaussian");
        assert_eq!(estimator.model_type(), "gaussian");
        assert_eq!(built.model_type(), estimator.model_type());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_double_array("thresholds", vec![0.5, 1.5]);
        assert_eq!(estimator.thresholds(), Some(vec![0.5, 1.5]));
        assert_eq!(built.thresholds(), estimator.thresholds());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_string("weightCol", "weight");
        assert_eq!(estimator.weight_col(), Some("weight"));
        assert_eq!(built.weight_col(), estimator.weight_col());
        assert_eq!(built.params().to_proto(), estimator.params().to_proto());
        assert!(estimator.operator_mut().uid.starts_with("NaiveBayes_"));
    }

    #[test]
    fn naive_bayes_validates_fitted_references_and_model_metadata() {
        let session = offline_session();
        let estimator = NaiveBayes::default().set_prediction_col("class");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.classification.NaiveBayes"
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
                    id: "trained-naive-bayes".into(),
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
            "org.apache.spark.ml.classification.NaiveBayesModel"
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
                    id: "trained-naive-bayes".into()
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
