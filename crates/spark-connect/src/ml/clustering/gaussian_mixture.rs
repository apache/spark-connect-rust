// SPDX-License-Identifier: Apache-2.0
//! Gaussian mixture estimator, fitted model and training summary.
//! The model predicts a cluster index.

use crate::dataframe::DataFrame;
use crate::ml::object::{attribute_relation, summary_transform, FetchArg, MlValue};
use crate::ml::regression::{summary_or_error, training_summary};
use crate::ml::tree_api::{as_f64, as_f64s, as_i32, as_string, as_vector, fetch_value};
use crate::ml::{
    fit_via_command, java_string_hash, read_model, read_operator, CachedModel, ClusteringSummary,
    Estimator, MlMatrix, MlOperator, MlRef, MlSummary, MlTarget, MlVector, Model,
    MultivariateGaussian, OperatorType, Params, Transformer,
};
use crate::row::Value;
use crate::session::SparkSession;
use spark_connect_core::error::{Result, SparkError};
use spark_connect_proto as proto;

/// Gaussian mixture clustering fitted by Spark's JVM implementation using ML vectors.
///
/// Learns k multivariate Gaussian components with expectation maximization. Transforms
/// produce cluster assignments and component probabilities. Unset parameters use Spark's defaults.
#[derive(Debug, Clone)]
pub struct GaussianMixture {
    operator: MlOperator,
    params: Params,
}

impl GaussianMixture {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.clustering.GaussianMixture",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<GaussianMixtureModel> {
        let cached = CachedModel::from_info(&info, session, "GaussianMixture")?;
        Ok(GaussianMixtureModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.clustering.GaussianMixtureModel",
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
    GaussianMixture {
        set_aggregation_depth(value: i32) => "aggregationDepth", set_param_int32;
        aggregation_depth -> i32 = |this| this.params.int_or("aggregationDepth", 2);
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_k(value: i32) => "k", set_param_int32;
        k -> i32 = |this| this.params.int_or("k", 2);
        set_max_iter(value: i32) => "maxIter", set_param_int32;
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100);
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.clustering.GaussianMixture"));
        set_tol(value: f64) => "tol", set_param_double;
        tol -> f64 = |this| this.params.double_or("tol", 0.01);
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl Default for GaussianMixture {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(GaussianMixture, GaussianMixtureModel);

impl Estimator for GaussianMixture {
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
        Ok(Box::new(GaussianMixture::fit(self, df)?))
    }
}

/// A Gaussian mixture model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the cached server model until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct GaussianMixtureModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
    /// The summary of the model of its training dataset, of a model that this client fitted.
    training_summary: Option<MlTarget>,
}

ml_params! {
    GaussianMixtureModel {
        aggregation_depth -> i32 = |this| this.params.int_or("aggregationDepth", 2) =>
            "aggregationDepth";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        k -> i32 = |this| this.params.int_or("k", 2) => "k";
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100) => "maxIter";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_probability_col(value: &str) => "probabilityCol", set_param_string;
        probability_col -> &str = |this| this.params.string_or("probabilityCol", "probability");
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.clustering.GaussianMixtureModel")) => "seed";
        tol -> f64 = |this| this.params.double_or("tol", 0.01) => "tol";
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl Transformer for GaussianMixtureModel {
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

impl Model for GaussianMixtureModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
    training_summary_parts!(training_summary);
}

const GAUSSIAN_MIXTURE: &str = "org.apache.spark.ml.clustering.GaussianMixture";
const GAUSSIAN_MIXTURE_MODEL: &str = "org.apache.spark.ml.clustering.GaussianMixtureModel";

impl GaussianMixture {
    /// Fit the model of `df`, with its training summary, as PySpark's `fit` returns a
    /// `GaussianMixtureModel`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<GaussianMixtureModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        let mut model = self.model_from_info(info, &df.session)?;
        let summary_dataset = summary_transform(&model.cached, df)?;
        model.training_summary = Some(training_summary(&model.cached, &summary_dataset));
        Ok(model)
    }

    /// The estimator saved at `path`, as `GaussianMixture.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) =
            read_operator(session, GAUSSIAN_MIXTURE, OperatorType::Estimator, path)?;
        Ok(Self { operator, params })
    }
}

impl GaussianMixtureModel {
    /// The weight of each component of the mixture, which sum to 1 (`weights`).
    pub fn weights(&self) -> Result<Vec<f64>> {
        let value = fetch_value(&self.model_target()?, "weights", vec![])?;
        as_f64s("weights", value)
    }

    /// The DataFrame of the components of the mixture, a row of the `mean` vector and the `cov`
    /// matrix of each (`gaussiansDF`).
    pub fn gaussians_df(&self) -> Result<DataFrame> {
        attribute_relation(&self.model_target()?, "gaussiansDF", vec![])
    }

    /// The components of the mixture (`gaussians`), as PySpark builds them of the collected rows
    /// of [`Self::gaussians_df`].
    pub fn gaussians(&self) -> Result<Vec<MultivariateGaussian>> {
        self.gaussians_df()?
            .collect()?
            .iter()
            .map(|row| {
                let mean = row.get_by_name("mean").and_then(vector_of_value);
                let cov = row.get_by_name("cov").and_then(matrix_of_value);
                match (mean, cov) {
                    (Some(mean), Some(cov)) => Ok(MultivariateGaussian { mean, cov }),
                    _ => Err(SparkError::value_msg(format!(
                        "expected a mean vector and a cov matrix of `gaussiansDF`, got {row:?}"
                    ))),
                }
            })
            .collect()
    }

    /// The number of features that the model was trained on (`numFeatures`).
    pub fn num_features(&self) -> Result<i32> {
        let value = fetch_value(&self.model_target()?, "numFeatures", vec![])?;
        as_i32("numFeatures", value)
    }

    /// The index of the most likely component of `features` (`predict`).
    pub fn predict(&self, features: &MlVector) -> Result<i32> {
        let args = vec![FetchArg::Value(MlValue::Vector(features.clone()))];
        as_i32(
            "predict",
            fetch_value(&self.model_target()?, "predict", args)?,
        )
    }

    /// The probability of each component of `features` (`predictProbability`).
    pub fn predict_probability(&self, features: &MlVector) -> Result<MlVector> {
        let args = vec![FetchArg::Value(MlValue::Vector(features.clone()))];
        let value = fetch_value(&self.model_target()?, "predictProbability", args)?;
        as_vector("predictProbability", value)
    }

    /// Whether the model has a training summary (`hasSummary`): a model that this client fitted
    /// has one, and a loaded model has none, as PySpark tells of a remote model.
    pub fn has_summary(&self) -> bool {
        self.training_summary.is_some()
    }

    /// The summary of the model of its training dataset (`summary`), or an error of a model that
    /// has none.
    pub fn summary(&self) -> Result<GaussianMixtureSummary> {
        let target = summary_or_error(&self.training_summary, "GaussianMixtureModel")?;
        Ok(GaussianMixtureSummary { target })
    }

    /// The model saved at `path`, as `GaussianMixtureModel.load` of PySpark. A loaded model has
    /// no training summary.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (cached, operator, params) = read_model(session, GAUSSIAN_MIXTURE_MODEL, path)?;
        Ok(Self {
            operator,
            params,
            cached,
            training_summary: None,
        })
    }
}

/// The summary of a Gaussian mixture model of its training dataset (`GaussianMixtureSummary`), of
/// [`crate::ml::GaussianMixtureModel::summary`]: the members of [`ClusteringSummary`] and those of
/// the probabilities.
#[derive(Debug, Clone)]
pub struct GaussianMixtureSummary {
    target: MlTarget,
}

impl MlSummary for GaussianMixtureSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl ClusteringSummary for GaussianMixtureSummary {}

impl GaussianMixtureSummary {
    /// The name of the column of the probability of each cluster (`probabilityCol`).
    pub fn probability_col(&self) -> Result<String> {
        let value = fetch_value(&self.target, "probabilityCol", vec![])?;
        as_string("probabilityCol", value)
    }

    /// The DataFrame of the probability of each cluster of each training instance (`probability`).
    pub fn probability(&self) -> Result<DataFrame> {
        attribute_relation(&self.target, "probability", vec![])
    }

    /// The total log-likelihood of the model of its training dataset (`logLikelihood`).
    pub fn log_likelihood(&self) -> Result<f64> {
        let value = fetch_value(&self.target, "logLikelihood", vec![])?;
        as_f64("logLikelihood", value)
    }
}

fn doubles_of(value: &Value) -> Option<Vec<f64>> {
    match value {
        Value::List(items) => items
            .iter()
            .map(|item| match item {
                Value::Double(v) => Some(*v),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn ints_of(value: &Value) -> Option<Vec<i32>> {
    match value {
        Value::List(items) => items
            .iter()
            .map(|item| match item {
                Value::Integer(v) => Some(*v),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn int_of(value: &Value) -> Option<i32> {
    match value {
        Value::Integer(v) => Some(*v),
        _ => None,
    }
}

/// The vector of a collected value of a `VectorUDT` column: the struct of its type (0 sparse,
/// 1 dense), its size and its indices (of a sparse vector), and its values.
fn vector_of_value(value: &Value) -> Option<MlVector> {
    let Value::Struct(fields) = value else {
        return None;
    };
    let fields = fields.values();
    match fields.first()? {
        Value::Byte(1) => Some(MlVector::Dense(doubles_of(fields.get(3)?)?)),
        Value::Byte(0) => Some(MlVector::Sparse {
            size: int_of(fields.get(1)?)?,
            indices: ints_of(fields.get(2)?)?,
            values: doubles_of(fields.get(3)?)?,
        }),
        _ => None,
    }
}

/// The matrix of a collected value of a `MatrixUDT` column: the struct of its type (0 sparse,
/// 1 dense), its shape, its column pointers and row indices (of a sparse matrix), its values and
/// whether it is transposed.
fn matrix_of_value(value: &Value) -> Option<MlMatrix> {
    let Value::Struct(fields) = value else {
        return None;
    };
    let fields = fields.values();
    let num_rows = int_of(fields.get(1)?)?;
    let num_cols = int_of(fields.get(2)?)?;
    let values = doubles_of(fields.get(5)?)?;
    let is_transposed = match fields.get(6)? {
        Value::Bool(v) => *v,
        _ => return None,
    };
    match fields.first()? {
        Value::Byte(1) => Some(MlMatrix::Dense {
            num_rows,
            num_cols,
            values,
            is_transposed,
        }),
        Value::Byte(0) => Some(MlMatrix::Sparse {
            num_rows,
            num_cols,
            col_ptrs: ints_of(fields.get(3)?)?,
            row_indices: ints_of(fields.get(4)?)?,
            values,
            is_transposed,
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    #[test]
    fn gaussian_mixture_getters_follow_defaults_builders_and_mutable_params() {
        let mut estimator = GaussianMixture::default();
        assert_eq!(estimator.features_col(), "features");
        assert_eq!(estimator.prediction_col(), "prediction");
        assert_eq!(estimator.k(), 2);
        assert_eq!(estimator.probability_col(), "probability");
        assert_eq!(estimator.tol(), 0.01);
        assert_eq!(estimator.max_iter(), 100);
        assert_eq!(
            estimator.seed(),
            java_string_hash("org.apache.spark.ml.clustering.GaussianMixture")
        );
        assert_eq!(estimator.aggregation_depth(), 2);
        assert_eq!(estimator.weight_col(), None);
        let built = GaussianMixture::new()
            .set_features_col("input")
            .set_prediction_col("cluster")
            .set_k(3)
            .set_probability_col("probs")
            .set_tol(1e-5)
            .set_max_iter(50)
            .set_seed(1_i64 << 33)
            .set_aggregation_depth(3)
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
        *estimator.params_mut() = estimator.params().clone().set_param_int32("k", 3);
        assert_eq!(estimator.k(), 3);
        assert_eq!(built.k(), estimator.k());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_string("probabilityCol", "probs");
        assert_eq!(estimator.probability_col(), "probs");
        assert_eq!(built.probability_col(), estimator.probability_col());
        *estimator.params_mut() = estimator.params().clone().set_param_double("tol", 1e-5);
        assert_eq!(estimator.tol(), 1e-5);
        assert_eq!(built.tol(), estimator.tol());
        *estimator.params_mut() = estimator.params().clone().set_param_int32("maxIter", 50);
        assert_eq!(estimator.max_iter(), 50);
        assert_eq!(built.max_iter(), estimator.max_iter());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_int_narrow("seed", 1_i64 << 33);
        assert_eq!(estimator.seed(), 1_i64 << 33);
        assert_eq!(built.seed(), estimator.seed());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_int32("aggregationDepth", 3);
        assert_eq!(estimator.aggregation_depth(), 3);
        assert_eq!(built.aggregation_depth(), estimator.aggregation_depth());
        *estimator.params_mut() = estimator
            .params()
            .clone()
            .set_param_string("weightCol", "weight");
        assert_eq!(estimator.weight_col(), Some("weight"));
        assert_eq!(built.weight_col(), estimator.weight_col());
        assert_eq!(estimator.params().to_proto(), built.params().to_proto());
        assert!(estimator.operator_mut().uid.starts_with("GaussianMixture_"));
    }

    #[test]
    fn gaussian_mixture_validates_fitted_references_and_model_metadata() {
        let session = offline_session();
        let estimator = GaussianMixture::default().set_prediction_col("cluster");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.clustering.GaussianMixture"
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
                    id: "trained-gaussian-mixture".into(),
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
            "org.apache.spark.ml.clustering.GaussianMixtureModel"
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
                    id: "trained-gaussian-mixture".into()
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
