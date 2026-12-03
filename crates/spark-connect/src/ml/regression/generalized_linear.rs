// SPDX-License-Identifier: Apache-2.0
//! Generalized linear regression estimator, fitted model and summaries.

use super::{as_i64, evaluated_summary, summary_or_error, training_summary};
use crate::dataframe::DataFrame;
use crate::ml::object::{attribute_relation, fetch, FetchArg, MlTarget, MlValue};
use crate::ml::tree_api::{as_f64, as_f64s, as_i32, as_string, as_vector, fetch_value};
use crate::ml::{
    fit_via_command, read_model, read_operator, CachedModel, Estimator, MlOperator, MlRef,
    MlSummary, MlVector, Model, OperatorType, Params, PredictionModel, Transformer,
};
use crate::session::SparkSession;
use spark_connect_core::error::Result;
use spark_connect_proto as proto;

/// Generalized linear regression using Spark's JVM implementation and ML vector features.
///
/// Supports Gaussian, binomial, Poisson, Gamma and Tweedie families.
/// Unset parameters, including the family-dependent link, use Spark's defaults.
#[derive(Debug, Clone)]
pub struct GeneralizedLinearRegression {
    operator: MlOperator,
    params: Params,
}

impl GeneralizedLinearRegression {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.regression.GeneralizedLinearRegression",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<GeneralizedLinearRegressionModel> {
        let cached = CachedModel::from_info(&info, session, "GeneralizedLinearRegression")?;
        Ok(GeneralizedLinearRegressionModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.regression.GeneralizedLinearRegressionModel",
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
    GeneralizedLinearRegression {
        set_aggregation_depth(value: i32) => "aggregationDepth", set_param_int32;
        aggregation_depth -> i32 = |this| this.params.int_or("aggregationDepth", 2);
        set_family(value: &str) => "family", set_param_string;
        family -> &str = |this| this.params.string_or("family", "gaussian");
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_fit_intercept(value: bool) => "fitIntercept", set_param_bool;
        fit_intercept -> bool = |this| this.params.bool_or("fitIntercept", true);
        set_label_col(value: &str) => "labelCol", set_param_string;
        label_col -> &str = |this| this.params.string_or("labelCol", "label");
        set_link(value: &str) => "link", set_param_string;
        link -> Option<&str> = |this| this.params.string_opt("link");
        set_link_power(value: f64) => "linkPower", set_param_double;
        link_power -> Option<f64> = |this| this.params.double_opt("linkPower");
        set_link_prediction_col(value: &str) => "linkPredictionCol", set_param_string;
        link_prediction_col -> Option<&str> = |this| this.params.string_opt("linkPredictionCol");
        set_max_iter(value: i32) => "maxIter", set_param_int32;
        max_iter -> i32 = |this| this.params.int_or("maxIter", 25);
        set_offset_col(value: &str) => "offsetCol", set_param_string;
        offset_col -> Option<&str> = |this| this.params.string_opt("offsetCol");
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_reg_param(value: f64) => "regParam", set_param_double;
        reg_param -> f64 = |this| this.params.double_or("regParam", 0.0);
        set_solver(value: &str) => "solver", set_param_string;
        solver -> &str = |this| this.params.string_or("solver", "irls");
        set_tol(value: f64) => "tol", set_param_double;
        tol -> f64 = |this| this.params.double_or("tol", 1e-06);
        set_variance_power(value: f64) => "variancePower", set_param_double;
        variance_power -> f64 = |this| this.params.double_or("variancePower", 0.0);
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl Default for GeneralizedLinearRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(
    GeneralizedLinearRegression,
    GeneralizedLinearRegressionModel
);

impl Estimator for GeneralizedLinearRegression {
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
        Ok(Box::new(GeneralizedLinearRegression::fit(self, df)?))
    }
}

/// A generalized linear regression model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the server-cached object until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct GeneralizedLinearRegressionModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
    /// The summary of the model of its training dataset, of a model that this client fitted.
    training_summary: Option<MlTarget>,
}

ml_params! {
    GeneralizedLinearRegressionModel {
        aggregation_depth -> i32 = |this| this.params.int_or("aggregationDepth", 2) =>
            "aggregationDepth";
        family -> &str = |this| this.params.string_or("family", "gaussian") => "family";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        fit_intercept -> bool = |this| this.params.bool_or("fitIntercept", true) => "fitIntercept";
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        link -> Option<&str> = |this| this.params.string_opt("link") => "link";
        link_power -> Option<f64> = |this| this.params.double_opt("linkPower") => "linkPower";
        set_link_prediction_col(value: &str) => "linkPredictionCol", set_param_string;
        link_prediction_col -> Option<&str> = |this| this.params.string_opt("linkPredictionCol");
        max_iter -> i32 = |this| this.params.int_or("maxIter", 25) => "maxIter";
        offset_col -> Option<&str> = |this| this.params.string_opt("offsetCol") => "offsetCol";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        reg_param -> f64 = |this| this.params.double_or("regParam", 0.0) => "regParam";
        solver -> &str = |this| this.params.string_or("solver", "irls") => "solver";
        tol -> f64 = |this| this.params.double_or("tol", 1e-06) => "tol";
        variance_power -> f64 = |this| this.params.double_or("variancePower", 0.0) =>
            "variancePower";
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl Transformer for GeneralizedLinearRegressionModel {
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

impl Model for GeneralizedLinearRegressionModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
    training_summary_parts!(training_summary);
}

const GENERALIZED_LINEAR_REGRESSION: &str =
    "org.apache.spark.ml.regression.GeneralizedLinearRegression";
const GENERALIZED_LINEAR_REGRESSION_MODEL: &str =
    "org.apache.spark.ml.regression.GeneralizedLinearRegressionModel";

impl GeneralizedLinearRegression {
    /// Fit the model of `df`, with its training summary, as PySpark's `fit` returns a
    /// `GeneralizedLinearRegressionModel`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<GeneralizedLinearRegressionModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        let mut model = self.model_from_info(info, &df.session)?;
        // GeneralizedLinearRegressionModel overrides PySpark's `_summary_dataset` with the training
        // dataset itself.
        model.training_summary = Some(training_summary(&model.cached, df));
        Ok(model)
    }

    /// The estimator saved at `path`, as `GeneralizedLinearRegression.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(
            session,
            GENERALIZED_LINEAR_REGRESSION,
            OperatorType::Estimator,
            path,
        )?;
        Ok(Self { operator, params })
    }
}

impl GeneralizedLinearRegressionModel {
    /// The coefficients of the features (`coefficients`).
    pub fn coefficients(&self) -> Result<MlVector> {
        let value = fetch_value(&self.model_target()?, "coefficients", vec![])?;
        as_vector("coefficients", value)
    }

    /// The intercept (`intercept`).
    pub fn intercept(&self) -> Result<f64> {
        as_f64(
            "intercept",
            fetch_value(&self.model_target()?, "intercept", vec![])?,
        )
    }

    /// Whether the model has a training summary (`hasSummary`): a model that this client fitted
    /// has one, and a loaded model has none, as PySpark tells of a remote model.
    pub fn has_summary(&self) -> bool {
        self.training_summary.is_some()
    }

    /// The summary of the model of its training dataset (`summary`), or an error of a model that
    /// has none.
    pub fn summary(&self) -> Result<GeneralizedLinearRegressionTrainingSummary> {
        let target = summary_or_error(&self.training_summary, "GeneralizedLinearRegressionModel")?;
        Ok(GeneralizedLinearRegressionTrainingSummary { target })
    }

    /// The summary of the model of `dataset` (`evaluate`).
    pub fn evaluate(&self, dataset: &DataFrame) -> Result<GeneralizedLinearRegressionSummary> {
        let target = self.model_target()?;
        let output = fetch(&target, "evaluate", vec![FetchArg::Input(dataset.clone())])?;
        Ok(GeneralizedLinearRegressionSummary {
            target: evaluated_summary(&target, output)?,
        })
    }

    /// The model saved at `path`, as `GeneralizedLinearRegressionModel.load` of PySpark. A loaded
    /// model has no training summary.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (cached, operator, params) =
            read_model(session, GENERALIZED_LINEAR_REGRESSION_MODEL, path)?;
        Ok(Self {
            operator,
            params,
            cached,
            training_summary: None,
        })
    }
}

impl PredictionModel for GeneralizedLinearRegressionModel {}

/// The members of a generalized linear regression summary (`GeneralizedLinearRegressionSummary`),
/// which the summary of an evaluation and the training summary share: each a fetch of the
/// summary's target.
pub trait GeneralizedLinearRegressionSummaryApi: MlSummary {
    /// The DataFrame of the predictions of the model (`predictions`).
    fn predictions(&self) -> Result<DataFrame> {
        attribute_relation(self.summary_target(), "predictions", vec![])
    }

    /// The name of the prediction column (`predictionCol`).
    fn prediction_col(&self) -> Result<String> {
        let value = fetch_value(self.summary_target(), "predictionCol", vec![])?;
        as_string("predictionCol", value)
    }

    /// The number of instances (`numInstances`).
    fn num_instances(&self) -> Result<i64> {
        long_of(self, "numInstances")
    }

    /// The numeric rank of the fitted linear model (`rank`).
    fn rank(&self) -> Result<i64> {
        long_of(self, "rank")
    }

    /// The degrees of freedom (`degreesOfFreedom`).
    fn degrees_of_freedom(&self) -> Result<i64> {
        long_of(self, "degreesOfFreedom")
    }

    /// The residual degrees of freedom (`residualDegreeOfFreedom`).
    fn residual_degree_of_freedom(&self) -> Result<i64> {
        long_of(self, "residualDegreeOfFreedom")
    }

    /// The residual degrees of freedom of the null model (`residualDegreeOfFreedomNull`).
    fn residual_degree_of_freedom_null(&self) -> Result<i64> {
        long_of(self, "residualDegreeOfFreedomNull")
    }

    /// The DataFrame of the residuals of the type `residuals_type`: "deviance" (PySpark's
    /// default), "pearson", "working" or "response" (`residuals`).
    fn residuals(&self, residuals_type: &str) -> Result<DataFrame> {
        let args = vec![FetchArg::Value(MlValue::String(residuals_type.to_string()))];
        attribute_relation(self.summary_target(), "residuals", args)
    }

    /// The deviance of the null model (`nullDeviance`).
    fn null_deviance(&self) -> Result<f64> {
        double_of(self, "nullDeviance")
    }

    /// The deviance of the fitted model (`deviance`).
    fn deviance(&self) -> Result<f64> {
        double_of(self, "deviance")
    }

    /// The dispersion of the fitted model (`dispersion`).
    fn dispersion(&self) -> Result<f64> {
        double_of(self, "dispersion")
    }

    /// The Akaike information criterion of the fitted model (`aic`).
    fn aic(&self) -> Result<f64> {
        double_of(self, "aic")
    }
}

fn long_of<S: MlSummary + ?Sized>(summary: &S, method: &str) -> Result<i64> {
    as_i64(
        method,
        fetch_value(summary.summary_target(), method, vec![])?,
    )
}

fn double_of<S: MlSummary + ?Sized>(summary: &S, method: &str) -> Result<f64> {
    as_f64(
        method,
        fetch_value(summary.summary_target(), method, vec![])?,
    )
}

fn doubles_of<S: MlSummary + ?Sized>(summary: &S, method: &str) -> Result<Vec<f64>> {
    as_f64s(
        method,
        fetch_value(summary.summary_target(), method, vec![])?,
    )
}

/// The summary of a generalized linear regression model of a dataset
/// (`GeneralizedLinearRegressionSummary`), of [`GeneralizedLinearRegressionModel::evaluate`]. Its
/// members are those of [`GeneralizedLinearRegressionSummaryApi`].
#[derive(Debug, Clone)]
pub struct GeneralizedLinearRegressionSummary {
    target: MlTarget,
}

impl MlSummary for GeneralizedLinearRegressionSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl GeneralizedLinearRegressionSummaryApi for GeneralizedLinearRegressionSummary {}

/// The summary of a generalized linear regression model of its training dataset
/// (`GeneralizedLinearRegressionTrainingSummary`), of
/// [`GeneralizedLinearRegressionModel::summary`]: the members of
/// [`GeneralizedLinearRegressionSummaryApi`] and those of the fit.
#[derive(Debug, Clone)]
pub struct GeneralizedLinearRegressionTrainingSummary {
    target: MlTarget,
}

impl MlSummary for GeneralizedLinearRegressionTrainingSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl GeneralizedLinearRegressionSummaryApi for GeneralizedLinearRegressionTrainingSummary {}

impl GeneralizedLinearRegressionTrainingSummary {
    /// The number of iterations of the fit (`numIterations`).
    pub fn num_iterations(&self) -> Result<i32> {
        let value = fetch_value(&self.target, "numIterations", vec![])?;
        as_i32("numIterations", value)
    }

    /// The numeric solver of the fit (`solver`).
    pub fn solver(&self) -> Result<String> {
        as_string("solver", fetch_value(&self.target, "solver", vec![])?)
    }

    /// The standard errors of the coefficients and the intercept (`coefficientStandardErrors`).
    pub fn coefficient_standard_errors(&self) -> Result<Vec<f64>> {
        doubles_of(self, "coefficientStandardErrors")
    }

    /// The t-statistics of the coefficients and the intercept (`tValues`).
    pub fn t_values(&self) -> Result<Vec<f64>> {
        doubles_of(self, "tValues")
    }

    /// The two-sided p-values of the coefficients and the intercept (`pValues`).
    pub fn p_values(&self) -> Result<Vec<f64>> {
        doubles_of(self, "pValues")
    }

    /// The server's table of the coefficients and the fit, as PySpark's `__repr__` of the summary
    /// reads it (its `toString`).
    pub fn describe(&self) -> Result<String> {
        fetch(&self.target, "toString", vec![])?.into_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    #[test]
    fn generalized_linear_regression_model_validates_the_reference_and_retains_its_metadata() {
        let session = offline_session();
        let estimator = GeneralizedLinearRegression::default().set_prediction_col("pred");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.regression.GeneralizedLinearRegression"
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
            "org.apache.spark.ml.regression.GeneralizedLinearRegressionModel"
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
    fn generalized_linear_regression_getters_follow_defaults_and_params() {
        let defaults = GeneralizedLinearRegression::default();
        assert_eq!(defaults.label_col(), "label");
        assert_eq!(defaults.features_col(), "features");
        assert_eq!(defaults.prediction_col(), "prediction");
        assert_eq!(defaults.family(), "gaussian");
        assert_eq!(defaults.link(), None);
        assert!(defaults.fit_intercept());
        assert_eq!(defaults.max_iter(), 25);
        assert_eq!(defaults.tol(), 1e-06);
        assert_eq!(defaults.reg_param(), 0.0);
        assert_eq!(defaults.weight_col(), None);
        assert_eq!(defaults.solver(), "irls");
        assert_eq!(defaults.link_prediction_col(), None);
        assert_eq!(defaults.variance_power(), 0.0);
        assert_eq!(defaults.link_power(), None);
        assert_eq!(defaults.offset_col(), None);
        assert_eq!(defaults.aggregation_depth(), 2);
        let mut configured = GeneralizedLinearRegression::new()
            .set_label_col("target")
            .set_features_col("input")
            .set_prediction_col("pred")
            .set_family("tweedie")
            .set_link("log")
            .set_fit_intercept(false)
            .set_max_iter(50)
            .set_tol(1e-08)
            .set_reg_param(0.25)
            .set_weight_col("weight")
            .set_solver("irls")
            .set_link_prediction_col("eta")
            .set_variance_power(1.5)
            .set_link_power(0.0)
            .set_offset_col("offset")
            .set_aggregation_depth(3);
        assert_eq!(configured.label_col(), "target");
        assert_eq!(configured.features_col(), "input");
        assert_eq!(configured.prediction_col(), "pred");
        assert_eq!(configured.family(), "tweedie");
        assert_eq!(configured.link(), Some("log"));
        assert!(!configured.fit_intercept());
        assert_eq!(configured.max_iter(), 50);
        assert_eq!(configured.tol(), 1e-08);
        assert_eq!(configured.reg_param(), 0.25);
        assert_eq!(configured.weight_col(), Some("weight"));
        assert_eq!(configured.solver(), "irls");
        assert_eq!(configured.link_prediction_col(), Some("eta"));
        assert_eq!(configured.variance_power(), 1.5);
        assert_eq!(configured.link_power(), Some(0.0));
        assert_eq!(configured.offset_col(), Some("offset"));
        assert_eq!(configured.aggregation_depth(), 3);
        *configured.params_mut() = Params::new()
            .set_param_string("family", "poisson")
            .set_param_int("linkPower", -1)
            .set_param_null("link");
        assert_eq!(configured.family(), "poisson");
        assert_eq!(configured.link_power(), Some(-1.0));
        assert_eq!(configured.link(), None);
        *configured.params_mut() = Params::new().set_param_int32("linkPower", 2);
        assert_eq!(configured.link_power(), Some(2.0));
        *configured.params_mut() = Params::new().set_param_null("linkPower");
        assert_eq!(configured.link_power(), None);
    }
}
