// SPDX-License-Identifier: Apache-2.0
//! Linear regression estimator, fitted model and summaries.

use super::{as_i64, evaluated_summary, summary_or_error, training_summary};
use crate::dataframe::DataFrame;
use crate::ml::object::{attribute_relation, fetch, FetchArg, MlTarget};
use crate::ml::tree_api::{as_f64, as_f64s, as_string, as_vector, fetch_value};
use crate::ml::{
    fit_via_command, read_model, read_operator, CachedModel, Estimator, MlOperator, MlRef,
    MlSummary, MlVector, Model, OperatorType, Params, PredictionModel, TrainingSummary,
    Transformer,
};
use crate::session::SparkSession;
use spark_connect_core::error::Result;
use spark_connect_proto as proto;

/// Linear regression using Spark's JVM implementation and ML vector features.
///
/// Supports squared-error and Huber loss. Unset parameters use Spark's defaults.
#[derive(Debug, Clone)]
pub struct LinearRegression {
    operator: MlOperator,
    params: Params,
}

impl LinearRegression {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.regression.LinearRegression",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<LinearRegressionModel> {
        let cached = CachedModel::from_info(&info, session, "LinearRegression")?;
        Ok(LinearRegressionModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.regression.LinearRegressionModel",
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
    LinearRegression {
        set_aggregation_depth(value: i32) => "aggregationDepth", set_param_int32;
        aggregation_depth -> i32 = |this| this.params.int_or("aggregationDepth", 2);
        set_elastic_net_param(value: f64) => "elasticNetParam", set_param_double;
        elastic_net_param -> f64 = |this| this.params.double_or("elasticNetParam", 0.0);
        set_epsilon(value: f64) => "epsilon", set_param_double;
        epsilon -> f64 = |this| this.params.double_or("epsilon", 1.35);
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_fit_intercept(value: bool) => "fitIntercept", set_param_bool;
        fit_intercept -> bool = |this| this.params.bool_or("fitIntercept", true);
        set_label_col(value: &str) => "labelCol", set_param_string;
        label_col -> &str = |this| this.params.string_or("labelCol", "label");
        set_loss(value: &str) => "loss", set_param_string;
        loss -> &str = |this| this.params.string_or("loss", "squaredError");
        set_max_block_size_in_mb(value: f64) => "maxBlockSizeInMB", set_param_double;
        max_block_size_in_mb -> f64 = |this| this.params.double_or("maxBlockSizeInMB", 0.0);
        set_max_iter(value: i32) => "maxIter", set_param_int32;
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100);
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_reg_param(value: f64) => "regParam", set_param_double;
        reg_param -> f64 = |this| this.params.double_or("regParam", 0.0);
        set_solver(value: &str) => "solver", set_param_string;
        solver -> &str = |this| this.params.string_or("solver", "auto");
        set_standardization(value: bool) => "standardization", set_param_bool;
        standardization -> bool = |this| this.params.bool_or("standardization", true);
        set_tol(value: f64) => "tol", set_param_double;
        tol -> f64 = |this| this.params.double_or("tol", 1e-06);
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl Default for LinearRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(LinearRegression, LinearRegressionModel);

impl Estimator for LinearRegression {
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
        Ok(Box::new(LinearRegression::fit(self, df)?))
    }
}

/// A linear regression model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the server-cached object until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct LinearRegressionModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
    /// The summary of the model of its training dataset, of a model that this client fitted.
    training_summary: Option<MlTarget>,
}

ml_params! {
    LinearRegressionModel {
        aggregation_depth -> i32 = |this| this.params.int_or("aggregationDepth", 2) =>
            "aggregationDepth";
        elastic_net_param -> f64 = |this| this.params.double_or("elasticNetParam", 0.0) =>
            "elasticNetParam";
        epsilon -> f64 = |this| this.params.double_or("epsilon", 1.35) => "epsilon";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        fit_intercept -> bool = |this| this.params.bool_or("fitIntercept", true) => "fitIntercept";
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        loss -> &str = |this| this.params.string_or("loss", "squaredError") => "loss";
        max_block_size_in_mb -> f64 = |this| this.params.double_or("maxBlockSizeInMB", 0.0) =>
            "maxBlockSizeInMB";
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100) => "maxIter";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        reg_param -> f64 = |this| this.params.double_or("regParam", 0.0) => "regParam";
        solver -> &str = |this| this.params.string_or("solver", "auto") => "solver";
        standardization -> bool = |this| this.params.bool_or("standardization", true) =>
            "standardization";
        tol -> f64 = |this| this.params.double_or("tol", 1e-06) => "tol";
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl Transformer for LinearRegressionModel {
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

impl Model for LinearRegressionModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
    training_summary_parts!(training_summary);
}

const LINEAR_REGRESSION: &str = "org.apache.spark.ml.regression.LinearRegression";
const LINEAR_REGRESSION_MODEL: &str = "org.apache.spark.ml.regression.LinearRegressionModel";

impl LinearRegression {
    /// Fit the model of `df`, with its training summary, as PySpark's `fit` returns a
    /// `LinearRegressionModel`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<LinearRegressionModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        let mut model = self.model_from_info(info, &df.session)?;
        // LinearRegressionModel overrides PySpark's `_summary_dataset` with the training dataset
        // itself.
        model.training_summary = Some(training_summary(&model.cached, df));
        Ok(model)
    }

    /// Fit one model per parameter map, in input order. Each map overrides the parameters
    /// of a separate copy of this estimator.
    pub fn fit_multiple(
        &self,
        df: &DataFrame,
        param_maps: &[Params],
    ) -> Result<Vec<LinearRegressionModel>> {
        crate::ml::TypedEstimator::fit_multiple(self, df, param_maps)
    }

    /// The estimator saved at `path`, as `LinearRegression.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) =
            read_operator(session, LINEAR_REGRESSION, OperatorType::Estimator, path)?;
        Ok(Self { operator, params })
    }
}

impl LinearRegressionModel {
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

    /// The scale of the Huber loss, 1.0 of the squared error loss (`scale`).
    pub fn scale(&self) -> Result<f64> {
        as_f64(
            "scale",
            fetch_value(&self.model_target()?, "scale", vec![])?,
        )
    }

    /// Whether the model has a training summary (`hasSummary`): a model that this client fitted
    /// has one, and a loaded model has none, as PySpark tells of a remote model.
    pub fn has_summary(&self) -> bool {
        self.training_summary.is_some()
    }

    /// The summary of the model of its training dataset (`summary`), or an error of a model that
    /// has none.
    pub fn summary(&self) -> Result<LinearRegressionTrainingSummary> {
        let target = summary_or_error(&self.training_summary, "LinearRegressionModel")?;
        Ok(LinearRegressionTrainingSummary { target })
    }

    /// The summary of the model of `dataset` (`evaluate`).
    pub fn evaluate(&self, dataset: &DataFrame) -> Result<LinearRegressionSummary> {
        let target = self.model_target()?;
        let output = fetch(&target, "evaluate", vec![FetchArg::Input(dataset.clone())])?;
        Ok(LinearRegressionSummary {
            target: evaluated_summary(&target, output)?,
        })
    }

    /// The model saved at `path`, as `LinearRegressionModel.load` of PySpark. A loaded model has no
    /// training summary.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (cached, operator, params) = read_model(session, LINEAR_REGRESSION_MODEL, path)?;
        Ok(Self {
            operator,
            params,
            cached,
            training_summary: None,
        })
    }
}

impl PredictionModel for LinearRegressionModel {}

/// The members of a linear regression summary (`LinearRegressionSummary`), which the summary of an
/// evaluation and the training summary share: each a fetch of the summary's target.
pub trait LinearRegressionSummaryApi: MlSummary {
    /// The DataFrame of the predictions of the model (`predictions`).
    fn predictions(&self) -> Result<DataFrame> {
        attribute_relation(self.summary_target(), "predictions", vec![])
    }

    /// The name of the prediction column (`predictionCol`).
    fn prediction_col(&self) -> Result<String> {
        string_of(self, "predictionCol")
    }

    /// The name of the label column (`labelCol`).
    fn label_col(&self) -> Result<String> {
        string_of(self, "labelCol")
    }

    /// The name of the features column (`featuresCol`).
    fn features_col(&self) -> Result<String> {
        string_of(self, "featuresCol")
    }

    /// The explained variance regression score (`explainedVariance`).
    fn explained_variance(&self) -> Result<f64> {
        double_of(self, "explainedVariance")
    }

    /// The mean absolute error (`meanAbsoluteError`).
    fn mean_absolute_error(&self) -> Result<f64> {
        double_of(self, "meanAbsoluteError")
    }

    /// The mean squared error (`meanSquaredError`).
    fn mean_squared_error(&self) -> Result<f64> {
        double_of(self, "meanSquaredError")
    }

    /// The root mean squared error (`rootMeanSquaredError`).
    fn root_mean_squared_error(&self) -> Result<f64> {
        double_of(self, "rootMeanSquaredError")
    }

    /// The coefficient of determination (`r2`).
    fn r2(&self) -> Result<f64> {
        double_of(self, "r2")
    }

    /// The coefficient of determination adjusted for the number of features (`r2adj`).
    fn r2adj(&self) -> Result<f64> {
        double_of(self, "r2adj")
    }

    /// The DataFrame of the residuals, the labels minus the predictions (`residuals`).
    fn residuals(&self) -> Result<DataFrame> {
        attribute_relation(self.summary_target(), "residuals", vec![])
    }

    /// The number of instances (`numInstances`).
    fn num_instances(&self) -> Result<i64> {
        let value = fetch_value(self.summary_target(), "numInstances", vec![])?;
        as_i64("numInstances", value)
    }

    /// The degrees of freedom (`degreesOfFreedom`).
    fn degrees_of_freedom(&self) -> Result<i64> {
        let value = fetch_value(self.summary_target(), "degreesOfFreedom", vec![])?;
        as_i64("degreesOfFreedom", value)
    }

    /// The weighted residuals of the deviance (`devianceResiduals`).
    fn deviance_residuals(&self) -> Result<Vec<f64>> {
        doubles_of(self, "devianceResiduals")
    }

    /// The standard errors of the coefficients and the intercept, of the normal solver
    /// (`coefficientStandardErrors`).
    fn coefficient_standard_errors(&self) -> Result<Vec<f64>> {
        doubles_of(self, "coefficientStandardErrors")
    }

    /// The t-statistics of the coefficients and the intercept, of the normal solver (`tValues`).
    fn t_values(&self) -> Result<Vec<f64>> {
        doubles_of(self, "tValues")
    }

    /// The two-sided p-values of the coefficients and the intercept, of the normal solver
    /// (`pValues`).
    fn p_values(&self) -> Result<Vec<f64>> {
        doubles_of(self, "pValues")
    }
}

fn string_of<S: MlSummary + ?Sized>(summary: &S, method: &str) -> Result<String> {
    as_string(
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

/// The summary of a linear regression model of a dataset (`LinearRegressionSummary`), of
/// [`LinearRegressionModel::evaluate`]. Its members are those of [`LinearRegressionSummaryApi`].
#[derive(Debug, Clone)]
pub struct LinearRegressionSummary {
    target: MlTarget,
}

impl MlSummary for LinearRegressionSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl LinearRegressionSummaryApi for LinearRegressionSummary {}

/// The summary of a linear regression model of its training dataset
/// (`LinearRegressionTrainingSummary`), of [`LinearRegressionModel::summary`]. Its members are
/// those of [`LinearRegressionSummaryApi`] and of [`TrainingSummary`].
#[derive(Debug, Clone)]
pub struct LinearRegressionTrainingSummary {
    target: MlTarget,
}

impl MlSummary for LinearRegressionTrainingSummary {
    fn summary_target(&self) -> &MlTarget {
        &self.target
    }
}

impl LinearRegressionSummaryApi for LinearRegressionTrainingSummary {}

impl TrainingSummary for LinearRegressionTrainingSummary {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    impl LinearRegressionModel {
        pub(in crate::ml) fn with_test_summary(train: &DataFrame) -> Self {
            let cached = MlRef::from_id(&train.session, "regression");
            Self {
                operator: MlOperator::new(LINEAR_REGRESSION_MODEL, OperatorType::Model),
                params: Params::new(),
                training_summary: Some(training_summary(&cached, train)),
                cached,
            }
        }
    }

    #[test]
    fn linear_regression_model_validates_the_reference_and_retains_its_metadata() {
        let session = offline_session();
        let estimator = LinearRegression::default().set_prediction_col("pred");
        assert_eq!(
            estimator.operator().name,
            "org.apache.spark.ml.regression.LinearRegression"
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
            "org.apache.spark.ml.regression.LinearRegressionModel"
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
}
