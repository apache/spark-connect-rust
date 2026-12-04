// SPDX-License-Identifier: Apache-2.0
//! Accelerated failure time survival regression estimator and fitted model.

use crate::dataframe::DataFrame;
use crate::ml::object::{FetchArg, MlValue};
use crate::ml::tree_api::{as_f64, as_vector, fetch_value};
use crate::ml::{
    fit_via_command, read_model, read_operator, CachedModel, Estimator, MlOperator, MlRef,
    MlVector, Model, OperatorType, Params, PredictionModel, Transformer,
};
use crate::session::SparkSession;
use spark_connect_core::error::Result;
use spark_connect_proto as proto;

/// Weibull accelerated failure time regression using Spark's JVM implementation.
///
/// Unset parameters use Spark's defaults.
#[derive(Debug, Clone)]
pub struct AFTSurvivalRegression {
    operator: MlOperator,
    params: Params,
}

impl AFTSurvivalRegression {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.regression.AFTSurvivalRegression",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<AFTSurvivalRegressionModel> {
        let cached = CachedModel::from_info(&info, session, "AFTSurvivalRegression")?;
        Ok(AFTSurvivalRegressionModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.regression.AFTSurvivalRegressionModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

ml_params! {
    AFTSurvivalRegression {
        set_aggregation_depth(value: i32) => "aggregationDepth", set_param_int32;
        aggregation_depth -> i32 = |this| this.params.int_or("aggregationDepth", 2);
        set_censor_col(value: &str) => "censorCol", set_param_string;
        censor_col -> &str = |this| this.params.string_or("censorCol", "censor");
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
        set_quantile_probabilities(value: impl IntoIterator<Item = f64>) => "quantileProbabilities",
            set_param_double_array;
        quantile_probabilities -> Vec<f64> = |this| this.params.double_array_opt(
            "quantileProbabilities").unwrap_or_else(|| vec![0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9,
            0.95, 0.99]);
        set_quantiles_col(value: &str) => "quantilesCol", set_param_string;
        quantiles_col -> Option<&str> = |this| this.params.string_opt("quantilesCol");
        set_tol(value: f64) => "tol", set_param_double;
        tol -> f64 = |this| this.params.double_or("tol", 1e-06);
    }
}

impl Default for AFTSurvivalRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(AFTSurvivalRegression, AFTSurvivalRegressionModel);

impl Estimator for AFTSurvivalRegression {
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
        Ok(Box::new(AFTSurvivalRegression::fit(self, df)?))
    }
}

/// A fitted regression model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the server-cached object until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct AFTSurvivalRegressionModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

ml_params! {
    AFTSurvivalRegressionModel {
        aggregation_depth -> i32 = |this| this.params.int_or("aggregationDepth", 2) =>
            "aggregationDepth";
        censor_col -> &str = |this| this.params.string_or("censorCol", "censor") => "censorCol";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        fit_intercept -> bool = |this| this.params.bool_or("fitIntercept", true) => "fitIntercept";
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        max_block_size_in_mb -> f64 = |this| this.params.double_or("maxBlockSizeInMB", 0.0) =>
            "maxBlockSizeInMB";
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100) => "maxIter";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_quantile_probabilities(value: impl IntoIterator<Item = f64>) => "quantileProbabilities",
            set_param_double_array;
        quantile_probabilities -> Vec<f64> = |this| this.params.double_array_opt(
            "quantileProbabilities").unwrap_or_else(|| vec![0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9,
            0.95, 0.99]);
        set_quantiles_col(value: &str) => "quantilesCol", set_param_string;
        quantiles_col -> Option<&str> = |this| this.params.string_opt("quantilesCol");
        tol -> f64 = |this| this.params.double_or("tol", 1e-06) => "tol";
    }
}

impl Transformer for AFTSurvivalRegressionModel {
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

impl Model for AFTSurvivalRegressionModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

const AFT_SURVIVAL_REGRESSION: &str = "org.apache.spark.ml.regression.AFTSurvivalRegression";
const AFT_SURVIVAL_REGRESSION_MODEL: &str =
    "org.apache.spark.ml.regression.AFTSurvivalRegressionModel";

impl AFTSurvivalRegression {
    /// Fit the model of `df`, as PySpark's `fit` returns an `AFTSurvivalRegressionModel`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<AFTSurvivalRegressionModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        self.model_from_info(info, &df.session)
    }

    /// The estimator saved at `path`, as `AFTSurvivalRegression.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) = read_operator(
            session,
            AFT_SURVIVAL_REGRESSION,
            OperatorType::Estimator,
            path,
        )?;
        Ok(Self { operator, params })
    }
}

impl AFTSurvivalRegressionModel {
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

    /// The scale of the model (`scale`).
    pub fn scale(&self) -> Result<f64> {
        as_f64(
            "scale",
            fetch_value(&self.model_target()?, "scale", vec![])?,
        )
    }

    /// The quantiles of the survival time of `features`, at the quantile probabilities of the
    /// model (`predictQuantiles`).
    pub fn predict_quantiles(&self, features: &MlVector) -> Result<MlVector> {
        let args = vec![FetchArg::Value(MlValue::Vector(features.clone()))];
        let value = fetch_value(&self.model_target()?, "predictQuantiles", args)?;
        as_vector("predictQuantiles", value)
    }

    /// The model saved at `path`, as `AFTSurvivalRegressionModel.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (cached, operator, params) = read_model(session, AFT_SURVIVAL_REGRESSION_MODEL, path)?;
        Ok(Self {
            operator,
            params,
            cached,
        })
    }
}

impl PredictionModel for AFTSurvivalRegressionModel {}
