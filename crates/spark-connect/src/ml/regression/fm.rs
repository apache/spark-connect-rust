// SPDX-License-Identifier: Apache-2.0
//! Factorization machines regressor and fitted model.

use crate::dataframe::DataFrame;
use crate::ml::value::as_matrix;
use crate::ml::value::{as_f64, as_vector, fetch_value};
use crate::ml::{
    fit_via_command, java_string_hash, read_model, read_operator, CachedModel, Estimator, MlMatrix,
    MlOperator, MlRef, MlVector, Model, OperatorType, Params, PredictionModel, Transformer,
};
use crate::session::SparkSession;
use spark_connect_core::error::Result;
use spark_connect_proto as proto;

/// Factorization machines regression using Spark's JVM implementation.
///
/// Unset parameters use Spark's defaults.
#[derive(Debug, Clone)]
pub struct FMRegressor {
    operator: MlOperator,
    params: Params,
}

impl FMRegressor {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.regression.FMRegressor",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<FMRegressionModel> {
        let cached = CachedModel::from_info(&info, session, "FMRegressor")?;
        Ok(FMRegressionModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.regression.FMRegressionModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

ml_params! {
    FMRegressor {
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
        set_reg_param(value: f64) => "regParam", set_param_double;
        reg_param -> f64 = |this| this.params.double_or("regParam", 0.0);
        set_seed(value: i64) => "seed", set_param_int_narrow;
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.regression.FMRegressor"));
        set_solver(value: &str) => "solver", set_param_string;
        solver -> &str = |this| this.params.string_or("solver", "adamW");
        set_step_size(value: f64) => "stepSize", set_param_double;
        step_size -> f64 = |this| this.params.double_or("stepSize", 1.0);
        set_tol(value: f64) => "tol", set_param_double;
        tol -> f64 = |this| this.params.double_or("tol", 1e-06);
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl Default for FMRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(FMRegressor, FMRegressionModel);

impl Estimator for FMRegressor {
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
        Ok(Box::new(FMRegressor::fit(self, df)?))
    }
}

/// A fitted regression model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the server-cached object until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct FMRegressionModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

ml_params! {
    FMRegressionModel {
        factor_size -> i32 = |this| this.params.int_or("factorSize", 8) => "factorSize";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        fit_intercept -> bool = |this| this.params.bool_or("fitIntercept", true) => "fitIntercept";
        fit_linear -> bool = |this| this.params.bool_or("fitLinear", true) => "fitLinear";
        init_std -> f64 = |this| this.params.double_or("initStd", 0.01) => "initStd";
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        max_iter -> i32 = |this| this.params.int_or("maxIter", 100) => "maxIter";
        mini_batch_fraction -> f64 = |this| this.params.double_or("miniBatchFraction", 1.0) =>
            "miniBatchFraction";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        reg_param -> f64 = |this| this.params.double_or("regParam", 0.0) => "regParam";
        seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash(
            "org.apache.spark.ml.regression.FMRegressionModel")) => "seed";
        solver -> &str = |this| this.params.string_or("solver", "adamW") => "solver";
        step_size -> f64 = |this| this.params.double_or("stepSize", 1.0) => "stepSize";
        tol -> f64 = |this| this.params.double_or("tol", 1e-06) => "tol";
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl Transformer for FMRegressionModel {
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

impl Model for FMRegressionModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

const FM_REGRESSOR: &str = "org.apache.spark.ml.regression.FMRegressor";
const FM_REGRESSION_MODEL: &str = "org.apache.spark.ml.regression.FMRegressionModel";

impl FMRegressor {
    /// Fit the model of `df`, as PySpark's `fit` returns an `FMRegressionModel`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<FMRegressionModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        self.model_from_info(info, &df.session)
    }

    /// The estimator saved at `path`, as `FMRegressor.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) =
            read_operator(session, FM_REGRESSOR, OperatorType::Estimator, path)?;
        Ok(Self { operator, params })
    }
}

impl FMRegressionModel {
    /// The intercept (`intercept`).
    pub fn intercept(&self) -> Result<f64> {
        as_f64(
            "intercept",
            fetch_value(&self.model_target()?, "intercept", vec![])?,
        )
    }

    /// The coefficients of the linear term (`linear`).
    pub fn linear(&self) -> Result<MlVector> {
        as_vector(
            "linear",
            fetch_value(&self.model_target()?, "linear", vec![])?,
        )
    }

    /// The factors of the pairwise interactions, a matrix of a row per feature (`factors`).
    pub fn factors(&self) -> Result<MlMatrix> {
        as_matrix(
            "factors",
            fetch_value(&self.model_target()?, "factors", vec![])?,
        )
    }

    /// The model saved at `path`, as `FMRegressionModel.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (cached, operator, params) = read_model(session, FM_REGRESSION_MODEL, path)?;
        Ok(Self {
            operator,
            params,
            cached,
        })
    }
}

impl PredictionModel for FMRegressionModel {}
