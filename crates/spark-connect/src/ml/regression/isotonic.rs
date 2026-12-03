// SPDX-License-Identifier: Apache-2.0
//! Isotonic regression estimator and fitted model.
//! It predicts from a single feature value and does not implement [`crate::ml::PredictionModel`].

use crate::dataframe::DataFrame;
use crate::ml::object::{FetchArg, MlValue};
use crate::ml::tree_api::{as_f64, as_i32, as_vector, fetch_value};
use crate::ml::{
    fit_via_command, read_model, read_operator, CachedModel, Estimator, MlOperator, MlRef,
    MlVector, Model, OperatorType, Params, Transformer,
};
use crate::session::SparkSession;
use spark_connect_core::error::Result;
use spark_connect_proto as proto;

/// Univariate isotonic or antitonic regression using Spark's JVM implementation.
///
/// Unset parameters use Spark's defaults.
#[derive(Debug, Clone)]
pub struct IsotonicRegression {
    operator: MlOperator,
    params: Params,
}

impl IsotonicRegression {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.regression.IsotonicRegression",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<IsotonicRegressionModel> {
        let cached = CachedModel::from_info(&info, session, "IsotonicRegression")?;
        Ok(IsotonicRegressionModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.regression.IsotonicRegressionModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

ml_params! {
    IsotonicRegression {
        set_feature_index(value: i32) => "featureIndex", set_param_int32;
        feature_index -> i32 = |this| this.params.int_or("featureIndex", 0);
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_isotonic(value: bool) => "isotonic", set_param_bool;
        isotonic -> bool = |this| this.params.bool_or("isotonic", true);
        set_label_col(value: &str) => "labelCol", set_param_string;
        label_col -> &str = |this| this.params.string_or("labelCol", "label");
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

impl Default for IsotonicRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(IsotonicRegression, IsotonicRegressionModel);

impl Estimator for IsotonicRegression {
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
        Ok(Box::new(IsotonicRegression::fit(self, df)?))
    }
}

/// A fitted regression model fitted by Spark Connect.
///
/// Obtain it through [`Estimator::fit`]. The model, its clones and transformed
/// DataFrames retain the server-cached object until the last owner is dropped.
#[derive(Debug, Clone)]
pub struct IsotonicRegressionModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

ml_params! {
    IsotonicRegressionModel {
        set_feature_index(value: i32) => "featureIndex", set_param_int32;
        feature_index -> i32 = |this| this.params.int_or("featureIndex", 0);
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        isotonic -> bool = |this| this.params.bool_or("isotonic", true) => "isotonic";
        label_col -> &str = |this| this.params.string_or("labelCol", "label") => "labelCol";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

impl Transformer for IsotonicRegressionModel {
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

impl Model for IsotonicRegressionModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

const ISOTONIC_REGRESSION: &str = "org.apache.spark.ml.regression.IsotonicRegression";
const ISOTONIC_REGRESSION_MODEL: &str = "org.apache.spark.ml.regression.IsotonicRegressionModel";

impl IsotonicRegression {
    /// Fit the model of `df`, as PySpark's `fit` returns an `IsotonicRegressionModel`.
    pub fn fit(&mut self, df: &DataFrame) -> Result<IsotonicRegressionModel> {
        self.ensure_operator();
        let info = fit_via_command(&self.operator, &self.params, df)?;
        self.model_from_info(info, &df.session)
    }

    /// The estimator saved at `path`, as `IsotonicRegression.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (operator, params) =
            read_operator(session, ISOTONIC_REGRESSION, OperatorType::Estimator, path)?;
        Ok(Self { operator, params })
    }
}

impl IsotonicRegressionModel {
    /// The boundaries of the feature, in increasing order, of the intervals of the piecewise linear
    /// function (`boundaries`).
    pub fn boundaries(&self) -> Result<MlVector> {
        let value = fetch_value(&self.model_target()?, "boundaries", vec![])?;
        as_vector("boundaries", value)
    }

    /// The prediction at each boundary (`predictions`).
    pub fn predictions(&self) -> Result<MlVector> {
        let value = fetch_value(&self.model_target()?, "predictions", vec![])?;
        as_vector("predictions", value)
    }

    /// The number of features that the model was trained on (`numFeatures`).
    pub fn num_features(&self) -> Result<i32> {
        let value = fetch_value(&self.model_target()?, "numFeatures", vec![])?;
        as_i32("numFeatures", value)
    }

    /// The prediction of the feature value `value` (`predict`).
    pub fn predict(&self, value: f64) -> Result<f64> {
        let args = vec![FetchArg::Value(MlValue::Double(value))];
        as_f64(
            "predict",
            fetch_value(&self.model_target()?, "predict", args)?,
        )
    }

    /// The model saved at `path`, as `IsotonicRegressionModel.load` of PySpark.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (cached, operator, params) = read_model(session, ISOTONIC_REGRESSION_MODEL, path)?;
        Ok(Self {
            operator,
            params,
            cached,
        })
    }
}
