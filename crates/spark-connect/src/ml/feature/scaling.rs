// SPDX-License-Identifier: Apache-2.0
//! Feature scaling and vector normalization.
use super::*;

/// Concrete implementation: StandardScaler Estimator.
///
/// Scales features to have mean 0 and standard deviation 1.
#[derive(Debug, Clone)]
pub struct StandardScaler {
    operator: MlOperator,
    params: Params,
}

impl StandardScaler {
    /// Create a new StandardScaler with default parameters.
    pub fn new() -> Self {
        StandardScaler {
            operator: MlOperator::new(
                "org.apache.spark.ml.feature.StandardScaler",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    pub(super) fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<StandardScalerModel> {
        let cached = CachedModel::from_info(&info, session, "StandardScaler")?;
        Ok(StandardScalerModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.feature.StandardScalerModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

ml_params! {
    StandardScaler {
        set_input_col(value: &str) => "inputCol", set_param_string;
        input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
        set_output_col(value: &str) => "outputCol", set_param_string;
        output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
        set_with_mean(value: bool) => "withMean", set_param_bool;
        with_mean -> bool = |this| this.params.bool_or("withMean", false);
        set_with_std(value: bool) => "withStd", set_param_bool;
        with_std -> bool = |this| this.params.bool_or("withStd", true);
    }
}

impl Default for StandardScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl Estimator for StandardScaler {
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
        // The server fits the scaler and caches the model, as PySpark does.
        let info = fit_via_command(&self.operator, &self.params, df)?;
        Ok(Box::new(self.model_from_info(info, &df.session)?))
    }
}

/// StandardScalerModel: a StandardScaler fitted by Spark Connect and cached for its fitting
/// session. Its transform refers to the cached model, as a fitted PySpark model's does.
#[derive(Debug, Clone)]
pub struct StandardScalerModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

impl Transformer for StandardScalerModel {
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

impl Model for StandardScalerModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

ml_params! {
    StandardScalerModel {
        set_input_col(value: &str) => "inputCol", set_param_string;
        input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
        set_output_col(value: &str) => "outputCol", set_param_string;
        output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
        with_mean -> bool = |this| this.params.bool_or("withMean", false) => "withMean";
        with_std -> bool = |this| this.params.bool_or("withStd", true) => "withStd";
    }
}

impl StandardScalerModel {
    /// The mean of each feature, as `StandardScalerModel.mean`.
    pub fn mean(&self) -> MlResult<MlVector> {
        vector_of("mean", model_value(&self.cached, "mean")?)
    }

    /// The standard deviation of each feature, as `StandardScalerModel.std`.
    pub fn std(&self) -> MlResult<MlVector> {
        vector_of("std", model_value(&self.cached, "std")?)
    }
}

typed_feature_estimator!(StandardScaler, StandardScalerModel);

/// MaxAbsScaler Estimator: rescales each feature to range [-1, 1].
#[derive(Debug, Clone)]
pub struct MaxAbsScaler {
    operator: MlOperator,
    params: Params,
}

impl MaxAbsScaler {
    pub fn new() -> Self {
        MaxAbsScaler {
            operator: MlOperator::new(
                "org.apache.spark.ml.feature.MaxAbsScaler",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    pub(super) fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<MaxAbsScalerModel> {
        let cached = CachedModel::from_info(&info, session, "MaxAbsScaler")?;
        Ok(MaxAbsScalerModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.feature.MaxAbsScalerModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

ml_params! {
    MaxAbsScaler {
        set_input_col(value: &str) => "inputCol", set_param_string;
        input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
        set_output_col(value: &str) => "outputCol", set_param_string;
        output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    }
}

impl Default for MaxAbsScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl Estimator for MaxAbsScaler {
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
        // The server fits the scaler and caches the model, as PySpark does.
        let info = fit_via_command(&self.operator, &self.params, df)?;
        Ok(Box::new(self.model_from_info(info, &df.session)?))
    }
}

/// MaxAbsScalerModel: a MaxAbsScaler fitted by Spark Connect and cached for its fitting
/// session. Its transform refers to the cached model, as a fitted PySpark model's does.
#[derive(Debug, Clone)]
pub struct MaxAbsScalerModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

impl Transformer for MaxAbsScalerModel {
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

impl Model for MaxAbsScalerModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

ml_params! {
    MaxAbsScalerModel {
        set_input_col(value: &str) => "inputCol", set_param_string;
        input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
        set_output_col(value: &str) => "outputCol", set_param_string;
        output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    }
}

impl MaxAbsScalerModel {
    /// The maximum absolute value of each feature, as `MaxAbsScalerModel.maxAbs`.
    pub fn max_abs(&self) -> MlResult<MlVector> {
        vector_of("maxAbs", model_value(&self.cached, "maxAbs")?)
    }
}

typed_feature_estimator!(MaxAbsScaler, MaxAbsScalerModel);

feature_estimator!(
    MinMaxScaler,
    MinMaxScalerModel,
    "MinMaxScalerModel",
    ["inputCol", "max", "min", "outputCol"]
);
feature_params! { MinMaxScaler {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_max(value: f64) => "max", set_param_double; max -> f64 = |this| this.params.double_or("max", 1.0);
    set_min(value: f64) => "min", set_param_double; min -> f64 = |this| this.params.double_or("min", 0.0);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }
feature_params! { MinMaxScalerModel {
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_max(value: f64) => "max", set_param_double;
    max -> f64 = |this| this.params.double_or("max", 1.0);
    set_min(value: f64) => "min", set_param_double;
    min -> f64 = |this| this.params.double_or("min", 0.0);
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

impl MinMaxScalerModel {
    /// The minimum of each feature, as `MinMaxScalerModel.originalMin`.
    pub fn original_min(&self) -> MlResult<MlVector> {
        vector_of("originalMin", model_value(&self.cached, "originalMin")?)
    }

    /// The maximum of each feature, as `MinMaxScalerModel.originalMax`.
    pub fn original_max(&self) -> MlResult<MlVector> {
        vector_of("originalMax", model_value(&self.cached, "originalMax")?)
    }
}

feature_estimator!(
    RobustScaler,
    RobustScalerModel,
    "RobustScalerModel",
    [
        "inputCol",
        "lower",
        "outputCol",
        "relativeError",
        "upper",
        "withCentering",
        "withScaling"
    ]
);
feature_params! { RobustScaler {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_lower(value: f64) => "lower", set_param_double; lower -> f64 = |this| this.params.double_or("lower", 0.25);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_relative_error(value: f64) => "relativeError", set_param_double; relative_error -> f64 = |this| this.params.double_or("relativeError", 0.001);
    set_upper(value: f64) => "upper", set_param_double; upper -> f64 = |this| this.params.double_or("upper", 0.75);
    set_with_centering(value: bool) => "withCentering", set_param_bool; with_centering -> bool = |this| this.params.bool_or("withCentering", false);
    set_with_scaling(value: bool) => "withScaling", set_param_bool; with_scaling -> bool = |this| this.params.bool_or("withScaling", true);
} }
feature_params! { RobustScalerModel {
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    lower -> f64 = |this| this.params.double_or("lower", 0.25) => "lower";
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    relative_error -> f64 =
        |this| this.params.double_or("relativeError", 0.001) => "relativeError";
    upper -> f64 = |this| this.params.double_or("upper", 0.75) => "upper";
    with_centering -> bool =
        |this| this.params.bool_or("withCentering", false) => "withCentering";
    with_scaling -> bool = |this| this.params.bool_or("withScaling", true) => "withScaling";
} }

impl RobustScalerModel {
    /// The median of each feature, as `RobustScalerModel.median`.
    pub fn median(&self) -> MlResult<MlVector> {
        vector_of("median", model_value(&self.cached, "median")?)
    }

    /// The quantile range of each feature, as `RobustScalerModel.range`.
    pub fn range(&self) -> MlResult<MlVector> {
        vector_of("range", model_value(&self.cached, "range")?)
    }
}

feature_transformer!(Normalizer);
feature_params! { Normalizer {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_p(value: f64) => "p", set_param_double; p -> f64 = |this| this.params.double_or("p", 2.0);
} }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_standard_scaler_creation() {
        let scaler = StandardScaler::new()
            .set_input_col("my_features")
            .set_output_col("my_scaled");

        assert_eq!(scaler.input_col(), Some("my_features"));
        assert_eq!(scaler.output_col(), "my_scaled");
    }

    #[test]
    fn test_standard_scaler_with_mean() {
        // As Spark's default, the features are not centered unless the setter says so.
        let scaler = StandardScaler::new();
        assert!(!scaler.with_mean());
        assert!(scaler.params().get_param("withMean").is_none());

        let scaler = StandardScaler::new().set_with_mean(true);
        assert!(scaler.with_mean());
        let bool_param = scaler.params().get_param("withMean").unwrap();
        let Some(proto::expression::ExprType::Literal(literal)) = &bool_param.expr_type else {
            panic!("withMean is not a literal");
        };
        assert_eq!(
            literal.literal_type,
            Some(proto::expression::literal::LiteralType::Boolean(true))
        );

        let scaler = scaler.set_with_mean(false);
        assert!(!scaler.with_mean());
    }

    #[test]
    fn test_max_abs_scaler_creation() {
        let scaler = MaxAbsScaler::new()
            .set_input_col("features")
            .set_output_col("scaled");

        assert_eq!(scaler.input_col(), Some("features"));
        assert_eq!(scaler.output_col(), "scaled");
    }

    #[test]
    fn test_max_abs_scaler_operator_name() {
        let scaler = MaxAbsScaler::new();
        let op = scaler.operator();
        assert_eq!(op.name, "org.apache.spark.ml.feature.MaxAbsScaler");
        assert_eq!(op.op_type, OperatorType::Estimator);
    }
}
