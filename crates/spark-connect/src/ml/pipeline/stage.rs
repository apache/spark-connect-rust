// SPDX-License-Identifier: Apache-2.0
//! Estimator, transformer and model stages held by a pipeline.
use super::*;
use crate::ml::meta::{check_not_model, model_class, params_of_class};

/// A stage of a pipeline: an estimator, which a fit fits, a transformer, or a fitted model.
pub enum PipelineStage {
    Estimator(Box<dyn EstimatorStage>),
    Transformer(Box<dyn TransformerStage>),
    Model(Box<dyn Model>),
}

impl Clone for PipelineStage {
    fn clone(&self) -> Self {
        match self {
            Self::Estimator(e) => Self::Estimator(e.clone_stage()),
            Self::Transformer(t) => Self::Transformer(t.clone_stage()),
            Self::Model(m) => Self::Model(m.clone_box()),
        }
    }
}

impl std::fmt::Debug for PipelineStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, operator) = match self {
            Self::Estimator(e) => ("Estimator", e.operator()),
            Self::Transformer(t) => ("Transformer", t.operator()),
            Self::Model(m) => ("Model", m.operator()),
        };
        write!(f, "{kind}({}, {})", operator.name, operator.uid)
    }
}

impl PipelineStage {
    /// The stage of the estimator `estimator`.
    pub fn estimator(estimator: impl EstimatorStage + 'static) -> Self {
        Self::Estimator(Box::new(estimator))
    }

    /// The stage of the transformer `transformer`, which is no model: a fitted model is a stage of
    /// [`Self::model`], which a save writes by the model's server-side object. A fitted model given
    /// here fails at the save, as the stage has no object to write it by.
    pub fn transformer(transformer: impl TransformerStage + 'static) -> Self {
        Self::Transformer(Box::new(transformer))
    }

    /// The stage of the fitted model `model`.
    pub fn model(model: Box<dyn Model>) -> Self {
        Self::Model(model)
    }

    /// The operator of the stage (its class and uid).
    pub fn operator(&self) -> &MlOperator {
        match self {
            Self::Estimator(e) => e.operator(),
            Self::Transformer(t) => t.operator(),
            Self::Model(m) => m.operator(),
        }
    }

    /// The uid of the stage, as PySpark's `stage.uid`.
    pub fn uid(&self) -> &str {
        &self.operator().uid
    }

    /// Whether the stage is an estimator, which a pipeline fits.
    pub fn is_estimator(&self) -> bool {
        matches!(self, Self::Estimator(_))
    }

    /// Set the values of `map` of the params of the stage, as `stage.copy(extra)` of PySpark.
    pub fn apply_param_map(&mut self, map: &ParamMap) -> Result<()> {
        match self {
            Self::Estimator(e) => e.apply_param_map(map),
            Self::Transformer(t) => t.apply_param_map(map),
            Self::Model(m) => m.apply_param_map(map),
        }
    }

    /// The transform of `df` by the stage, a transformer or a model.
    pub fn transform(&mut self, df: &DataFrame) -> Result<DataFrame> {
        match self {
            Self::Transformer(t) => t.transform(df),
            Self::Model(m) => m.transform(df),
            Self::Estimator(e) => Err(SparkError::value_msg(format!(
                "{} is an estimator, which does not transform",
                e.operator().uid
            ))),
        }
    }

    /// The writer of the stage, of its own format: of the server's class, or of PySpark's Python
    /// format of a meta-algorithm.
    pub fn write(&self) -> Result<MlWriter> {
        match self {
            Self::Estimator(e) => Ok(e.write()),
            Self::Transformer(t) => {
                check_not_model(t.operator())?;
                Ok(MlWriter::operator(t.operator(), t.params()))
            }
            Self::Model(m) => m.write(),
        }
    }
}

/// An estimator of the server's class `operator.name` that a load reads, of no class of this
/// crate that it knows: it fits as every estimator does, by the server's `Fit` of its operator and
/// params.
#[derive(Debug, Clone)]
pub struct OperatorEstimator {
    operator: MlOperator,
    params: Params,
}

impl OperatorEstimator {
    /// The estimator of the operator `operator` (its class and uid) and the params `params`.
    pub fn new(operator: MlOperator, params: Params) -> Self {
        Self { operator, params }
    }
}

impl Estimator for OperatorEstimator {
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

    fn fit_impl(&mut self, df: &DataFrame) -> Result<Box<dyn Model>> {
        let info = fit_via_command(&self.operator, &self.params, df)?;
        let object = CachedModel::from_info(&info, &df.session, &self.operator.name)?;
        // The model of the uid of the estimator, as the server makes it, of the JVM class that
        // PySpark's `_create_model` names, with the params of that class only: PySpark's model
        // copies the params of the estimator that the model has.
        let class = model_class(&self.operator.name);
        let operator = MlOperator::with_uid(
            &class,
            info.uid.as_deref().unwrap_or(&self.operator.uid),
            OperatorType::Model,
        );
        let params = params_of_class(&self.params, &class);
        Ok(Box::new(ObjectModel::new(object, operator, params)))
    }
}

/// A transformer of the server's class `operator.name` that a load reads (see
/// [`OperatorEstimator`]): it transforms by the server's transform of its operator and params.
#[derive(Debug, Clone)]
pub struct OperatorTransformer {
    operator: MlOperator,
    params: Params,
}

impl OperatorTransformer {
    /// The transformer of the operator `operator` and the params `params`.
    pub fn new(operator: MlOperator, params: Params) -> Self {
        Self { operator, params }
    }
}

impl Transformer for OperatorTransformer {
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

    fn transform_impl(&mut self, df: &DataFrame) -> Result<DataFrame> {
        let ml_relation = proto::Relation {
            rel_type: Some(proto::relation::RelType::MlRelation(Box::new(
                operator_transform(
                    proto::ml_relation::transform::Operator::Transformer(self.operator.to_proto()),
                    &self.params,
                )?,
            ))),
            ..Default::default()
        };
        Ok(transform_of(df, ml_relation, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fitted_model_is_no_transformer_stage() {
        // A model given as a transformer has no server-side object to save by (see
        // `PipelineStage::model`), so a save of it fails, and so does a validator's of a pipeline
        // that holds it.
        let session = SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .expect("session");
        let model = ObjectModel::new(
            MlRef::from_id(&session, "fitted"),
            MlOperator::new(
                "org.apache.spark.ml.classification.LinearSVCModel",
                OperatorType::Model,
            ),
            Params::new(),
        );
        let stage = PipelineStage::transformer(model.clone());
        let error = stage.write().expect_err("a model as a transformer");
        assert!(error.to_string().contains("is a fitted model"), "{error}");
        let as_model = PipelineStage::model(Box::new(model));
        assert!(as_model.write().is_ok());
        assert!(PipelineStage::transformer(VectorAssembler::new())
            .write()
            .is_ok());
    }
}
