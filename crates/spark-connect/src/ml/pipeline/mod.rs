// SPDX-License-Identifier: Apache-2.0
//! Pipeline estimators and fitted models execute their stages in order on the client.
use super::*;
use spark_connect_core::error::Result;

mod persistence;
pub use persistence::load_stage;
mod stage;
pub use stage::{OperatorEstimator, OperatorTransformer, PipelineStage};

pub(super) const PIPELINE_CLASS: &str = "pyspark.ml.pipeline.Pipeline";
pub(super) const PIPELINE_MODEL_CLASS: &str = "pyspark.ml.pipeline.PipelineModel";

/// PySpark's `Pipeline`: a sequence of stages, of estimators and transformers, which a fit fits in
/// order (`Pipeline._fit`) into a [`PipelineModel`].
#[derive(Debug, Clone)]
pub struct Pipeline {
    operator: MlOperator,
    params: Params,
    stages: Vec<PipelineStage>,
}

impl Pipeline {
    /// The names of PySpark's params of the class.
    pub const PARAM_NAMES: &'static [&'static str] = &["stages"];

    /// A pipeline of no stages, of a new uid (`Pipeline_<12 hex digits>`).
    pub fn new() -> Self {
        Pipeline {
            operator: MlOperator::new("org.apache.spark.ml.Pipeline", OperatorType::Estimator),
            params: Params::new(),
            stages: Vec::new(),
        }
    }

    /// The pipeline of the stages `stages`, as `setStages`.
    pub fn set_stages(mut self, stages: impl IntoIterator<Item = PipelineStage>) -> Self {
        self.stages = stages.into_iter().collect();
        self
    }

    /// The stages, as `getStages`.
    pub fn stages(&self) -> &[PipelineStage] {
        &self.stages
    }

    /// The uid, as PySpark's `uid`.
    pub fn uid(&self) -> &str {
        &self.operator.uid
    }

    /// A copy of the pipeline, as `Pipeline.copy(extra)`: of the same uid, of copies of its
    /// stages, each with the values of `extra` of its params.
    pub fn copy(&self, extra: &ParamMap) -> Result<Self> {
        let mut that = self.clone();
        that.apply_param_map(extra)?;
        Ok(that)
    }

    /// Load the pipeline saved at `path` of PySpark's Python format, as `PipelineReader.load`.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (uid, stages) = persistence::load_with_stages(session, path)?;
        Ok(Pipeline {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.Pipeline",
                &uid,
                OperatorType::Estimator,
            ),
            params: Params::new(),
            stages,
        })
    }

    /// The fit of `df`, as `Pipeline._fit`, of the typed model.
    pub fn fit_pipeline(&mut self, df: &DataFrame) -> Result<PipelineModel> {
        let last_estimator = self.stages.iter().rposition(PipelineStage::is_estimator);
        let mut dataset = df.clone();
        let mut transformers = Vec::with_capacity(self.stages.len());
        for (i, stage) in self.stages.iter_mut().enumerate() {
            match (last_estimator, stage) {
                (Some(last), PipelineStage::Estimator(estimator)) if i <= last => {
                    let mut fitted = fit_stage(estimator.as_mut(), &dataset)?;
                    if i < last {
                        dataset = fitted.transform(&dataset)?;
                    }
                    transformers.push(fitted);
                }
                (Some(last), stage) if i <= last => {
                    dataset = stage.transform(&dataset)?;
                    transformers.push(stage.clone());
                }
                (_, stage) => transformers.push(stage.clone()),
            }
        }
        Ok(PipelineModel::of_stages(transformers))
    }
}

/// The stage that a pipeline's fit gives for the estimator `estimator`, as PySpark's `fit` does: a
/// QuantileDiscretizer gives a Bucketizer of its own new uid (see
/// [`QuantileDiscretizer::fit_bucketizer`]), and any other estimator its model.
fn fit_stage(estimator: &mut dyn EstimatorStage, df: &DataFrame) -> Result<PipelineStage> {
    let discretizer = estimator
        .as_any_stage()
        .and_then(|any| any.downcast_ref::<QuantileDiscretizer>())
        .cloned();
    match discretizer {
        Some(mut discretizer) => Ok(PipelineStage::transformer(discretizer.fit_bucketizer(df)?)),
        None => Ok(PipelineStage::Model(estimator.fit(df)?)),
    }
}

impl Default for Pipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(Pipeline, PipelineModel, scoped fit_pipeline);

impl Estimator for Pipeline {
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
        Ok(Box::new(self.fit_pipeline(df)?))
    }

    fn apply_param_map(&mut self, map: &ParamMap) -> Result<()> {
        for stage in &mut self.stages {
            stage.apply_param_map(map)?;
        }
        Ok(())
    }

    fn write(&self) -> MlWriter {
        persistence::writer(PIPELINE_CLASS, &self.operator.uid, &self.stages)
    }
}

/// PySpark's `PipelineModel`: the transformers and models of a pipeline's fit, which transform in
/// order (`PipelineModel._transform`).
#[derive(Debug, Clone)]
pub struct PipelineModel {
    operator: MlOperator,
    params: Params,
    stages: Vec<PipelineStage>,
}

impl PipelineModel {
    /// The names of PySpark's params of the class (none).
    pub const PARAM_NAMES: &'static [&'static str] = &[];

    /// The model of the stages `stages`, of a new uid, as `PipelineModel(stages)`.
    pub fn of_stages(stages: Vec<PipelineStage>) -> Self {
        Self {
            operator: MlOperator::new("org.apache.spark.ml.PipelineModel", OperatorType::Model),
            params: Params::new(),
            stages,
        }
    }

    /// The stages, as `stages`.
    pub fn stages(&self) -> &[PipelineStage] {
        &self.stages
    }

    /// The uid, as PySpark's `uid`.
    pub fn uid(&self) -> &str {
        &self.operator.uid
    }

    /// A copy of the model, as `PipelineModel.copy(extra)`: of a new uid, of copies of its stages,
    /// each with the values of `extra` of its params.
    pub fn copy(&self, extra: &ParamMap) -> Result<Self> {
        let mut stages = self.stages.clone();
        for stage in &mut stages {
            stage.apply_param_map(extra)?;
        }
        Ok(Self::of_stages(stages))
    }

    /// Load the model saved at `path` of PySpark's Python format, as `PipelineModelReader.load`.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let (uid, stages) = persistence::load_with_stages(session, path)?;
        Ok(Self {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.PipelineModel",
                &uid,
                OperatorType::Model,
            ),
            params: Params::new(),
            stages,
        })
    }
}

impl Transformer for PipelineModel {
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
        let mut dataset = df.clone();
        for stage in &mut self.stages {
            dataset = stage.transform(&dataset)?;
        }
        Ok(dataset)
    }

    fn apply_param_map(&mut self, map: &ParamMap) -> Result<()> {
        for stage in &mut self.stages {
            stage.apply_param_map(map)?;
        }
        Ok(())
    }
}

impl Model for PipelineModel {
    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }

    /// Of the models among the stages, of their training summaries.
    fn held_parts(&self) -> Vec<crate::gc::PartRef<'_>> {
        self.stages
            .iter()
            .flat_map(|stage| match stage {
                PipelineStage::Model(model) => model.held_parts(),
                PipelineStage::Estimator(_) | PipelineStage::Transformer(_) => Vec::new(),
            })
            .collect()
    }

    fn clear_held_parts(&mut self) {
        for stage in &mut self.stages {
            if let PipelineStage::Model(model) = stage {
                model.clear_held_parts();
            }
        }
    }

    fn write(&self) -> Result<MlWriter> {
        Ok(persistence::writer(
            PIPELINE_MODEL_CLASS,
            &self.operator.uid,
            &self.stages,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;

    #[test]
    fn test_pipeline_creation() {
        let assembler = VectorAssembler::new();
        let svc = LinearSVC::new();
        let pipeline = Pipeline::new().set_stages(vec![
            PipelineStage::transformer(assembler.clone()),
            PipelineStage::estimator(svc.clone()),
        ]);
        assert_eq!(pipeline.stages().len(), 2);
        assert_eq!(pipeline.stages()[0].uid(), assembler.operator().uid);
        assert!(!pipeline.stages()[0].is_estimator());
        assert_eq!(pipeline.stages()[1].uid(), svc.operator().uid);
        assert!(pipeline.stages()[1].is_estimator());
        assert!(pipeline.uid().starts_with("Pipeline_"));
    }

    #[test]
    fn test_pipeline_operator_name() {
        let pipeline = Pipeline::new();
        let op = pipeline.operator();
        assert_eq!(op.name, "org.apache.spark.ml.Pipeline");
        assert_eq!(op.op_type, OperatorType::Estimator);
    }

    #[test]
    fn fit_multiple_applies_overrides_only_to_the_targeted_stage() {
        let df = offline_session().range(1).unwrap();
        let first = PipelineStage::transformer(VectorAssembler::new().set_output_col("first"));
        let second = PipelineStage::transformer(VectorAssembler::new().set_output_col("second"));
        let maps = [
            ParamMap::new().put(second.uid(), "outputCol", MlValue::String("changed".into())),
            ParamMap::new(),
        ];
        let pipeline = Pipeline::new().set_stages([first, second]);
        let models: Vec<PipelineModel> = pipeline.fit_multiple(&df, &maps).unwrap();

        let outputs = |stages: &[PipelineStage]| -> Vec<String> {
            stages
                .iter()
                .map(|stage| {
                    let PipelineStage::Transformer(t) = stage else {
                        panic!("expected a transformer")
                    };
                    t.params().string_opt("outputCol").unwrap().to_owned()
                })
                .collect()
        };
        assert_eq!(models.len(), 2);
        assert_eq!(outputs(models[0].stages()), ["first", "changed"]);
        assert_eq!(outputs(models[1].stages()), ["first", "second"]);
        assert_eq!(outputs(pipeline.stages()), ["first", "second"]);
    }

    #[test]
    fn pipelines_of_no_estimator_fit_without_a_request() {
        // As `Pipeline._fit`: the stages after the last estimator (of none, all of them) are
        // kept as they are, in a model of a new uid that transforms by each in order.
        let s = offline_session();
        let df = s.range(3).unwrap();
        let mut empty = Pipeline::new();
        let mut model = empty.fit(&df).unwrap();
        assert!(model.operator().uid.starts_with("PipelineModel_"));
        assert_ne!(model.operator().uid, empty.uid());
        assert_eq!(
            format!("{:?}", model.transform(&df).unwrap().plan()),
            format!("{:?}", df.plan())
        );
        let assembler = VectorAssembler::new().set_input_cols(vec!["id"]);
        let mut only_transformers =
            Pipeline::new().set_stages(vec![PipelineStage::transformer(assembler.clone())]);
        let model = only_transformers.fit_pipeline(&df).unwrap();
        assert_eq!(model.stages().len(), 1);
        assert_eq!(model.stages()[0].uid(), assembler.operator().uid);
    }
}
