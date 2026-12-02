// SPDX-License-Identifier: Apache-2.0
//! Save and load pipeline metadata and the stages stored under it.
use super::*;
use crate::ml::meta::{
    load_python_metadata, metadata_item, metadata_str, python_class_of, ONE_VS_REST_CLASS,
    ONE_VS_REST_MODEL_CLASS, QUANTILE_DISCRETIZER_CLASS,
};
use crate::ml::stage_kinds::STAGE_KINDS;
use crate::ml::tuning::{
    CROSS_VALIDATOR_CLASS, CROSS_VALIDATOR_MODEL_CLASS, TRAIN_VALIDATION_SPLIT_CLASS,
    TRAIN_VALIDATION_SPLIT_MODEL_CLASS,
};
use std::collections::HashMap;
use std::sync::Arc;

pub(super) fn writer(class: &'static str, uid: &str, stages: &[PipelineStage]) -> MlWriter {
    MlWriter::meta(Arc::new(StagesSave {
        class,
        uid: uid.to_owned(),
        stages: stages.to_vec(),
    }))
}

/// The save of a pipeline or a pipeline model, as `PipelineSharedReadWrite.saveImpl`: the metadata
/// of the uids of the stages (`stageUids`, of the language "Python"), and each stage, of its own
/// writer and the session of the save, at `stages/<index>_<uid>`.
struct StagesSave {
    class: &'static str,
    uid: String,
    stages: Vec<PipelineStage>,
}

impl MetaSave for StagesSave {
    fn name(&self) -> String {
        self.uid.clone()
    }

    fn save_meta(
        &self,
        session: &SparkSession,
        path: &str,
        _options: &HashMap<String, String>,
    ) -> Result<()> {
        // As `validateStages`, before anything is written: each stage writes.
        let writers = self
            .stages
            .iter()
            .map(PipelineStage::write)
            .collect::<Result<Vec<_>>>()?;
        let uids: Vec<&str> = self.stages.iter().map(PipelineStage::uid).collect();
        let stage_uids: Vec<String> = uids.iter().map(|uid| json_string(uid)).collect();
        let param_map = json_object(&[
            ("stageUids", format!("[{}]", stage_uids.join(","))),
            ("language", json_string("Python")),
        ]);
        let metadata = Metadata::new(
            self.class,
            &self.uid,
            &session.version()?,
            param_map,
            "{}".to_string(),
        );
        save_metadata(session, path, &metadata.to_json())?;
        let stages_dir = join_path(path, "stages");
        for (index, (writer, uid)) in writers.into_iter().zip(&uids).enumerate() {
            writer
                .session(session)
                .save(&stage_path(uid, index, uids.len(), &stages_dir))?;
        }
        Ok(())
    }
}

/// The uid and the stages of the pipeline or model saved at `path`, as
/// `PipelineSharedReadWrite.load`.
pub(super) fn load_with_stages(
    session: &SparkSession,
    path: &str,
) -> Result<(String, Vec<PipelineStage>)> {
    let metadata = load_python_metadata(session, path)?;
    let stage_uids = metadata_item(metadata_item(&metadata, "paramMap")?, "stageUids")?
        .as_array()
        .ok_or_else(|| SparkError::value_msg("the stageUids of the metadata are no list"))?;
    let stages_dir = join_path(path, "stages");
    let mut stages = Vec::with_capacity(stage_uids.len());
    for (index, uid) in stage_uids.iter().enumerate() {
        let uid = uid
            .as_str()
            .ok_or_else(|| SparkError::value_msg("a stage uid of the metadata is no string"))?;
        stages.push(load_stage(
            session,
            &stage_path(uid, index, stage_uids.len(), &stages_dir),
        )?);
    }
    Ok((metadata_str(&metadata, "uid")?.to_string(), stages))
}

/// The stage saved at `path`, as `DefaultParamsReader.loadParamsInstance` reads it of the class of
/// its metadata: a meta-algorithm of PySpark's Python format (of the JVM writer's class names too,
/// see `python_class_of`), or an estimator, a transformer or a model of the server's class (an
/// [`OperatorEstimator`], an [`OperatorTransformer`] or an [`ObjectModel`]).
pub fn load_stage(session: &SparkSession, path: &str) -> Result<PipelineStage> {
    let metadata = load_python_metadata(session, path)?;
    let class = metadata_str(&metadata, "class")?;
    Ok(match python_class_of(class).as_str() {
        PIPELINE_CLASS => PipelineStage::estimator(Pipeline::load(session, path)?),
        PIPELINE_MODEL_CLASS => PipelineStage::Model(Box::new(PipelineModel::load(session, path)?)),
        ONE_VS_REST_CLASS => PipelineStage::estimator(OneVsRest::load(session, path)?),
        ONE_VS_REST_MODEL_CLASS => {
            PipelineStage::Model(Box::new(OneVsRestModel::load(session, path)?))
        }
        CROSS_VALIDATOR_CLASS => PipelineStage::estimator(CrossValidator::load(session, path)?),
        CROSS_VALIDATOR_MODEL_CLASS => {
            PipelineStage::Model(Box::new(CrossValidatorModel::load(session, path)?))
        }
        TRAIN_VALIDATION_SPLIT_CLASS => {
            PipelineStage::estimator(TrainValidationSplit::load(session, path)?)
        }
        TRAIN_VALIDATION_SPLIT_MODEL_CLASS => {
            PipelineStage::Model(Box::new(TrainValidationSplitModel::load(session, path)?))
        }
        // The typed discretizer, not an `OperatorEstimator`, so that its fit gives the Bucketizer.
        QUANTILE_DISCRETIZER_CLASS => {
            PipelineStage::estimator(QuantileDiscretizer::load(session, path)?)
        }
        _ => match stage_kind(class) {
            Some(OperatorType::Model) => {
                let (object, operator, params) = read_model(session, class, path)?;
                PipelineStage::Model(Box::new(ObjectModel::new(object, operator, params)))
            }
            Some(OperatorType::Estimator) => {
                let (operator, params) =
                    read_operator(session, class, OperatorType::Estimator, path)?;
                PipelineStage::estimator(OperatorEstimator::new(operator, params))
            }
            Some(OperatorType::Transformer) => {
                let (operator, params) =
                    read_operator(session, class, OperatorType::Transformer, path)?;
                PipelineStage::transformer(OperatorTransformer::new(operator, params))
            }
            _ => {
                return Err(SparkError::value_msg(format!(
                    "the stage at {path} is of the class {class}, which is no stage that this \
                     client loads"
                )))
            }
        },
    })
}

/// The JVM class kind of the class `class` of a stage of pyspark.ml (see `stage_kinds`).
fn stage_kind(class: &str) -> Option<OperatorType> {
    STAGE_KINDS
        .iter()
        .find(|(name, _)| *name == class)
        .map(|(_, kind)| *kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_jvm_class_of_a_meta_algorithm_is_read_as_its_python_class() {
        // As `DefaultParamsReader.loadParamsInstance`: `org.apache.spark` is `pyspark`, and the
        // pipelines of the JVM writer are of `pyspark.ml`, which exports them.
        for (jvm, python) in [
            ("org.apache.spark.ml.Pipeline", PIPELINE_CLASS),
            ("org.apache.spark.ml.PipelineModel", PIPELINE_MODEL_CLASS),
            (
                "org.apache.spark.ml.classification.OneVsRest",
                ONE_VS_REST_CLASS,
            ),
            (
                "org.apache.spark.ml.classification.OneVsRestModel",
                ONE_VS_REST_MODEL_CLASS,
            ),
            (
                "org.apache.spark.ml.tuning.CrossValidator",
                CROSS_VALIDATOR_CLASS,
            ),
            (
                "org.apache.spark.ml.tuning.CrossValidatorModel",
                CROSS_VALIDATOR_MODEL_CLASS,
            ),
            (
                "org.apache.spark.ml.tuning.TrainValidationSplit",
                TRAIN_VALIDATION_SPLIT_CLASS,
            ),
            (
                "org.apache.spark.ml.tuning.TrainValidationSplitModel",
                TRAIN_VALIDATION_SPLIT_MODEL_CLASS,
            ),
            (
                "org.apache.spark.ml.feature.QuantileDiscretizer",
                QUANTILE_DISCRETIZER_CLASS,
            ),
        ] {
            assert_eq!(python_class_of(jvm), python, "{jvm}");
            assert_eq!(python_class_of(python), python, "{python} is its own class");
        }
        // A stage of no meta-algorithm keeps its Python name, which no load reads.
        assert_eq!(
            python_class_of("org.apache.spark.ml.feature.VectorAssembler"),
            "pyspark.ml.feature.VectorAssembler"
        );
        assert_eq!(
            stage_kind("org.apache.spark.ml.Pipeline"),
            None,
            "the pipelines are read by their own readers"
        );
    }

    #[test]
    fn stage_kinds_are_of_the_jvm_classes_of_pyspark_ml() {
        assert_eq!(
            stage_kind("org.apache.spark.ml.classification.LinearSVC"),
            Some(OperatorType::Estimator)
        );
        assert_eq!(
            stage_kind("org.apache.spark.ml.classification.LinearSVCModel"),
            Some(OperatorType::Model)
        );
        assert_eq!(
            stage_kind("org.apache.spark.ml.feature.VectorAssembler"),
            Some(OperatorType::Transformer)
        );
        assert_eq!(
            stage_kind("org.apache.spark.ml.evaluation.RegressionEvaluator"),
            Some(OperatorType::Evaluator)
        );
        assert_eq!(stage_kind("org.apache.spark.ml.Pipeline"), None);
    }
}
