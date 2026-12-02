// SPDX-License-Identifier: Apache-2.0
//! Read and write PySpark validator metadata, stages and sub-models.
use super::*;
use crate::ml::meta::{
    check_not_model, json_to_ml_value, load_evaluator, load_python_metadata, metadata_item,
    metadata_str, ml_value_json, param_doc, python_class_of, python_float_json, python_str_repr,
};
use std::collections::HashMap;

/// The JSON of a list of floats, as Python's `json.dumps` writes it (of `NaN`).
pub(super) fn floats_json(values: &[f64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(|v| python_float_json(*v))
            .collect::<Vec<_>>()
            .join(",")
    )
}

/// The floats of a list of a metadata.
pub(super) fn floats(value: &serde_json::Value) -> Result<Vec<f64>> {
    value
        .as_array()
        .ok_or_else(|| SparkError::value_msg("the metrics of the metadata are no list"))?
        .iter()
        .map(|v| {
            python_float(v)
                .ok_or_else(|| SparkError::value_msg("a metric of the metadata is no float"))
        })
        .collect()
}

/// Whether the sub-models were saved, of the `persistSubModels` of a model's metadata.
pub(super) fn persisted_sub_models(metadata: &serde_json::Value) -> bool {
    metadata
        .get("persistSubModels")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
}

/// The model saved at `path`: a model of the server's class, or a model of a meta-algorithm.
pub(super) fn load_model(session: &SparkSession, path: &str) -> Result<Box<dyn Model>> {
    match load_stage(session, path)? {
        PipelineStage::Model(model) => Ok(model),
        other => Err(SparkError::value_msg(format!(
            "the stage at {path} is no model: {other:?}"
        ))),
    }
}

/// The sub-models of a model to save: of each fold and param map, or of each param map.
#[derive(Clone)]
pub(super) enum SubModels {
    Folds(Vec<Vec<Box<dyn Model>>>),
    Maps(Vec<Box<dyn Model>>),
}

/// What a validator's model saves besides the validator: the fields of its metadata (`extra`), its
/// best model and its sub-models.
#[derive(Clone)]
pub(super) struct ModelPart {
    pub(super) extra: Vec<(&'static str, String)>,
    pub(super) best_model: Box<dyn Model>,
    pub(super) sub_models: Option<SubModels>,
}

/// The save of a validator or its model, as `_ValidatorSharedReadWrite.saveImpl` and the writers of
/// `pyspark.ml.tuning`: its params (`own`, of the name, the JSON of the value and the JSON of the
/// default of each), its param maps, and its estimator and evaluator, of each of its own writer.
pub(super) struct ValidatorSave {
    pub(super) class: &'static str,
    pub(super) uid: String,
    pub(super) common: Common,
    pub(super) own: Vec<(&'static str, String, String)>,
    pub(super) model: Option<ModelPart>,
}

impl MetaSave for ValidatorSave {
    fn name(&self) -> String {
        self.uid.clone()
    }

    fn save_meta(
        &self,
        session: &SparkSession,
        path: &str,
        options: &HashMap<String, String>,
    ) -> Result<()> {
        let estimator = self.common.estimator()?;
        let evaluator = self.common.evaluator()?;
        let stages = validate_params(estimator, &self.common.param_maps)?;
        let persist = match &self.model {
            Some(model) => Some(persist_sub_models(model, options)?),
            None => None,
        };
        // The params, of the defaults in PySpark's order: collectSubModels, parallelism and seed
        // of a validator (its model has none of the first two), its own, and then the param maps.
        let mut params: Vec<(&str, String)> = Vec::new();
        let mut defaults: Vec<(&str, String)> = Vec::new();
        if self.model.is_none() {
            params.push((
                "collectSubModels",
                self.common.collect_sub_models.to_string(),
            ));
            defaults.push(("collectSubModels", "false".to_string()));
            params.push(("parallelism", self.common.parallelism.to_string()));
            defaults.push(("parallelism", "1".to_string()));
        }
        params.push(("seed", self.common.seed().to_string()));
        defaults.push(("seed", self.common.default_seed.to_string()));
        for (name, value, default) in &self.own {
            params.push((name, value.clone()));
            defaults.push((name, default.clone()));
        }
        params.push((
            "estimatorParamMaps",
            param_maps_json(&self.common.param_maps, &stages)?,
        ));
        let mut metadata = Metadata::new(
            self.class,
            &self.uid,
            &session.version()?,
            json_object(&params),
            json_object(&defaults),
        );
        if let (Some(model), Some(persist)) = (&self.model, persist) {
            for (key, value) in &model.extra {
                metadata.extra.push((key.to_string(), value.clone()));
            }
            metadata
                .extra
                .push(("persistSubModels".to_string(), persist.to_string()));
            // `CrossValidatorModelWriter` writes `stdMetrics` after `persistSubModels`.
            if let Some(position) = metadata.extra.iter().position(|(k, _)| k == "stdMetrics") {
                let std = metadata.extra.remove(position);
                metadata.extra.push(std);
            }
        }
        save_metadata(session, path, &metadata.to_json())?;
        evaluator
            .write()
            .session(session)
            .save(&join_path(path, "evaluator"))?;
        estimator
            .write()
            .session(session)
            .save(&join_path(path, "estimator"))?;
        if let (Some(model), Some(persist)) = (&self.model, persist) {
            model
                .best_model
                .write()?
                .session(session)
                .save(&join_path(path, "bestModel"))?;
            if persist {
                let sub_models = model
                    .sub_models
                    .as_ref()
                    .ok_or_else(|| SparkError::value_msg(NO_SUB_MODELS))?;
                let dir = join_path(path, "subModels");
                match sub_models {
                    SubModels::Folds(folds) => {
                        for (i, fold) in folds.iter().enumerate() {
                            let fold_dir = join_path(&dir, &format!("fold{i}"));
                            for (j, m) in fold.iter().enumerate() {
                                m.write()?
                                    .session(session)
                                    .save(&join_path(&fold_dir, &j.to_string()))?;
                            }
                        }
                    }
                    SubModels::Maps(models) => {
                        for (j, m) in models.iter().enumerate() {
                            m.write()?
                                .session(session)
                                .save(&join_path(&dir, &j.to_string()))?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// PySpark's error of a save of the sub-models of a model of none.
const NO_SUB_MODELS: &str = "When persisting tuning models, you can only set persistSubModels to \
                             true if the tuning was done with collectSubModels set to true. To \
                             save the sub-models, try rerunning fitting with collectSubModels set \
                             to true.";

/// Whether a model's writer saves the sub-models, as
/// `getValidatorModelWriterPersistSubModelsParam`: of the option `persistsubmodels` ("true" or
/// "false" of any case), else of whether the model has sub-models.
fn persist_sub_models(model: &ModelPart, options: &HashMap<String, String>) -> Result<bool> {
    let option = options
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case("persistSubModels"))
        .map(|(_, value)| value.to_lowercase());
    match option.as_deref() {
        Some("true") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(SparkError::value_msg(format!(
            "persistSubModels option value {other} is invalid, the possible values are True, \
             'True' or False, 'False'"
        ))),
        None => Ok(model.sub_models.is_some()),
    }
}

/// The uid and the JVM class of a stage's operator.
fn stage_of(operator: &MlOperator) -> (String, String) {
    (operator.uid.clone(), operator.name.clone())
}

/// The stages of `stage` and of its nested stages, as `MetaAlgorithmReadWrite.getAllNestedStages`
/// of PySpark, each as its uid and its JVM class: a nested validator is an error, as PySpark raises
/// it.
fn nested_stages(stage: &PipelineStage, out: &mut Vec<(String, String)>) -> Result<()> {
    out.push(stage_of(stage.operator()));
    let any = match stage {
        PipelineStage::Estimator(e) => e.as_any_stage(),
        PipelineStage::Transformer(t) => {
            check_not_model(t.operator())?;
            None
        }
        PipelineStage::Model(m) => Some(m.as_ref().as_any()),
    };
    if let Some(any) = any {
        if any.is::<CrossValidator>()
            || any.is::<TrainValidationSplit>()
            || any.is::<CrossValidatorModel>()
            || any.is::<TrainValidationSplitModel>()
        {
            return Err(SparkError::value_msg(
                "PySpark does not support nested validator.",
            ));
        }
        let stages = any
            .downcast_ref::<Pipeline>()
            .map(Pipeline::stages)
            .or_else(|| {
                any.downcast_ref::<PipelineModel>()
                    .map(PipelineModel::stages)
            });
        for nested in stages.unwrap_or_default() {
            nested_stages(nested, out)?;
        }
        // The classifier of a OneVsRest, and of its model the models too, as
        // `getAllNestedStages` of PySpark: each is a stage of no stage of its own.
        if let Some(ovr) = any.downcast_ref::<OneVsRest>() {
            out.extend(ovr.classifier().map(|c| stage_of(c.estimator().operator())));
        }
        if let Some(ovr) = any.downcast_ref::<OneVsRestModel>() {
            out.extend(ovr.classifier().map(|c| stage_of(c.estimator().operator())));
            out.extend(ovr.stage_models().iter().map(|m| stage_of(m.operator())));
        }
    }
    Ok(())
}

/// The stages of `estimator` and of its nested stages, each as its uid and JVM class, as
/// `MetaAlgorithmReadWrite.getUidMap` of PySpark gives them: a uid that two of the stages have is
/// an error, which PySpark raises at the save and at the load alike, of the estimator's class.
fn uid_map(estimator: &dyn EstimatorStage) -> Result<Vec<(String, String)>> {
    let mut stages = Vec::new();
    nested_stages(
        &PipelineStage::Estimator(estimator.clone_stage()),
        &mut stages,
    )?;
    // The uids in the order of their first stage, as the keys of PySpark's dict of the stages.
    let mut uids: Vec<&str> = Vec::with_capacity(stages.len());
    for (uid, _) in &stages {
        if !uids.contains(&uid.as_str()) {
            uids.push(uid);
        }
    }
    if uids.len() != stages.len() {
        let list: Vec<String> = uids.iter().map(|uid| format!("'{uid}'")).collect();
        return Err(SparkError::value_msg(format!(
            "{}.load found a compound estimator with stages with duplicate UIDs. List of UIDs: \
             [{}].",
            python_class_of(&estimator.operator().name),
            list.join(", ")
        )));
    }
    Ok(stages)
}

/// Check that the validator saves, as `_ValidatorSharedReadWrite.validateParams`: its estimator's
/// uids are distinct, and each param of its param maps is of its estimator or of a stage that the
/// estimator nests. The stages of the estimator, each as its uid and JVM class, are returned.
fn validate_params(
    estimator: &dyn EstimatorStage,
    maps: &[ParamMap],
) -> Result<Vec<(String, String)>> {
    let stages = uid_map(estimator)?;
    for map in maps {
        for pair in map.pairs() {
            if !stages.iter().any(|(uid, _)| *uid == pair.parent) {
                return Err(SparkError::value_msg(format!(
                    "Validator save requires all Params in estimatorParamMaps to apply to its \
                     Estimator, An extraneous Param was found: {}",
                    param_repr(&pair.parent, &pair.name)
                )));
            }
        }
    }
    Ok(stages)
}

/// PySpark's `repr` of the param `name` of the stage of the uid `parent`, `Param(parent=..,
/// name=.., doc=..)`. A uid is its class's name and a suffix, as PySpark's `Identifiable` makes it,
/// so the doc is the one of that class; a param that the tables do not have has an empty doc.
fn param_repr(parent: &str, name: &str) -> String {
    let class = parent.rsplit_once('_').map_or(parent, |(class, _)| class);
    let doc = param_doc(class, name).unwrap_or("");
    format!(
        "Param(parent={}, name={}, doc={})",
        python_str_repr(parent),
        python_str_repr(name),
        python_str_repr(doc)
    )
}

/// The param maps of a validator, as `_ValidatorSharedReadWrite.saveImpl` writes them: each value
/// converted by the type converter of its param (of its stage, in `stages`), as PySpark converts
/// the values of its grid when it builds them, and written as the JSON of its `json.dumps`, a
/// string.
fn param_maps_json(maps: &[ParamMap], stages: &[(String, String)]) -> Result<String> {
    let mut out = Vec::with_capacity(maps.len());
    for map in maps {
        let mut pairs = Vec::with_capacity(map.len());
        for pair in map.pairs() {
            let class = stages
                .iter()
                .find(|(uid, _)| *uid == pair.parent)
                .map_or("", |(_, class)| class.as_str());
            let value = converted(class, &pair.name, &pair.value)?;
            pairs.push(json_object(&[
                ("parent", json_string(&pair.parent)),
                ("name", json_string(&pair.name)),
                ("value", json_string(&ml_value_json(&value)?)),
                ("isJson", "true".to_string()),
            ]));
        }
        out.push(format!("[{}]", pairs.join(",")));
    }
    Ok(format!("[{}]", out.join(",")))
}

/// What a load of a validator or its model reads of its metadata: the uid, the common params, the
/// ints, floats and strings of its other params, and the metadata itself.
pub(super) struct Loaded {
    pub(super) uid: String,
    pub(super) common: Common,
    pub(super) ints: HashMap<String, i64>,
    pub(super) floats: HashMap<String, f64>,
    pub(super) strings: HashMap<String, String>,
    pub(super) metadata: serde_json::Value,
}

/// The validator or model saved at `path`, as `_ValidatorSharedReadWrite.load` and
/// `getAndSetParams`: its estimator, evaluator and param maps (of a metadata of PySpark's Python
/// writer, or of its JVM writer, which has the JSON of each field), and its params.
pub(super) fn load_common(session: &SparkSession, path: &str, default_seed: i64) -> Result<Loaded> {
    let metadata = load_python_metadata(session, path)?;
    let class = metadata_str(&metadata, "class")?;
    let python_writer = class.starts_with("pyspark.ml.");
    let evaluator = load_evaluator(session, &join_path(path, "evaluator"))?;
    let estimator = match load_stage(session, &join_path(path, "estimator"))? {
        PipelineStage::Estimator(estimator) => estimator,
        other => {
            return Err(SparkError::value_msg(format!(
                "the estimator of the validator at {path} is no estimator: {other:?}"
            )))
        }
    };
    let mut stages = uid_map(estimator.as_ref())?;
    stages.push(stage_of(evaluator.operator()));
    let param_map = metadata_item(&metadata, "paramMap")?;
    let mut maps = Vec::new();
    let json_maps = metadata_item(param_map, "estimatorParamMaps")?
        .as_array()
        .ok_or_else(|| SparkError::value_msg("the estimatorParamMaps are no list"))?;
    for json_map in json_maps {
        let mut map = ParamMap::new();
        let pairs = json_map
            .as_array()
            .ok_or_else(|| SparkError::value_msg("a param map of the metadata is no list"))?;
        for pair in pairs {
            let parent = metadata_str(pair, "parent")?;
            if !stages.iter().any(|(uid, _)| uid == parent) {
                return Err(SparkError::value_msg(format!(
                    "the param map of the metadata is of the stage {parent}, which the validator \
                     has not"
                )));
            }
            let name = metadata_str(pair, "name")?;
            let field = |key: &str| -> Result<serde_json::Value> {
                let value = metadata_item(pair, key)?.clone();
                if python_writer {
                    Ok(value)
                } else {
                    let text = value.as_str().ok_or_else(|| {
                        SparkError::value_msg("a field of the param is no string")
                    })?;
                    crate::ml::meta::parse_python_json(text)
                }
            };
            let is_json = match pair.get("isJson") {
                None => true,
                Some(_) => field("isJson")?.as_bool().unwrap_or(false),
            };
            if !is_json {
                return Err(SparkError::value_msg(format!(
                    "the value of the param {name} of the stage {parent} is a saved stage, which \
                     a param map of this client does not hold"
                )));
            }
            let text = metadata_str(pair, "value")?;
            let value = crate::ml::meta::parse_python_json(text)?;
            map.insert(parent, name, json_to_ml_value(&value));
        }
        maps.push(map);
    }
    let mut common = Common::new(default_seed);
    common.estimator = Some(estimator);
    common.evaluator = Some(evaluator);
    common.param_maps = maps;
    let mut ints = HashMap::new();
    let mut floats_of = HashMap::new();
    let mut strings = HashMap::new();
    if let Some(params) = param_map.as_object() {
        for (name, value) in params {
            match (name.as_str(), value) {
                ("estimatorParamMaps", _) => {}
                ("seed", v) => common.seed = v.as_i64(),
                ("parallelism", v) => common.parallelism = v.as_i64().unwrap_or(1),
                ("collectSubModels", v) => common.collect_sub_models = v.as_bool().unwrap_or(false),
                (name, v) if v.is_i64() => {
                    ints.insert(name.to_string(), v.as_i64().unwrap_or_default());
                }
                (name, v) if v.is_string() && python_float(v).is_none() => {
                    strings.insert(name.to_string(), v.as_str().unwrap_or_default().to_string());
                }
                (name, v) => {
                    if let Some(f) = python_float(v) {
                        floats_of.insert(name.to_string(), f);
                    }
                }
            }
        }
    }
    if let Some(seed) = metadata
        .get("defaultParamMap")
        .and_then(|d| d.get("seed"))
        .and_then(serde_json::Value::as_i64)
    {
        common.default_seed = seed;
    }
    Ok(Loaded {
        uid: metadata_str(&metadata, "uid")?.to_string(),
        common,
        ints,
        floats: floats_of,
        strings,
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::ml::tests::offline_session;

    #[test]
    fn the_option_of_persisted_sub_models_is_of_any_case() {
        let part = ModelPart {
            extra: Vec::new(),
            best_model: Box::new(PipelineModel::of_stages(Vec::new())),
            sub_models: None,
        };
        let options = |k: &str, v: &str| HashMap::from([(k.to_string(), v.to_string())]);
        assert!(persist_sub_models(&part, &options("persistsubmodels", "True")).unwrap());
        assert!(!persist_sub_models(&part, &options("persistSubModels", "FALSE")).unwrap());
        assert!(!persist_sub_models(&part, &HashMap::new()).unwrap());
        let error = persist_sub_models(&part, &options("persistsubmodels", "maybe")).unwrap_err();
        assert!(error
            .to_string()
            .contains("persistSubModels option value maybe is invalid"));
    }

    #[test]
    fn param_maps_are_written_as_pyspark_writes_them_and_nested_validators_refused() {
        let svc = LinearSVC::new();
        let uid = svc.operator().uid.clone();
        let maps = ParamGridBuilder::new()
            .add_grid(&uid, "regParam", [MlValue::Double(0.1)])
            .build();
        let class = svc.operator().name.clone();
        let stages = vec![(uid.clone(), class.clone())];
        assert_eq!(
            param_maps_json(&maps, &stages).unwrap(),
            format!(
                "[[{{\"parent\":\"{uid}\",\"name\":\"regParam\",\"value\":\"0.1\",\"isJson\":true}}]]"
            )
        );
        assert_eq!(validate_params(&svc, &maps).unwrap(), stages);
        // PySpark's `repr` of the param: its parent, its name and the doc of its class's param.
        let other = LinearSVC::new();
        let foreign =
            vec![ParamMap::new().put(&other.operator().uid, "regParam", MlValue::Double(0.1))];
        let error = validate_params(&svc, &foreign).unwrap_err().to_string();
        let other_uid = other.operator().uid.clone();
        let expected = format!(
            "An extraneous Param was found: Param(parent='{other_uid}', name='regParam', \
             doc='regularization parameter (>= 0).')"
        );
        assert!(error.ends_with(&expected), "{error}");
        let unknown = vec![ParamMap::new().put("Other_1", "maxIter", MlValue::Int(1))];
        assert!(validate_params(&svc, &unknown)
            .unwrap_err()
            .to_string()
            .ends_with(
                "An extraneous Param was found: Param(parent='Other_1', name='maxIter', doc='')"
            ));
        let nested = CrossValidator::new().set_estimator(svc.clone());
        assert!(validate_params(&nested, &[])
            .unwrap_err()
            .to_string()
            .contains("PySpark does not support nested validator."));
        // A pipeline's nested stages are of its uid map.
        let pipeline = Pipeline::new().set_stages(vec![PipelineStage::estimator(svc)]);
        assert_eq!(
            validate_params(&pipeline, &maps)
                .unwrap()
                .iter()
                .map(|(uid, _)| uid.clone())
                .collect::<Vec<_>>(),
            vec![pipeline.uid().to_string(), uid]
        );
    }

    #[test]
    fn a_compound_estimator_with_a_uid_twice_fails_as_pyspark_does() {
        // As `getUidMap` of PySpark: the uids of the estimator and its nested stages are distinct,
        // and the message names the estimator's class and the uids in the order of the first.
        let svc = LinearSVC::new();
        let svc_uid = svc.operator().uid.clone();
        let pipeline = Pipeline::new().set_stages(vec![
            PipelineStage::estimator(svc.clone()),
            PipelineStage::estimator(svc.clone()),
        ]);
        let pipeline_uid = pipeline.uid().to_string();
        let expected = format!(
            "pyspark.ml.pipeline.Pipeline.load found a compound estimator with stages with \
             duplicate UIDs. List of UIDs: ['{pipeline_uid}', '{svc_uid}']."
        );
        let error = validate_params(&pipeline, &[]).unwrap_err().to_string();
        assert!(error.ends_with(&expected), "{error}");
        let error = uid_map(&pipeline).unwrap_err().to_string();
        assert!(error.ends_with(&expected), "{error}");
        // A validator's save refuses it before it writes anything, as its `validateParams` does.
        let cv = CrossValidator::new()
            .set_estimator(pipeline.clone())
            .set_evaluator(BinaryClassificationEvaluator::new());
        let error = cv
            .write()
            .session(&offline_session())
            .save("unused/path")
            .unwrap_err()
            .to_string();
        assert!(error.ends_with(&expected), "{error}");
        // Distinct stages of one class are no duplicates.
        let distinct = Pipeline::new().set_stages(vec![
            PipelineStage::estimator(svc.clone()),
            PipelineStage::estimator(LinearSVC::new()),
        ]);
        assert_eq!(uid_map(&distinct).unwrap().len(), 3);
    }
    #[test]
    fn the_stages_of_a_pipeline_model_stage_are_nested_stages() {
        // A model stage is a `Box<dyn Model>`, whose stages are found through `dyn Model`: the
        // stages of a PipelineModel stage are nested stages, as `getAllNestedStages` of PySpark
        // finds them (the `Any` of the box itself is not the model's).
        let inner = PipelineModel::of_stages(Vec::new());
        let inner_uid = inner.uid().to_string();
        let outer = PipelineModel::of_stages(vec![PipelineStage::Model(Box::new(inner))]);
        let outer_uid = outer.uid().to_string();
        let mut uids = Vec::new();
        nested_stages(&PipelineStage::Model(Box::new(outer)), &mut uids).unwrap();
        let uids: Vec<String> = uids.into_iter().map(|(uid, _)| uid).collect();
        assert_eq!(uids, vec![outer_uid, inner_uid]);
    }

    #[test]
    fn the_nested_stages_of_a_one_vs_rest_are_its_classifier_and_its_models() {
        // As `getAllNestedStages` of PySpark's OneVsRest: its classifier, and of a model its
        // classifier and each of its models.
        let classifier = LinearSVC::new();
        let classifier_uid = classifier.operator().uid.clone();
        let estimator = OneVsRest::new().set_classifier(classifier.clone());
        let ovr_uid = estimator.operator().uid.clone();
        let mut uids = Vec::new();
        nested_stages(&PipelineStage::estimator(estimator), &mut uids).unwrap();
        let uids: Vec<String> = uids.into_iter().map(|(uid, _)| uid).collect();
        assert_eq!(uids, vec![ovr_uid.clone(), classifier_uid.clone()]);
        // A model of one class, whose model is a stand-in with no stages of its own.
        let class_model = PipelineModel::of_stages(Vec::new());
        let class_uid = class_model.uid().to_string();
        let model = OneVsRestModel::new(&offline_session(), vec![Box::new(class_model)])
            .set_classifier(classifier);
        let model_uid = model.operator().uid.clone();
        let mut uids = Vec::new();
        nested_stages(&PipelineStage::Model(Box::new(model)), &mut uids).unwrap();
        let uids: Vec<String> = uids.into_iter().map(|(uid, _)| uid).collect();
        assert_eq!(uids, vec![model_uid, classifier_uid, class_uid]);
    }
    #[test]
    fn grid_values_are_converted_to_their_params_types_when_they_are_applied_and_saved() {
        let svc = LinearSVC::new();
        let uid = svc.operator().uid.clone();
        let maps = ParamGridBuilder::new()
            .add_grid(&uid, "regParam", [MlValue::Int(0), MlValue::Int(1)])
            .build();
        let mut copy = svc.clone();
        copy.apply_param_map(&maps[0]).unwrap();
        let literal = format!("{:?}", copy.params().get_param("regParam"));
        assert!(literal.contains("Double(0.0)"), "{literal}");
        // The saved grid holds the converted value, as the JSON of `0.0`.
        let stages = vec![(uid.clone(), svc.operator().name.clone())];
        let json = param_maps_json(&maps, &stages).unwrap();
        assert!(json.contains(r#""value":"0.0""#), "{json}");
        // A Boolean param refuses an int, as PySpark's `toBoolean` does.
        let map = ParamMap::new().put(&uid, "fitIntercept", MlValue::Int(0));
        let error = svc.clone().apply_param_map(&map).expect_err("an int");
        assert!(
            error
                .to_string()
                .contains("Boolean Param requires value of type bool. Found <class 'int'>."),
            "{error}"
        );
    }
}
