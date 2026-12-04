// SPDX-License-Identifier: Apache-2.0
//! Train-validation split and its fitted model.
use super::persistence::{
    floats, floats_json, load_common, load_model, persisted_sub_models, ModelPart, SubModels,
    ValidatorSave,
};
use super::*;

/// PySpark's `TrainValidationSplit`: the selection of the best param map of an estimator by one
/// random split of a dataset into a training and a validation set.
#[derive(Debug, Clone)]
pub struct TrainValidationSplit {
    operator: MlOperator,
    params: Params,
    common: Common,
    train_ratio: f64,
}

impl TrainValidationSplit {
    /// The names of PySpark's params of the class.
    pub const PARAM_NAMES: &'static [&'static str] = &[
        "collectSubModels",
        "estimator",
        "estimatorParamMaps",
        "evaluator",
        "parallelism",
        "seed",
        "trainRatio",
    ];

    /// A validator of no estimator, param maps or evaluator, of a train ratio of 0.75, of a new
    /// uid (`TrainValidationSplit_<12 hex digits>`).
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.tuning.TrainValidationSplit",
                OperatorType::Estimator,
            ),
            params: Params::new(),
            common: Common::new(process_seed(&TRAIN_VALIDATION_SPLIT_SEED)),
            train_ratio: 0.75,
        }
    }

    pub fn set_estimator(mut self, estimator: impl EstimatorStage + 'static) -> Self {
        self.common.estimator = Some(Box::new(estimator));
        self
    }

    pub fn set_estimator_param_maps(mut self, maps: Vec<ParamMap>) -> Self {
        self.common.param_maps = maps;
        self
    }

    pub fn set_evaluator(mut self, evaluator: impl EvaluatorStage + 'static) -> Self {
        self.common.evaluator = Some(Box::new(evaluator));
        self
    }

    /// The ratio of the training set of the split (default: 0.75).
    pub fn set_train_ratio(mut self, value: f64) -> Self {
        self.train_ratio = value;
        self
    }

    pub fn set_seed(mut self, value: i64) -> Self {
        self.common.seed = Some(value);
        self
    }

    pub fn set_parallelism(mut self, value: i64) -> Self {
        self.common.parallelism = value;
        self
    }

    pub fn set_collect_sub_models(mut self, value: bool) -> Self {
        self.common.collect_sub_models = value;
        self
    }

    pub fn estimator(&self) -> Option<&dyn EstimatorStage> {
        self.common.estimator.as_deref()
    }

    pub fn estimator_param_maps(&self) -> &[ParamMap] {
        &self.common.param_maps
    }

    pub fn evaluator(&self) -> Option<&dyn EvaluatorStage> {
        self.common.evaluator.as_deref()
    }

    pub fn train_ratio(&self) -> f64 {
        self.train_ratio
    }

    pub fn seed(&self) -> i64 {
        self.common.seed()
    }

    pub fn parallelism(&self) -> i64 {
        self.common.parallelism
    }

    pub fn collect_sub_models(&self) -> bool {
        self.common.collect_sub_models
    }

    pub fn uid(&self) -> &str {
        &self.operator.uid
    }

    /// A copy, as `TrainValidationSplit.copy(extra)` (see [`CrossValidator::copy`]).
    pub fn copy(&self, extra: &ParamMap) -> Result<Self> {
        let mut that = self.clone();
        that.apply_param_map(extra)?;
        Ok(that)
    }

    /// The validation of `df`, as `TrainValidationSplit._fit`, of the typed model.
    pub fn fit_validator(&mut self, df: &DataFrame) -> Result<TrainValidationSplitModel> {
        let estimator = self.common.estimator()?;
        let maps = &self.common.param_maps;
        let evaluator = self.common.evaluator()?;
        let (train, validation) = train_validation_split(
            df,
            self.train_ratio,
            Some(self.common.seed()),
            &self.operator.uid,
        );
        let results = with_cached(&train, |train| {
            with_cached(&validation, |validation| {
                check_pool(self.common.parallelism, maps.len())?;
                parallel_fits(
                    estimator,
                    maps,
                    evaluator,
                    train,
                    validation,
                    self.common.parallelism,
                )
            })
        })?;
        let (validation_metrics, models): (Vec<f64>, Vec<Box<dyn Model>>) =
            results.into_iter().unzip();
        let best = best_index(&validation_metrics, evaluator.is_larger_better());
        let best_model = fit_best(estimator, maps, best, df)?;
        Ok(TrainValidationSplitModel {
            operator: MlOperator::new(
                "org.apache.spark.ml.tuning.TrainValidationSplitModel",
                OperatorType::Model,
            ),
            params: Params::new(),
            best_model,
            validation_metrics,
            sub_models: self.common.collect_sub_models.then_some(models),
            common: self
                .common
                .model_common(process_seed(&TRAIN_VALIDATION_SPLIT_MODEL_SEED)),
            train_ratio: self.train_ratio,
        })
    }

    /// Load the validator saved at `path` of PySpark's Python format, as
    /// `TrainValidationSplitReader`.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let loaded = load_common(session, path, process_seed(&TRAIN_VALIDATION_SPLIT_SEED))?;
        let mut tvs = Self::new();
        tvs.operator = MlOperator::with_uid(
            "org.apache.spark.ml.tuning.TrainValidationSplit",
            &loaded.uid,
            OperatorType::Estimator,
        );
        tvs.common = loaded.common;
        if let Some(value) = loaded.floats.get("trainRatio") {
            tvs.train_ratio = *value;
        }
        Ok(tvs)
    }
}

impl Default for TrainValidationSplit {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(TrainValidationSplit, TrainValidationSplitModel, scoped fit_validator);

impl Estimator for TrainValidationSplit {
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
        Ok(Box::new(self.fit_validator(df)?))
    }

    fn apply_param_map(&mut self, map: &ParamMap) -> Result<()> {
        let class = self.operator.name.clone();
        let uid = self.operator.uid.clone();
        if let Some(train_ratio) = own_as(&class, &uid, map, "trainRatio", MlValue::as_f64)? {
            self.train_ratio = train_ratio;
        }
        self.common.apply_own(&class, &uid, map)?;
        self.common.apply_stages(map)
    }

    fn write(&self) -> MlWriter {
        MlWriter::meta(Arc::new(ValidatorSave {
            class: TRAIN_VALIDATION_SPLIT_CLASS,
            uid: self.operator.uid.clone(),
            common: self.common.clone(),
            own: vec![(
                "trainRatio",
                python_float_json(self.train_ratio),
                "0.75".to_string(),
            )],
            model: None,
        }))
    }
}

/// PySpark's `TrainValidationSplitModel`: the model of the best param map of a train validation
/// split, the metric of each param map, and the model of each param map of `collectSubModels`.
#[derive(Debug, Clone)]
pub struct TrainValidationSplitModel {
    operator: MlOperator,
    params: Params,
    best_model: Box<dyn Model>,
    validation_metrics: Vec<f64>,
    sub_models: Option<Vec<Box<dyn Model>>>,
    common: Common,
    train_ratio: f64,
}

impl TrainValidationSplitModel {
    /// A model of `best_model` and of the models `sub_models` of each param map, for the tests of
    /// other modules.
    #[cfg(test)]
    pub(crate) fn of_models(
        best_model: Box<dyn Model>,
        sub_models: Option<Vec<Box<dyn Model>>>,
    ) -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.tuning.TrainValidationSplitModel",
                OperatorType::Model,
            ),
            params: Params::new(),
            best_model,
            validation_metrics: vec![0.5],
            sub_models,
            common: Common::new(0),
            train_ratio: 0.75,
        }
    }

    /// The names of PySpark's params of the class.
    pub const PARAM_NAMES: &'static [&'static str] = &[
        "estimator",
        "estimatorParamMaps",
        "evaluator",
        "seed",
        "trainRatio",
    ];

    /// The model of the best param map, as `bestModel`.
    pub fn best_model(&self) -> &dyn Model {
        self.best_model.as_ref()
    }

    /// The metric of each param map, as `validationMetrics`.
    pub fn validation_metrics(&self) -> &[f64] {
        &self.validation_metrics
    }

    /// The model of each param map, of `collectSubModels`, as `subModels`.
    pub fn sub_models(&self) -> Option<&[Box<dyn Model>]> {
        self.sub_models.as_deref()
    }

    pub fn estimator_param_maps(&self) -> &[ParamMap] {
        &self.common.param_maps
    }

    pub fn train_ratio(&self) -> f64 {
        self.train_ratio
    }

    pub fn seed(&self) -> i64 {
        self.common.seed()
    }

    pub fn uid(&self) -> &str {
        &self.operator.uid
    }

    /// Load the model saved at `path` of PySpark's Python format, as
    /// `TrainValidationSplitModelReader`.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let loaded = load_common(
            session,
            path,
            process_seed(&TRAIN_VALIDATION_SPLIT_MODEL_SEED),
        )?;
        let best_model = load_model(session, &join_path(path, "bestModel"))?;
        let validation_metrics = floats(metadata_item(&loaded.metadata, "validationMetrics")?)?;
        let sub_models = if persisted_sub_models(&loaded.metadata) {
            let mut models = Vec::with_capacity(loaded.common.param_maps.len());
            for index in 0..loaded.common.param_maps.len() {
                let path = join_path(&join_path(path, "subModels"), &index.to_string());
                models.push(load_model(session, &path)?);
            }
            Some(models)
        } else {
            None
        };
        Ok(Self {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.tuning.TrainValidationSplitModel",
                &loaded.uid,
                OperatorType::Model,
            ),
            params: Params::new(),
            best_model,
            validation_metrics,
            sub_models,
            common: loaded.common,
            train_ratio: loaded.floats.get("trainRatio").copied().unwrap_or(0.75),
        })
    }
}

impl Transformer for TrainValidationSplitModel {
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
        self.best_model.transform(df)
    }

    /// Set the values of `map`, as `TrainValidationSplitModel.copy(extra)` of PySpark (see
    /// [`CrossValidatorModel`]'s): a copy of the best model of `map`, the `assert` of sub-models,
    /// copies of the sub-models, and the model's own params of `map` (`trainRatio` and `seed`).
    fn apply_param_map(&mut self, map: &ParamMap) -> Result<()> {
        let mut best_model = self.best_model.clone_box();
        best_model.apply_param_map(map)?;
        let Some(models) = &self.sub_models else {
            return Err(no_sub_models("TrainValidationSplitModel"));
        };
        let sub_models = copied_models(models)?;
        let class = self.operator.name.clone();
        let uid = self.operator.uid.clone();
        let train_ratio = own_as(&class, &uid, map, "trainRatio", MlValue::as_f64)?;
        let seed = own_as(&class, &uid, map, "seed", MlValue::as_i64)?;
        self.best_model = best_model;
        self.sub_models = Some(sub_models);
        if let Some(train_ratio) = train_ratio {
            self.train_ratio = train_ratio;
        }
        if seed.is_some() {
            self.common.seed = seed;
        }
        Ok(())
    }
}

impl Model for TrainValidationSplitModel {
    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }

    /// Of the best model and of the models of each param map, of their training summaries.
    fn held_parts(&self) -> Vec<crate::gc::PartRef<'_>> {
        let sub_models = self.sub_models.iter().flatten();
        std::iter::once(&self.best_model)
            .chain(sub_models)
            .flat_map(|model| model.held_parts())
            .collect()
    }

    fn clear_held_parts(&mut self) {
        self.best_model.clear_held_parts();
        for model in self.sub_models.iter_mut().flatten() {
            model.clear_held_parts();
        }
    }

    fn write(&self) -> Result<MlWriter> {
        Ok(MlWriter::meta(Arc::new(ValidatorSave {
            class: TRAIN_VALIDATION_SPLIT_MODEL_CLASS,
            uid: self.operator.uid.clone(),
            common: self.common.clone(),
            own: vec![(
                "trainRatio",
                python_float_json(self.train_ratio),
                "0.75".to_string(),
            )],
            model: Some(ModelPart {
                extra: vec![("validationMetrics", floats_json(&self.validation_metrics))],
                best_model: self.best_model.clone_box(),
                sub_models: self.sub_models.clone().map(SubModels::Maps),
            }),
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validators_get_their_params_and_copy_their_estimators_of_extra() {
        let svc = LinearSVC::new().set_max_iter(5);
        let uid = svc.operator().uid.clone();
        let tvs = TrainValidationSplit::new()
            .set_estimator(svc)
            .set_train_ratio(0.5)
            .set_seed(3)
            .set_parallelism(2)
            .set_collect_sub_models(true);
        assert_eq!(
            (
                tvs.train_ratio(),
                tvs.seed(),
                tvs.parallelism(),
                tvs.collect_sub_models()
            ),
            (0.5, 3, 2, true)
        );
        assert!(tvs.uid().starts_with("TrainValidationSplit_"));
        let copy = tvs
            .copy(&ParamMap::new().put(&uid, "maxIter", MlValue::Int(9)))
            .unwrap();
        assert_eq!(copy.uid(), tvs.uid());
        let literal = copy
            .estimator()
            .unwrap()
            .params()
            .get_param("maxIter")
            .cloned();
        assert!(format!("{literal:?}").contains("Integer(9)"), "{literal:?}");
        let original = tvs
            .estimator()
            .unwrap()
            .params()
            .get_param("maxIter")
            .cloned();
        assert!(
            format!("{original:?}").contains("Integer(5)"),
            "{original:?}"
        );
        assert_eq!(TrainValidationSplit::default().train_ratio(), 0.75);
    }
    #[test]
    fn a_train_validation_split_in_a_grid_sets_its_own_params_of_a_param_map() {
        let tvs = TrainValidationSplit::new()
            .set_estimator(LinearSVC::new())
            .set_train_ratio(0.75);
        let uid = tvs.uid().to_string();
        let map = ParamMap::new()
            .put(&uid, "trainRatio", MlValue::Double(0.3))
            .put(&uid, "parallelism", MlValue::Int(2))
            .put(&uid, "collectSubModels", MlValue::Bool(true));
        let mut copy = tvs.clone();
        copy.apply_param_map(&map).unwrap();
        assert_eq!(
            (
                copy.train_ratio(),
                copy.parallelism(),
                copy.collect_sub_models()
            ),
            (0.3, 2, true)
        );
    }
}
