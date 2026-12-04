// SPDX-License-Identifier: Apache-2.0
//! K-fold cross-validation and its fitted model.
use super::persistence::{
    floats, floats_json, load_common, load_model, persisted_sub_models, ModelPart, SubModels,
    ValidatorSave,
};
use super::*;

/// The mean and the standard deviation of each metric over the folds, as numpy's `mean` and `std`
/// of axis 0 (the deviation of the population).
fn mean_and_std(metrics: &[Vec<f64>], num_models: usize) -> (Vec<f64>, Vec<f64>) {
    let n = metrics.len() as f64;
    let mut means = vec![0.0; num_models];
    for fold in metrics {
        for (j, m) in fold.iter().enumerate() {
            means[j] += m;
        }
    }
    for mean in &mut means {
        *mean /= n;
    }
    let mut stds = vec![0.0; num_models];
    for fold in metrics {
        for (j, m) in fold.iter().enumerate() {
            stds[j] += (m - means[j]).powi(2);
        }
    }
    for std in &mut stds {
        *std = (*std / n).sqrt();
    }
    (means, stds)
}

/// PySpark's `CrossValidator`: the selection of the best param map of an estimator by k-fold cross
/// validation, of an evaluator's metric averaged over the folds.
#[derive(Debug, Clone)]
pub struct CrossValidator {
    operator: MlOperator,
    params: Params,
    common: Common,
    num_folds: i64,
    fold_col: String,
}

impl CrossValidator {
    /// The names of PySpark's params of the class.
    pub const PARAM_NAMES: &'static [&'static str] = &[
        "collectSubModels",
        "estimator",
        "estimatorParamMaps",
        "evaluator",
        "foldCol",
        "numFolds",
        "parallelism",
        "seed",
    ];

    /// A validator of no estimator, param maps or evaluator, of 3 folds and no fold column, of a
    /// new uid (`CrossValidator_<12 hex digits>`).
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.tuning.CrossValidator",
                OperatorType::Estimator,
            ),
            params: Params::new(),
            common: Common::new(process_seed(&CROSS_VALIDATOR_SEED)),
            num_folds: 3,
            fold_col: String::new(),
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

    /// The number of folds (default: 3).
    pub fn set_num_folds(mut self, value: i64) -> Self {
        self.num_folds = value;
        self
    }

    /// The column of the user's fold numbers, in `[0, numFolds)`, of no random split (default:
    /// none, "").
    pub fn set_fold_col(mut self, value: &str) -> Self {
        self.fold_col = value.to_string();
        self
    }

    /// The seed of the random split (default: a random seed of the validator).
    pub fn set_seed(mut self, value: i64) -> Self {
        self.common.seed = Some(value);
        self
    }

    /// The number of threads of the fits of the param maps (default: 1).
    pub fn set_parallelism(mut self, value: i64) -> Self {
        self.common.parallelism = value;
        self
    }

    /// Whether the model keeps the model of each fold and param map (default: false).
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

    pub fn num_folds(&self) -> i64 {
        self.num_folds
    }

    pub fn fold_col(&self) -> &str {
        &self.fold_col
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

    /// A copy of the validator, as `CrossValidator.copy(extra)`: of the same uid, of copies of its
    /// estimator and evaluator of the values of `extra` of their params (its param maps stay the
    /// same).
    pub fn copy(&self, extra: &ParamMap) -> Result<Self> {
        let mut that = self.clone();
        that.apply_param_map(extra)?;
        Ok(that)
    }

    /// The cross validation of `df`, as `CrossValidator._fit`, of the typed model.
    pub fn fit_validator(&mut self, df: &DataFrame) -> Result<CrossValidatorModel> {
        let estimator = self.common.estimator()?;
        let maps = &self.common.param_maps;
        let evaluator = self.common.evaluator()?;
        check_pool(self.common.parallelism, maps.len())?;
        let folds = k_fold(
            df,
            self.num_folds,
            &self.fold_col,
            Some(self.common.seed()),
            &self.operator.uid,
        )?;
        if folds.is_empty() {
            // As PySpark's mean and deviation of no fold, a scalar of which `list` fails.
            return Err(SparkError::value_msg(
                "'numpy.float64' object is not iterable",
            ));
        }
        let mut metrics_all = Vec::with_capacity(folds.len());
        let mut sub_models = self.common.collect_sub_models.then(Vec::new);
        for (train, validation) in &folds {
            let results = with_cached(train, |train| {
                with_cached(validation, |validation| {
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
            let (metrics, models): (Vec<f64>, Vec<Box<dyn Model>>) = results.into_iter().unzip();
            metrics_all.push(metrics);
            if let Some(sub_models) = &mut sub_models {
                sub_models.push(models);
            }
        }
        let (avg_metrics, std_metrics) = mean_and_std(&metrics_all, maps.len());
        let best = best_index(&avg_metrics, evaluator.is_larger_better());
        let best_model = fit_best(estimator, maps, best, df)?;
        Ok(CrossValidatorModel {
            operator: MlOperator::new(
                "org.apache.spark.ml.tuning.CrossValidatorModel",
                OperatorType::Model,
            ),
            params: Params::new(),
            best_model,
            avg_metrics,
            std_metrics,
            sub_models,
            common: self
                .common
                .model_common(process_seed(&CROSS_VALIDATOR_MODEL_SEED)),
            num_folds: self.num_folds,
            fold_col: self.fold_col.clone(),
        })
    }

    /// Load the validator saved at `path` of PySpark's Python format, as `CrossValidatorReader`.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let loaded = load_common(session, path, process_seed(&CROSS_VALIDATOR_SEED))?;
        let mut cv = Self::new();
        cv.operator = MlOperator::with_uid(
            "org.apache.spark.ml.tuning.CrossValidator",
            &loaded.uid,
            OperatorType::Estimator,
        );
        cv.common = loaded.common;
        if let Some(value) = loaded.ints.get("numFolds") {
            cv.num_folds = *value;
        }
        if let Some(value) = loaded.strings.get("foldCol") {
            cv.fold_col = value.clone();
        }
        Ok(cv)
    }
}

impl Default for CrossValidator {
    fn default() -> Self {
        Self::new()
    }
}

impl_typed_estimator!(CrossValidator, CrossValidatorModel, scoped fit_validator);

impl Estimator for CrossValidator {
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
        if let Some(num_folds) = own_as(&class, &uid, map, "numFolds", MlValue::as_i64)? {
            self.num_folds = num_folds;
        }
        if let Some(fold_col) = own_as(&class, &uid, map, "foldCol", |v| {
            v.as_str().map(String::from)
        })? {
            self.fold_col = fold_col;
        }
        self.common.apply_own(&class, &uid, map)?;
        self.common.apply_stages(map)
    }

    fn write(&self) -> MlWriter {
        MlWriter::meta(Arc::new(ValidatorSave {
            class: CROSS_VALIDATOR_CLASS,
            uid: self.operator.uid.clone(),
            common: self.common.clone(),
            own: vec![
                ("numFolds", self.num_folds.to_string(), "3".to_string()),
                ("foldCol", json_string(&self.fold_col), "\"\"".to_string()),
            ],
            model: None,
        }))
    }
}

/// PySpark's `CrossValidatorModel`: the model of the best param map of a cross validation, the
/// mean and the standard deviation of the metric of each param map over the folds, and the model
/// of each fold and param map of `collectSubModels`.
#[derive(Debug, Clone)]
pub struct CrossValidatorModel {
    operator: MlOperator,
    params: Params,
    best_model: Box<dyn Model>,
    avg_metrics: Vec<f64>,
    std_metrics: Vec<f64>,
    sub_models: Option<Vec<Vec<Box<dyn Model>>>>,
    common: Common,
    num_folds: i64,
    fold_col: String,
}

impl CrossValidatorModel {
    /// A model of `best_model` and of the models `sub_models` of each fold and param map, for the
    /// tests of other modules.
    #[cfg(test)]
    pub(crate) fn of_models(
        best_model: Box<dyn Model>,
        sub_models: Option<Vec<Vec<Box<dyn Model>>>>,
    ) -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.tuning.CrossValidatorModel",
                OperatorType::Model,
            ),
            params: Params::new(),
            best_model,
            avg_metrics: vec![0.5],
            std_metrics: Vec::new(),
            sub_models,
            common: Common::new(0),
            num_folds: 3,
            fold_col: String::new(),
        }
    }

    /// The names of PySpark's params of the class.
    pub const PARAM_NAMES: &'static [&'static str] = &[
        "estimator",
        "estimatorParamMaps",
        "evaluator",
        "foldCol",
        "numFolds",
        "seed",
    ];

    /// The model of the best param map, as `bestModel`.
    pub fn best_model(&self) -> &dyn Model {
        self.best_model.as_ref()
    }

    /// The mean of the metric of each param map over the folds, as `avgMetrics`.
    pub fn avg_metrics(&self) -> &[f64] {
        &self.avg_metrics
    }

    /// The standard deviation of the metric of each param map over the folds, as `stdMetrics`.
    pub fn std_metrics(&self) -> &[f64] {
        &self.std_metrics
    }

    /// The model of each fold and param map, of `collectSubModels`, as `subModels`.
    pub fn sub_models(&self) -> Option<&[Vec<Box<dyn Model>>]> {
        self.sub_models.as_deref()
    }

    pub fn estimator_param_maps(&self) -> &[ParamMap] {
        &self.common.param_maps
    }

    pub fn num_folds(&self) -> i64 {
        self.num_folds
    }

    pub fn fold_col(&self) -> &str {
        &self.fold_col
    }

    pub fn seed(&self) -> i64 {
        self.common.seed()
    }

    pub fn uid(&self) -> &str {
        &self.operator.uid
    }

    /// Load the model saved at `path` of PySpark's Python format, as `CrossValidatorModelReader`:
    /// of the sub-models, where they were saved, of one list repeated for each fold, as PySpark's
    /// reader makes them.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let loaded = load_common(session, path, process_seed(&CROSS_VALIDATOR_MODEL_SEED))?;
        let num_folds = loaded.ints.get("numFolds").copied().unwrap_or(3);
        let best_model = load_model(session, &join_path(path, "bestModel"))?;
        let avg_metrics = floats(metadata_item(&loaded.metadata, "avgMetrics")?)?;
        let std_metrics = match loaded.metadata.get("stdMetrics") {
            Some(value) => floats(value)?,
            None => Vec::new(),
        };
        let sub_models = if persisted_sub_models(&loaded.metadata) {
            let mut models = Vec::with_capacity(loaded.common.param_maps.len());
            for index in 0..loaded.common.param_maps.len() {
                // PySpark's `[[None] * n] * numFolds`: each fold holds the models of the last.
                let path = join_path(
                    &join_path(
                        &join_path(path, "subModels"),
                        &format!("fold{}", num_folds - 1),
                    ),
                    &index.to_string(),
                );
                models.push(load_model(session, &path)?);
            }
            Some((0..num_folds).map(|_| models.clone()).collect())
        } else {
            None
        };
        Ok(Self {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.tuning.CrossValidatorModel",
                &loaded.uid,
                OperatorType::Model,
            ),
            params: Params::new(),
            best_model,
            avg_metrics,
            std_metrics,
            sub_models,
            common: loaded.common,
            num_folds,
            fold_col: loaded.strings.get("foldCol").cloned().unwrap_or_default(),
        })
    }
}

impl Transformer for CrossValidatorModel {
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

    /// Set the values of `map`, as `CrossValidatorModel.copy(extra)` of PySpark: a copy of the
    /// best model of `map`, then PySpark's `assert self.subModels is not None`, which fails of a
    /// model of no sub-models (see `no_sub_models`), copies of the sub-models (of no map: PySpark
    /// copies no extra into them), and the model's own params of `map` (`numFolds`, `foldCol` and
    /// `seed`), as `_copyValues` sets them.
    fn apply_param_map(&mut self, map: &ParamMap) -> Result<()> {
        let mut best_model = self.best_model.clone_box();
        best_model.apply_param_map(map)?;
        let Some(folds) = &self.sub_models else {
            return Err(no_sub_models("CrossValidatorModel"));
        };
        let sub_models = folds
            .iter()
            .map(|models| copied_models(models))
            .collect::<Result<Vec<_>>>()?;
        let class = self.operator.name.clone();
        let uid = self.operator.uid.clone();
        let num_folds = own_as(&class, &uid, map, "numFolds", MlValue::as_i64)?;
        let fold_col = own_as(&class, &uid, map, "foldCol", |v| {
            v.as_str().map(String::from)
        })?;
        let seed = own_as(&class, &uid, map, "seed", MlValue::as_i64)?;
        self.best_model = best_model;
        self.sub_models = Some(sub_models);
        if let Some(num_folds) = num_folds {
            self.num_folds = num_folds;
        }
        if let Some(fold_col) = fold_col {
            self.fold_col = fold_col;
        }
        if seed.is_some() {
            self.common.seed = seed;
        }
        Ok(())
    }
}

impl Model for CrossValidatorModel {
    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }

    /// Of the best model and of the models of each fold and param map, of their training
    /// summaries.
    fn held_parts(&self) -> Vec<crate::gc::PartRef<'_>> {
        let sub_models = self.sub_models.iter().flatten().flatten();
        std::iter::once(&self.best_model)
            .chain(sub_models)
            .flat_map(|model| model.held_parts())
            .collect()
    }

    fn clear_held_parts(&mut self) {
        self.best_model.clear_held_parts();
        for model in self.sub_models.iter_mut().flatten().flatten() {
            model.clear_held_parts();
        }
    }

    fn write(&self) -> Result<MlWriter> {
        let mut extra = vec![("avgMetrics", floats_json(&self.avg_metrics))];
        if !self.std_metrics.is_empty() {
            extra.push(("stdMetrics", floats_json(&self.std_metrics)));
        }
        Ok(MlWriter::meta(Arc::new(ValidatorSave {
            class: CROSS_VALIDATOR_MODEL_CLASS,
            uid: self.operator.uid.clone(),
            common: self.common.clone(),
            own: vec![
                ("numFolds", self.num_folds.to_string(), "3".to_string()),
                ("foldCol", json_string(&self.fold_col), "\"\"".to_string()),
            ],
            model: Some(ModelPart {
                extra,
                best_model: self.best_model.clone_box(),
                sub_models: self
                    .sub_models
                    .as_ref()
                    .map(|folds| SubModels::Folds(folds.clone())),
            }),
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::ml::tests::offline_session;

    #[test]
    fn the_metrics_of_the_folds_are_numpys_mean_and_deviation_of_the_population() {
        let (means, stds) = mean_and_std(&[vec![1.0, 2.0], vec![3.0, 4.0]], 2);
        assert_eq!(means, vec![2.0, 3.0]);
        assert_eq!(stds, vec![1.0, 1.0]);
        let (means, stds) = mean_and_std(&[vec![0.5], vec![0.5], vec![0.5]], 1);
        assert_eq!((means, stds), (vec![0.5], vec![0.0]));
    }
    #[test]
    fn a_validator_in_a_grid_sets_its_own_params_of_a_param_map() {
        // As `copy(extra)` of PySpark's validators: their own params, then their estimator's.
        let inner = CrossValidator::new()
            .set_estimator(LinearSVC::new())
            .set_num_folds(3)
            .set_seed(7);
        let uid = inner.uid().to_string();
        let map = ParamMap::new().put(&uid, "numFolds", MlValue::Int(2)).put(
            &uid,
            "seed",
            MlValue::Int(9),
        );
        let mut alone = inner.clone();
        alone.apply_param_map(&map).unwrap();
        assert_eq!((alone.num_folds(), alone.seed()), (2, 9));
        // And nested in a pipeline, as a stage of the estimator of an outer validator.
        let mut pipeline = Pipeline::new().set_stages(vec![PipelineStage::estimator(inner)]);
        pipeline.apply_param_map(&map).unwrap();
        let PipelineStage::Estimator(stage) = &pipeline.stages()[0] else {
            panic!("an estimator stage");
        };
        let nested = stage
            .as_any_stage()
            .and_then(|any| any.downcast_ref::<CrossValidator>())
            .expect("a cross validator");
        assert_eq!((nested.num_folds(), nested.seed()), (2, 9));
    }
    #[test]
    fn a_validator_of_no_folds_fails_as_pyspark_does() {
        // PySpark's `np.mean` and `np.std` of no fold are a scalar, which `list` fails on.
        let df = offline_session().range(10).expect("a range");
        let svc = LinearSVC::new();
        let uid = svc.operator().uid.clone();
        let grid = ParamGridBuilder::new()
            .add_grid(&uid, "regParam", [MlValue::Double(0.1)])
            .build();
        for (num_folds, fold_col) in [(-1, ""), (0, "fold"), (-2, "fold")] {
            let mut cv = CrossValidator::new()
                .set_estimator(svc.clone())
                .set_evaluator(BinaryClassificationEvaluator::new())
                .set_estimator_param_maps(grid.clone())
                .set_num_folds(num_folds)
                .set_fold_col(fold_col);
            let error = cv.fit_validator(&df).expect_err("a validator of no folds");
            assert!(
                error
                    .to_string()
                    .contains("'numpy.float64' object is not iterable"),
                "{num_folds} {fold_col}: {error}"
            );
        }
    }
    #[test]
    fn cross_validator_creation_getters_and_fit_errors() {
        let cv = CrossValidator::new()
            .set_num_folds(5)
            .set_parallelism(2)
            .set_seed(42);
        assert_eq!((cv.num_folds(), cv.parallelism(), cv.seed()), (5, 2, 42));
        assert_eq!(cv.operator().op_type, OperatorType::Estimator);
        assert_eq!(
            cv.operator().name,
            "org.apache.spark.ml.tuning.CrossValidator"
        );
        assert_eq!(CrossValidator::default().num_folds(), 3);
        // A fit of no estimator, or of no param maps (PySpark's pool of no thread), raises before
        // any request, and returns no model.
        let s = offline_session();
        let df = s.range(3).unwrap();
        let error = CrossValidator::new().fit(&df).expect_err("no estimator");
        assert!(error.to_string().contains("no estimator"), "{error}");
        let mut cv = CrossValidator::new()
            .set_estimator(LinearSVC::new())
            .set_evaluator(BinaryClassificationEvaluator::new());
        let error = cv.fit(&df).expect_err("no param maps");
        assert!(
            error
                .to_string()
                .contains("Number of processes must be at least 1"),
            "{error}"
        );
    }
}
