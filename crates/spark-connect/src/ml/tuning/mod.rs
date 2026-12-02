// SPDX-License-Identifier: Apache-2.0
//! PySpark's validators of `pyspark.ml.tuning` in the Rust API, as PySpark 4.3.0 runs them over
//! Spark Connect, on the client: [`CrossValidator`] and [`TrainValidationSplit`] and their models,
//! of any estimator and evaluator, and their persistence of PySpark's Python format
//! (`_ValidatorSharedReadWrite`), which PySpark loads, and which they load of PySpark.
use super::meta::{converted, python_float};
use super::*;
use spark_connect_core::error::Result;
use std::sync::{Arc, OnceLock};

mod cross_validator;
mod param_grid;
mod persistence;
mod split;
mod train_validation_split;

pub use cross_validator::{CrossValidator, CrossValidatorModel};
pub use param_grid::ParamGridBuilder;
pub use split::{k_fold, train_validation_split};
pub use train_validation_split::{TrainValidationSplit, TrainValidationSplitModel};

pub(super) const CROSS_VALIDATOR_CLASS: &str = "pyspark.ml.tuning.CrossValidator";
pub(super) const CROSS_VALIDATOR_MODEL_CLASS: &str = "pyspark.ml.tuning.CrossValidatorModel";
pub(super) const TRAIN_VALIDATION_SPLIT_CLASS: &str = "pyspark.ml.tuning.TrainValidationSplit";
pub(super) const TRAIN_VALIDATION_SPLIT_MODEL_CLASS: &str =
    "pyspark.ml.tuning.TrainValidationSplitModel";

/// A random seed, drawn for the default seed of a class of validators.
fn random_seed() -> i64 {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    i64::from_str_radix(&hex[..15], 16).unwrap_or_default()
}

// The default seed of each class of validators and of its model, drawn once per process: PySpark's
// default seed is `hash(type(self).__name__)`, which is the same for every instance of a class
// within a process (and differs between processes, as Python randomizes the hash of a string).
static CROSS_VALIDATOR_SEED: OnceLock<i64> = OnceLock::new();
static CROSS_VALIDATOR_MODEL_SEED: OnceLock<i64> = OnceLock::new();
static TRAIN_VALIDATION_SPLIT_SEED: OnceLock<i64> = OnceLock::new();
static TRAIN_VALIDATION_SPLIT_MODEL_SEED: OnceLock<i64> = OnceLock::new();

/// The default seed of the class whose cell is `cell`, the same in each call of the process.
fn process_seed(cell: &'static OnceLock<i64>) -> i64 {
    *cell.get_or_init(random_seed)
}

/// The value of the param `name` of the validator of the JVM class `class` and the uid `uid` in
/// `map`, converted as its param's type converter converts it, if the map sets it.
fn own_value(class: &str, uid: &str, map: &ParamMap, name: &str) -> Result<Option<MlValue>> {
    map.get(uid, name)
        .map(|value| converted(class, name, value))
        .transpose()
}

/// The value of an own param of [`own_value`], as `read` makes of it, or PySpark's `TypeError`.
fn own_as<T>(
    class: &str,
    uid: &str,
    map: &ParamMap,
    name: &str,
    read: impl Fn(&MlValue) -> Option<T>,
) -> Result<Option<T>> {
    match own_value(class, uid, map, name)? {
        None => Ok(None),
        Some(value) => read(&value).map(Some).ok_or_else(|| {
            SparkError::value_msg(format!(
                "the param {name} of {uid} has no value of its type"
            ))
        }),
    }
}

/// The params of a validator, of PySpark's `_ValidatorParams` and `HasParallelism` and
/// `HasCollectSubModels`: its estimator, param maps and evaluator, its seed (the default of its
/// class's seed, see [`process_seed`]), its parallelism and whether it keeps the sub-models.
#[derive(Clone)]
struct Common {
    estimator: Option<Box<dyn EstimatorStage>>,
    param_maps: Vec<ParamMap>,
    evaluator: Option<Box<dyn EvaluatorStage>>,
    seed: Option<i64>,
    default_seed: i64,
    parallelism: i64,
    collect_sub_models: bool,
}

impl Common {
    /// The common params of the model of a validator: the validator's explicit seed (PySpark's
    /// `_copyValues` copies a set param), and the default seed of the model's class.
    fn model_common(&self, default_seed: i64) -> Self {
        let mut model = self.clone();
        model.default_seed = default_seed;
        model
    }

    fn new(default_seed: i64) -> Self {
        Self {
            estimator: None,
            param_maps: Vec::new(),
            evaluator: None,
            seed: None,
            default_seed,
            parallelism: 1,
            collect_sub_models: false,
        }
    }

    /// Set the values of `map` of the validator's own params (its seed, parallelism and
    /// `collectSubModels`), of the validator of the class `class` and the uid `uid`, as PySpark's
    /// `Params.copy(extra)` of a validator sets them.
    fn apply_own(&mut self, class: &str, uid: &str, map: &ParamMap) -> Result<()> {
        if let Some(seed) = own_as(class, uid, map, "seed", MlValue::as_i64)? {
            self.seed = Some(seed);
        }
        if let Some(parallelism) = own_as(class, uid, map, "parallelism", MlValue::as_i64)? {
            self.parallelism = parallelism;
        }
        if let Some(collect) = own_as(class, uid, map, "collectSubModels", MlValue::as_bool)? {
            self.collect_sub_models = collect;
        }
        Ok(())
    }

    /// Set the values of `map` of the params of the validator's estimator and evaluator, as the
    /// validators' `copy(extra)` copies them (after the validator's own params).
    fn apply_stages(&mut self, map: &ParamMap) -> Result<()> {
        if let Some(estimator) = &mut self.estimator {
            estimator.apply_param_map(map)?;
        }
        if let Some(evaluator) = &mut self.evaluator {
            evaluator.apply_param_map(map)?;
        }
        Ok(())
    }

    fn estimator(&self) -> Result<&dyn EstimatorStage> {
        self.estimator
            .as_deref()
            .ok_or_else(|| SparkError::value_msg("the validator has no estimator: set_estimator"))
    }

    fn evaluator(&self) -> Result<&dyn EvaluatorStage> {
        self.evaluator
            .as_deref()
            .ok_or_else(|| SparkError::value_msg("the validator has no evaluator: set_evaluator"))
    }

    fn seed(&self) -> i64 {
        self.seed.unwrap_or(self.default_seed)
    }
}

impl std::fmt::Debug for Common {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValidatorParams")
            .field(
                "estimator",
                &self.estimator.as_ref().map(|e| e.operator().uid.clone()),
            )
            .field("param_maps", &self.param_maps.len())
            .field(
                "evaluator",
                &self.evaluator.as_ref().map(|e| e.operator().uid.clone()),
            )
            .field("seed", &self.seed())
            .field("parallelism", &self.parallelism)
            .field("collect_sub_models", &self.collect_sub_models)
            .finish()
    }
}

/// The fits of a copy of `estimator` of each map of `maps` on `train`, each evaluated by
/// `evaluator` on the transform of `validation` by the model of the map, in `parallelism`
/// threads (at most one per map), as PySpark's `_parallelFitTasks` in its `ThreadPool`: the metric
/// and the model of each map, in the order of the maps.
fn parallel_fits(
    estimator: &dyn EstimatorStage,
    maps: &[ParamMap],
    evaluator: &dyn EvaluatorStage,
    train: &DataFrame,
    validation: &DataFrame,
    parallelism: i64,
) -> Result<Vec<(f64, Box<dyn Model>)>> {
    let threads = parallelism.min(maps.len() as i64).max(1) as usize;
    let next = std::sync::atomic::AtomicUsize::new(0);
    type Slot = std::sync::Mutex<Option<Result<(f64, Box<dyn Model>)>>>;
    let results: Vec<Slot> = maps.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if index >= maps.len() {
                    break;
                }
                let result = (|| {
                    let mut copy = estimator.clone_stage();
                    copy.apply_param_map(&maps[index])?;
                    let model = copy.fit(train)?;
                    // As `model.transform(validation, epm[index])`: of a copy of the map, as
                    // `Transformer.transform` copies the model of a map that is not empty.
                    let mut evaluated = model.clone_box();
                    if !maps[index].is_empty() {
                        evaluated.apply_param_map(&maps[index])?;
                    }
                    let metric = evaluator.evaluate(&evaluated.transform(validation)?)?;
                    Ok((metric, model))
                })();
                *results[index].lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
            });
        }
    });
    results
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .unwrap_or_else(|| Err(SparkError::value_msg("a fit of a param map did not run")))
        })
        .collect()
}

/// PySpark's check of its pool of `min(parallelism, number of param maps)` threads.
fn check_pool(parallelism: i64, maps: usize) -> Result<()> {
    if parallelism.min(maps as i64) < 1 {
        return Err(SparkError::value_msg(
            "Number of processes must be at least 1",
        ));
    }
    Ok(())
}

/// Run `body` of `dataset` cached, as `_cache_spark_dataset` does by default: persisted
/// (`MEMORY_AND_DISK_DESER`), and unpersisted after, or of a copy saved under
/// `SPARKML_TEMP_DFS_PATH` when that is set.
fn with_cached<R>(dataset: &DataFrame, body: impl FnOnce(&DataFrame) -> Result<R>) -> Result<R> {
    let level = proto::StorageLevel {
        use_disk: true,
        use_memory: true,
        use_off_heap: false,
        deserialized: true,
        replication: 1,
    };
    with_cached_at(dataset, level, true, body)
}

/// Run `body` of `dataset` cached at `level`, as `_cache_spark_dataset(dataset,
/// storageLevel=level, enable=enable)`: of `dataset` itself, uncached, if not `enable`; else of a
/// copy saved under `SPARKML_TEMP_DFS_PATH`, if set, which the ML helper deletes after; else
/// persisted at `level`, and unpersisted after `body` returns.
pub(super) fn with_cached_at<R>(
    dataset: &DataFrame,
    level: proto::StorageLevel,
    enable: bool,
    body: impl FnOnce(&DataFrame) -> Result<R>,
) -> Result<R> {
    if !enable {
        return body(dataset);
    }
    match std::env::var("SPARKML_TEMP_DFS_PATH") {
        Ok(dir) if !dir.is_empty() => {
            let path = join_path(&dir, &uuid::Uuid::new_v4().simple().to_string());
            dataset.write().save(Some(&path))?;
            let loaded = dataset.session.read().load(Some(&path));
            let result = body(&loaded);
            let removed = handle_overwrite(&dataset.session, &path);
            let value = result?;
            removed?;
            Ok(value)
        }
        _ => {
            dataset.persist(level)?;
            let result = body(dataset);
            let unpersisted = dataset.unpersist(false);
            let value = result?;
            unpersisted?;
            Ok(value)
        }
    }
}

/// The index of the best of `metrics`, as numpy's `argmax` for an evaluator whose larger metrics
/// are better, else `argmin`: the first of the best, and the first NaN of any.
fn best_index(metrics: &[f64], larger_is_better: bool) -> usize {
    if let Some(nan) = metrics.iter().position(|m| m.is_nan()) {
        return nan;
    }
    let mut best = 0;
    for (i, &metric) in metrics.iter().enumerate().skip(1) {
        let better = if larger_is_better {
            metric > metrics[best]
        } else {
            metric < metrics[best]
        };
        if better {
            best = i;
        }
    }
    best
}

/// The fit of the best map of `maps` on the whole dataset `df`, by a copy of `estimator`.
fn fit_best(
    estimator: &dyn EstimatorStage,
    maps: &[ParamMap],
    best: usize,
    df: &DataFrame,
) -> Result<Box<dyn Model>> {
    let mut copy = estimator.clone_stage();
    copy.apply_param_map(&maps[best])?;
    copy.fit(df)
}

/// PySpark's `assert self.subModels is not None` of the `copy` of a model of the validator class
/// `class`: a bare `AssertionError` of the model of a fit of no `collectSubModels`, which fails an
/// outer validator's evaluation of a param map too, as its `model.transform(validation,
/// epm[index])` copies the model of the map.
fn no_sub_models(class: &str) -> SparkError {
    assertion_error(format!(
        "{class}.copy asserts that the model has sub-models (`assert self.subModels is not \
         None`), and this model has none: fit it with collect_sub_models to copy it of a param map"
    ))
}

/// Copies of `models`, as PySpark's `[sub_model.copy() for sub_model in models]` copies the
/// sub-models of a validator's model: of no param map (whose copy of a validator's model of no
/// sub-models fails as its own `copy` does).
fn copied_models(models: &[Box<dyn Model>]) -> Result<Vec<Box<dyn Model>>> {
    models
        .iter()
        .map(|model| {
            let mut copy = model.clone_box();
            copy.apply_param_map(&ParamMap::new())?;
            Ok(copy)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_best_metric_is_numpys_argmax_or_argmin_of_the_first_nan() {
        assert_eq!(best_index(&[0.1, 0.9, 0.9, 0.3], true), 1);
        assert_eq!(best_index(&[0.1, 0.9, 0.05, 0.05], false), 2);
        assert_eq!(best_index(&[0.1, f64::NAN, 0.9, f64::NAN], true), 1);
        assert_eq!(best_index(&[0.1, f64::NAN], false), 1);
        assert_eq!(best_index(&[0.4], true), 0);
    }
    #[test]
    fn the_models_of_the_validators_apply_a_param_map_as_their_copy_in_pyspark() {
        // As `CrossValidatorModel.copy(extra)` and `TrainValidationSplitModel.copy(extra)`: a copy
        // of the best model of `extra`, PySpark's `assert self.subModels is not None` (a bare
        // AssertionError of a model of no sub-models, also of no extra), copies of the sub-models of
        // no extra (which fail as their own `copy` does), and the model's own params of `extra`, as
        // `_copyValues` sets the params of the model's uid.
        let assembler = VectorAssembler::new().set_output_col("v");
        let assembler_uid = assembler.operator().uid.clone();
        let best = || -> Box<dyn Model> {
            Box::new(PipelineModel::of_stages(vec![PipelineStage::transformer(
                assembler.clone(),
            )]))
        };
        let output_col = |model: &dyn Model| {
            let pipeline = model.downcast_ref::<PipelineModel>().expect("a pipeline");
            let PipelineStage::Transformer(stage) = &pipeline.stages()[0] else {
                panic!("a transformer stage");
            };
            stage.params().string_opt("outputCol").map(str::to_string)
        };
        let cv_model = |sub_models| CrossValidatorModel::of_models(best(), sub_models);
        let tvs_model = |sub_models| TrainValidationSplitModel::of_models(best(), sub_models);
        let of_best = ParamMap::new().put(&assembler_uid, "outputCol", MlValue::String("w".into()));
        let assertion = |result: Result<()>| {
            let error = result.expect_err("the assert of the sub-models");
            assert_eq!(error.kind, SparkErrorKind::AssertionError);
            assert!(
                error
                    .to_string()
                    .contains("(`assert self.subModels is not None`)"),
                "{error}"
            );
        };
        for map in [of_best.clone(), ParamMap::new()] {
            assertion(cv_model(None).apply_param_map(&map));
            assertion(tvs_model(None).apply_param_map(&map));
        }

        let mut model = cv_model(Some(vec![vec![best()], vec![best()]]));
        let uid = model.uid().to_string();
        let map = of_best
            .clone()
            .put(&uid, "numFolds", MlValue::Int(5))
            .put(&uid, "foldCol", MlValue::String("fold".into()))
            .put(&uid, "seed", MlValue::Int(9));
        model.apply_param_map(&map).unwrap();
        assert_eq!(
            (model.num_folds(), model.fold_col(), model.seed()),
            (5, "fold", 9)
        );
        assert_eq!(output_col(model.best_model()).as_deref(), Some("w"));
        let folds = model.sub_models().expect("sub-models");
        assert_eq!(folds.len(), 2);
        assert_eq!(output_col(folds[0][0].as_ref()).as_deref(), Some("v"));

        let mut model = tvs_model(Some(vec![best()]));
        let uid = model.uid().to_string();
        let map = of_best
            .clone()
            .put(&uid, "trainRatio", MlValue::Double(0.5))
            .put(&uid, "seed", MlValue::Int(9));
        model.apply_param_map(&map).unwrap();
        assert_eq!((model.train_ratio(), model.seed()), (0.5, 9));
        assert_eq!(output_col(model.best_model()).as_deref(), Some("w"));
        let sub_models = model.sub_models().expect("sub-models");
        assert_eq!(output_col(sub_models[0].as_ref()).as_deref(), Some("v"));

        // A sub-model of no sub-models of its own fails its copy, of PySpark's
        // `[sub_model.copy() for ...]`.
        assertion(cv_model(Some(vec![vec![Box::new(cv_model(None))]])).apply_param_map(&of_best));
        assertion(tvs_model(Some(vec![Box::new(tvs_model(None))])).apply_param_map(&of_best));
    }
    #[test]
    fn the_default_seed_of_a_class_of_validators_is_constant_in_a_process() {
        // PySpark's default seed is `hash(type(self).__name__)`: the same for each instance.
        assert_eq!(CrossValidator::new().seed(), CrossValidator::new().seed());
        assert_eq!(
            TrainValidationSplit::new().seed(),
            TrainValidationSplit::new().seed()
        );
        assert_eq!(CrossValidator::new().set_seed(3).seed(), 3);
    }
}
