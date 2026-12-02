// SPDX-License-Identifier: Apache-2.0
//! Python bindings for CrossValidator and its fitted model.
use super::persistence::{
    get_and_set_params, load_shared, persist_sub_models, reset_uid, save_impl, save_model_at,
    set_shared, validate_params,
};
use super::*;

const CROSS_VALIDATOR_CLASS: &str = "pyspark.ml.tuning.CrossValidator";
const CROSS_VALIDATOR_MODEL_CLASS: &str = "pyspark.ml.tuning.CrossValidatorModel";

/// The params of the constructor and `setParams` of a CrossValidator, in PySpark's order.
const CROSS_VALIDATOR_PARAMS: &[(&str, Kind)] = &[
    ("estimator", Kind::Identity),
    ("estimatorParamMaps", Kind::Identity),
    ("evaluator", Kind::Identity),
    ("numFolds", Kind::Int),
    ("seed", Kind::Int),
    ("parallelism", Kind::Int),
    ("collectSubModels", Kind::Bool),
    ("foldCol", Kind::Str),
];

/// PySpark's `CrossValidator`: k-fold cross validation of an estimator over its param maps.
#[pyclass(
    subclass,
    name = "CrossValidator",
    module = "pyspark.ml.connect.tuning"
)]
pub struct PyCrossValidator {
    uid: String,
    values: ParamValues,
}

validator!(
    PyCrossValidator,
    CROSS_VALIDATOR_CLASS,
    [
        "collectSubModels",
        "parallelism",
        "seed",
        "numFolds",
        "foldCol"
    ]
);

/// PySpark's `CrossValidatorModel`: the best model of a cross validation, the average and the
/// standard deviation of the metrics of each param map over the folds, and the sub-models of each
/// fold and param map, as PySpark's attributes of the instance.
#[pyclass(
    subclass,
    dict,
    name = "CrossValidatorModel",
    module = "pyspark.ml.connect.tuning"
)]
pub struct PyCrossValidatorModel {
    uid: String,
    values: ParamValues,
}

validator!(
    PyCrossValidatorModel,
    CROSS_VALIDATOR_MODEL_CLASS,
    ["seed", "numFolds", "foldCol"]
);

impl PyCrossValidatorModel {
    /// Populate the same instance attributes as the Python constructor, including for a
    /// model created by native fit or load without running Python's __init__.
    fn set_results(
        model: &Bound<'_, Self>,
        best_model: Py<PyAny>,
        avg_metrics: Option<&Bound<'_, PyAny>>,
        sub_models: Py<PyAny>,
        std_metrics: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let py = model.py();
        model.setattr("bestModel", best_model)?;
        model.setattr("avgMetrics", or_empty_list(py, avg_metrics)?)?;
        model.setattr("subModels", sub_models)?;
        model.setattr("stdMetrics", or_empty_list(py, std_metrics)?)
    }

    fn of<'py>(
        py: Python<'py>,
        best_model: Py<PyAny>,
        avg_metrics: Option<&Bound<'py, PyAny>>,
        sub_models: Py<PyAny>,
        std_metrics: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        let model = object::new_object(
            py,
            Self {
                uid: params_api::random_uid(py, "CrossValidatorModel")?,
                values: ParamValues::new(),
            },
        )?;
        Self::set_results(&model, best_model, avg_metrics, sub_models, std_metrics)?;
        Ok(model)
    }
}

/// The folds of `dataset` of the cross validator `slf`, as `CrossValidator._kFold`: of the core's
/// [`k_fold`], as Python DataFrames.
fn cross_validator_folds<'py>(
    slf: &Bound<'py, PyCrossValidator>,
    dataset: &Bound<'py, PyAny>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    let py = slf.py();
    let n_folds = slf.call_method1("getOrDefault", (slf.getattr("numFolds")?,))?;
    let fold_col = slf.call_method1("getOrDefault", (slf.getattr("foldCol")?,))?;
    let random = !fold_col.is_truthy()?;
    let seed = if random { split_seed(slf)? } else { None };
    let n_folds: i64 = n_folds.extract()?;
    if random && n_folds == 0 {
        // PySpark's `1.0 / nFolds`.
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
            "float division by zero",
        ));
    }
    let fold_col: String = if random {
        String::new()
    } else {
        fold_col.extract()?
    };
    let df = split_dataframe(dataset)?;
    let uid = slf.try_borrow()?.uid.clone();
    let session = df.spark_session();
    // Of the plan of the dataset, which the folds are built over.
    let folds = split_result(crate::interrupt::interruptible_outcome_of_values(
        py,
        &session,
        df.held_parts(),
        || k_fold(&df, n_folds, &fold_col, seed, &uid).map_err(Box::new),
    )?)?;
    folds
        .into_iter()
        .map(|(train, validation)| Ok((py_dataframe(py, train)?, py_dataframe(py, validation)?)))
        .collect()
}

/// `len(range(n))`, of PySpark's `range(nFolds)`.
fn range_len(n: &Bound<'_, PyAny>) -> PyResult<usize> {
    n.py()
        .import("builtins")?
        .getattr("range")?
        .call1((n,))?
        .len()
}

/// The fit of the cross validator `slf` of `dataset`, as `CrossValidator._fit`.
fn cross_validator_fit(
    slf: &Bound<'_, PyCrossValidator>,
    dataset: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let py = slf.py();
    let est = slf.call_method1("getOrDefault", (slf.getattr("estimator")?,))?;
    let epm = slf.call_method1("getOrDefault", (slf.getattr("estimatorParamMaps")?,))?;
    let num_models = epm.len()?;
    let eva = slf.call_method1("getOrDefault", (slf.getattr("evaluator")?,))?;
    let n_folds = range_len(&slf.call_method1("getOrDefault", (slf.getattr("numFolds")?,))?)?;
    let metrics_all = PyList::empty(py);
    for _ in 0..n_folds {
        metrics_all.append(PyList::new(py, vec![0.0f64; num_models])?)?;
    }
    let pool = thread_pool(slf.as_any(), num_models)?;
    let result = (|| -> PyResult<Option<Bound<'_, PyList>>> {
        let collect = slf.call_method0("getCollectSubModels")?;
        let sub_models = if collect.is_truthy()? {
            let folds = PyList::empty(py);
            for _ in 0..n_folds {
                folds.append(PyList::new(py, (0..num_models).map(|_| py.None()))?)?;
            }
            Some(folds)
        } else {
            None
        };
        let datasets = slf.call_method1("_kFold", (dataset,))?;
        for i in 0..n_folds {
            let fold = datasets.get_item(i)?;
            let validation = fold.get_item(1)?;
            let train = fold.get_item(0)?;
            with_cached(&train, &validation, |train, validation| {
                parallel_fits(
                    &pool,
                    dataset,
                    &est,
                    train,
                    &eva,
                    validation,
                    &epm,
                    &collect,
                    |j, metric, sub_model| {
                        metrics_all.get_item(i)?.set_item(&j, metric)?;
                        if let Some(sub_models) = &sub_models {
                            sub_models.get_item(i)?.set_item(&j, sub_model)?;
                        }
                        Ok(())
                    },
                )
            })?;
        }
        Ok(sub_models)
    })();
    pool.call_method0("close")?;
    let sub_models = result?;
    let (metrics, std_metrics): (Bound<'_, PyAny>, Bound<'_, PyAny>) = py
        .import("pyspark.ml.tuning")?
        .getattr("CrossValidator")?
        .call_method1("_gen_avg_and_std_metrics", (&metrics_all,))?
        .extract()?;
    let index = best_index(&eva, &metrics)?;
    let best_model = est.call_method1("fit", (dataset, epm.get_item(index)?))?;
    let sub_models = match sub_models {
        Some(sub_models) => sub_models.into_any().unbind(),
        None => py.None(),
    };
    let model = PyCrossValidatorModel::of(
        py,
        best_model.unbind(),
        Some(&metrics),
        sub_models,
        Some(&std_metrics),
    )?;
    if slf.hasattr("_copyValues")? {
        return Ok(slf.call_method1("_copyValues", (model,))?.unbind());
    }
    copy_values(slf, &model, None)?;
    Ok(model.into_any().unbind())
}

native_pymethods! {
    PyCrossValidator;
    persistence: python;
    params: [
        "collectSubModels" => (
            "getCollectSubModels",
            get_collect_sub_models,
            param_collect_sub_models
        ),
        "estimator" => ("getEstimator", get_estimator, param_estimator),
        "estimatorParamMaps" => (
            "getEstimatorParamMaps",
            get_estimator_param_maps,
            param_estimator_param_maps
        ),
        "evaluator" => ("getEvaluator", get_evaluator, param_evaluator),
        "foldCol" => ("getFoldCol", get_fold_col, param_fold_col),
        "numFolds" => ("getNumFolds", get_num_folds, param_num_folds),
        "parallelism" => ("getParallelism", get_parallelism, param_parallelism),
        "seed" => ("getSeed", get_seed, param_seed),
    ];

    /// Visit the Python objects that the validator holds, of Python's garbage collector.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        self.gc_traverse(&visit)
    }

    /// Break a reference cycle that the garbage collector found unreachable.
    fn __clear__(&mut self) {
        self.gc_clear();
    }

    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(*, estimator=None, estimatorParamMaps=None, evaluator=None, \
                          numFolds=3, seed=None, parallelism=1, collectSubModels=False, \
                          foldCol='')"
    )]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let (uid, values) =
            of_init_params(py, "CrossValidator", CROSS_VALIDATOR_PARAMS, args, kwargs)?;
        Ok(Self { uid, values })
    }

    #[pyo3(
        name = "setParams",
        signature = (*args, **kwargs),
        text_signature = "(self, *, estimator=None, estimatorParamMaps=None, evaluator=None, \
                          numFolds=3, seed=None, parallelism=1, collectSubModels=False, \
                          foldCol='')"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(slf, "CrossValidator", CROSS_VALIDATOR_PARAMS, args, kwargs)
    }

    #[pyo3(name = "setEstimator")]
    fn set_estimator<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        set_one(slf, "estimator", value)
    }

    #[pyo3(name = "setEstimatorParamMaps")]
    fn set_estimator_param_maps<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        set_one(slf, "estimatorParamMaps", value)
    }

    #[pyo3(name = "setEvaluator")]
    fn set_evaluator<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        set_one(slf, "evaluator", value)
    }

    #[pyo3(name = "setNumFolds")]
    fn set_num_folds<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        set_one(slf, "numFolds", value)
    }

    #[pyo3(name = "setFoldCol")]
    fn set_fold_col<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        set_one(slf, "foldCol", value)
    }

    #[pyo3(name = "setSeed")]
    fn set_seed<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        set_one(slf, "seed", value)
    }

    #[pyo3(name = "setParallelism")]
    fn set_parallelism<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        set_one(slf, "parallelism", value)
    }

    #[pyo3(name = "setCollectSubModels")]
    fn set_collect_sub_models<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        set_one(slf, "collectSubModels", value)
    }

    #[pyo3(name = "_kFold")]
    fn k_fold<'py>(
        slf: &Bound<'py, Self>,
        dataset: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
        cross_validator_folds(slf, dataset)
    }

    /// The cross validation of `dataset`, as `Estimator.fit` (a param map fits a copy, a list or
    /// tuple of them fits once each) and `CrossValidator._fit`.
    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyAny>>> {
        fit_with(slf, dataset, params, || cross_validator_fit(slf, dataset))
    }

    /// The fits of a copy of the validator, one per param map, as `Estimator.fitMultiple`.
    #[pyo3(name = "fitMultiple")]
    #[allow(non_snake_case)]
    fn fit_multiple<'py>(
        slf: &Bound<'py, Self>,
        dataset: &Bound<'py, PyAny>,
        paramMaps: &Bound<'py, PyAny>,
    ) -> PyResult<Py<params_api::PyFitMultipleIterator>> {
        params_api::fit_multiple(slf.as_any(), dataset, paramMaps)
    }

    /// A copy, as `CrossValidator.copy` (see [`copy_validator`]).
    #[pyo3(name = "copy", signature = (extra=None))]
    fn copy<'py>(slf: &Bound<'py, Self>, extra: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, Self>> {
        copy_validator(slf, extra)
    }

    /// The writer, as `CrossValidator.write` over Spark Connect (`RemoteMLWriter`, which saves
    /// as `CrossValidatorWriter`).
    fn write(slf: &Bound<'_, Self>) -> PyResult<Py<object::PyMLWriter>> {
        object::PyMLWriter::new(object::WriteTarget::Python(save_cross_validator))
            .object_of(slf.as_any())
    }

    /// Save to `path`, as `MLWritable.save`: `self.write().save(path)`.
    fn save(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.call_method0("write")?.call_method1("save", (path,))?;
        Ok(())
    }

    /// The reader, as `CrossValidator.read` over Spark Connect (`CrossValidatorReader`).
    #[classmethod]
    fn read(cls: &Bound<'_, pyo3::types::PyType>) -> PyResult<Py<object::PyMLReader>> {
        let reader = object::PyMLReader::python(load_cross_validator);
        reader.object_of(cls.as_any())
    }

    /// Load from `path`, as `MLReadable.load`: `cls.read().load(path)`.
    #[classmethod]
    fn load(
        cls: &Bound<'_, pyo3::types::PyType>,
        path: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        Ok(cls.call_method0("read")?.call_method1("load", (path,))?.unbind())
    }
}

native_pymethods! {
    PyCrossValidatorModel;
    persistence: python;
    params: [
        "estimator" => ("getEstimator", get_estimator, param_estimator),
        "estimatorParamMaps" => (
            "getEstimatorParamMaps",
            get_estimator_param_maps,
            param_estimator_param_maps
        ),
        "evaluator" => ("getEvaluator", get_evaluator, param_evaluator),
        "foldCol" => ("getFoldCol", get_fold_col, param_fold_col),
        "numFolds" => ("getNumFolds", get_num_folds, param_num_folds),
        "seed" => ("getSeed", get_seed, param_seed),
    ];

    /// Visit the Python objects that the validator holds, of Python's garbage collector.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        self.gc_traverse(&visit)
    }

    /// Break a reference cycle that the garbage collector found unreachable.
    fn __clear__(&mut self) {
        self.gc_clear();
    }

    /// `CrossValidatorModel(bestModel, ...)`, of a uid of the class of the object, as
    /// `Identifiable._randomUID` names it (`MyCrossValidatorModel_...` of a Python subclass).
    #[new]
    #[classmethod]
    #[pyo3(signature = (bestModel=None, avgMetrics=None, subModels=None, stdMetrics=None))]
    #[allow(non_snake_case)]
    fn new(
        cls: &Bound<'_, pyo3::types::PyType>,
        bestModel: Option<Py<PyAny>>,
        avgMetrics: Option<&Bound<'_, PyAny>>,
        subModels: Option<Py<PyAny>>,
        stdMetrics: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<Self>> {
        let py = cls.py();
        let uid = params_api::random_uid(py, &cls.name()?.to_string())?;
        let model = crate::reduce::new_of_class(cls, Self { uid, values: ParamValues::new() })?;
        // The published class initializes its attributes in Python. Its __new__ must also
        // allocate an empty dictionary when pickle restores a model with deleted attributes.
        let python_init = match object::public_class::<Self>(py) {
            Some(public) => cls.is_subclass(&public)?,
            None => false,
        };
        if !python_init {
            Self::set_results(
                &model,
                bestModel.unwrap_or_else(|| py.None()),
                avgMetrics,
                subModels.unwrap_or_else(|| py.None()),
                stdMetrics,
            )?;
        }
        Ok(model.unbind())
    }

    /// The transform of `dataset` by the best model, as `CrossValidatorModel._transform`.
    #[pyo3(signature = (dataset, params=None))]
    fn transform<'py>(
        slf: &Bound<'py, Self>,
        dataset: &Bound<'py, PyAny>,
        params: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        transform_best(slf.as_any(), dataset, params)
    }

    /// A copy, as `CrossValidatorModel.copy`: of a new uid, of a copy of the best model of
    /// `extra`, of copies of the metrics and the sub-models (which a model of no sub-models fails,
    /// of PySpark's `assert`), and of the params of the model and of `extra`.
    #[pyo3(name = "copy", signature = (extra=None))]
    fn copy(slf: &Bound<'_, Self>, extra: Option<&Bound<'_, PyAny>>) -> PyResult<Py<Self>> {
        let py = slf.py();
        let extra = extra_or_empty(py, extra);
        let best_model = slf.getattr("bestModel")?.call_method1("copy", (&extra,))?;
        let avg_metrics = list_of(&slf.getattr("avgMetrics")?)?;
        let sub_models = slf.getattr("subModels")?;
        if sub_models.is_none() {
            return Err(pyo3::exceptions::PyAssertionError::new_err(()));
        }
        let folds = PyList::empty(py);
        for fold in sub_models.try_iter()? {
            folds.append(copied_models(&fold?)?)?;
        }
        let std_metrics = list_of(&slf.getattr("stdMetrics")?)?;
        let model = Self::of(
            py,
            best_model.unbind(),
            Some(&avg_metrics),
            folds.into_any().unbind(),
            Some(&std_metrics),
        )?;
        copy_values(slf, &model, Some(&extra))?;
        Ok(model.unbind())
    }

    /// The writer, as `CrossValidatorModel.write` over Spark Connect (`RemoteMLWriter`, which saves
    /// as `CrossValidatorModelWriter`, of its option `persistSubModels`).
    fn write(slf: &Bound<'_, Self>) -> PyResult<Py<object::PyMLWriter>> {
        object::PyMLWriter::new(object::WriteTarget::Python(save_cross_validator_model))
            .object_of(slf.as_any())
    }

    fn save(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.call_method0("write")?.call_method1("save", (path,))?;
        Ok(())
    }

    #[classmethod]
    fn read(cls: &Bound<'_, pyo3::types::PyType>) -> PyResult<Py<object::PyMLReader>> {
        let reader = object::PyMLReader::python(load_cross_validator_model);
        reader.object_of(cls.as_any())
    }

    #[classmethod]
    fn load(
        cls: &Bound<'_, pyo3::types::PyType>,
        path: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        Ok(cls.call_method0("read")?.call_method1("load", (path,))?.unbind())
    }
}

/// Save the cross validator `instance`, as `CrossValidatorWriter.saveImpl`.
fn save_cross_validator(
    instance: &Bound<'_, PyAny>,
    _spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
    _options: &Bound<'_, PyAny>,
) -> PyResult<()> {
    validate_params(instance)?;
    save_impl(
        instance.cast::<PyCrossValidator>()?,
        session,
        path,
        Vec::new(),
    )
}

/// Save the model `instance`, as `CrossValidatorModelWriter.saveImpl`: the validator's metadata of
/// `avgMetrics`, `persistSubModels` and the `stdMetrics` of a model that has them; the best model at
/// `bestModel`; and, of `persistSubModels`, each sub-model at `subModels/fold<i>/<j>`.
fn save_cross_validator_model(
    instance: &Bound<'_, PyAny>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
    options: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let py = instance.py();
    validate_params(instance)?;
    let persist = persist_sub_models(instance, options)?;
    let mut extra = vec![
        ("avgMetrics", instance.getattr("avgMetrics")?),
        (
            "persistSubModels",
            persist.into_pyobject(py)?.to_owned().into_any(),
        ),
    ];
    let std_metrics = instance.getattr("stdMetrics")?;
    if std_metrics.is_truthy()? {
        extra.push(("stdMetrics", std_metrics));
    }
    let model = instance.cast::<PyCrossValidatorModel>()?;
    save_impl(model, session, path, extra)?;
    save_model_at(
        &instance.getattr("bestModel")?,
        spark,
        join_path(path, "bestModel"),
    )?;
    if persist {
        let sub_models = instance.getattr("subModels")?;
        if sub_models.is_none() {
            return Err(PyValueError::new_err(NO_SUB_MODELS));
        }
        let sub_models_path = join_path(path, "subModels");
        let n_folds = range_len(&instance.call_method0("getNumFolds")?)?;
        let n_maps = instance.call_method0("getEstimatorParamMaps")?.len()?;
        for split_index in 0..n_folds {
            let split_path = join_path(&sub_models_path, &format!("fold{split_index}"));
            for param_index in 0..n_maps {
                let model = sub_models.get_item(split_index)?.get_item(param_index)?;
                save_model_at(
                    &model,
                    spark,
                    join_path(&split_path, &param_index.to_string()),
                )?;
            }
        }
    }
    Ok(())
}

/// Load the cross validator at `path`, as `CrossValidatorReader.load`.
fn load_cross_validator(
    py: Python<'_>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
) -> PyResult<Py<PyAny>> {
    let metadata = load_metadata_dict(py, session, path)?;
    let (estimator, evaluator, param_maps) = load_shared(py, spark, session, path, &metadata)?;
    let (uid, values) = (
        params_api::random_uid(py, "CrossValidator")?,
        ParamValues::new(),
    );
    let cv = crate::ml::object::new_object(py, PyCrossValidator { uid, values })?;
    set_shared(&cv, &estimator, &param_maps, &evaluator)?;
    reset_uid(&cv, &metadata.get_item("uid")?)?;
    get_and_set_params(&cv, &metadata, &["estimatorParamMaps"])?;
    Ok(cv.into_any().unbind())
}

/// Load the model at `path`, as `CrossValidatorModelReader.load`: of its best model and metrics,
/// and of its sub-models where they were saved, of PySpark's list of the folds, which repeats one
/// list of the models (`[[None] * n] * numFolds`), so that each fold has the models of the last.
fn load_cross_validator_model(
    py: Python<'_>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
) -> PyResult<Py<PyAny>> {
    let metadata = load_metadata_dict(py, session, path)?;
    let (estimator, evaluator, param_maps) = load_shared(py, spark, session, path, &metadata)?;
    let num_folds = metadata.get_item("paramMap")?.get_item("numFolds")?;
    let best_model = load_params_instance(py, spark, session, &join_path(path, "bestModel"))?;
    let avg_metrics = metadata.get_item("avgMetrics")?;
    let std_metrics = if metadata.contains("stdMetrics")? {
        Some(metadata.get_item("stdMetrics")?)
    } else {
        None
    };
    let persist = metadata.contains("persistSubModels")?
        && metadata.get_item("persistSubModels")?.is_truthy()?;
    let sub_models = if persist {
        let n_folds = range_len(&num_folds)?;
        let models = PyList::new(py, (0..param_maps.len()).map(|_| py.None()))?;
        let folds = PyList::new(py, vec![models.clone(); n_folds])?;
        for split_index in 0..n_folds {
            for param_index in 0..param_maps.len() {
                let model_path = join_path(
                    &join_path(&join_path(path, "subModels"), &format!("fold{split_index}")),
                    &param_index.to_string(),
                );
                let model = load_params_instance(py, spark, session, &model_path)?;
                folds.get_item(split_index)?.set_item(param_index, model)?;
            }
        }
        folds.into_any().unbind()
    } else {
        py.None()
    };
    let model = PyCrossValidatorModel::of(
        py,
        best_model.unbind(),
        Some(&avg_metrics),
        sub_models,
        std_metrics.as_ref(),
    )?;
    reset_uid(&model, &metadata.get_item("uid")?)?;
    set_shared(&model, &estimator, &param_maps, &evaluator)?;
    get_and_set_params(&model, &metadata, &["estimatorParamMaps"])?;
    Ok(model.into_any().unbind())
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::ml::object::register_class::<PyCrossValidator>(m)?;
    crate::ml::object::register_class::<PyCrossValidatorModel>(m)
}
