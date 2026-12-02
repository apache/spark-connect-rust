// SPDX-License-Identifier: Apache-2.0
//! Python bindings for TrainValidationSplit and its fitted model.
use super::persistence::{
    get_and_set_params, load_shared, persist_sub_models, reset_uid, save_impl, save_model_at,
    set_shared, validate_params,
};
use super::*;

const TRAIN_VALIDATION_SPLIT_CLASS: &str = "pyspark.ml.tuning.TrainValidationSplit";
const TRAIN_VALIDATION_SPLIT_MODEL_CLASS: &str = "pyspark.ml.tuning.TrainValidationSplitModel";

/// The params of the constructor and `setParams` of a TrainValidationSplit, in PySpark's order.
const TRAIN_VALIDATION_SPLIT_PARAMS: &[(&str, Kind)] = &[
    ("estimator", Kind::Identity),
    ("estimatorParamMaps", Kind::Identity),
    ("evaluator", Kind::Identity),
    ("trainRatio", Kind::Float),
    ("parallelism", Kind::Int),
    ("collectSubModels", Kind::Bool),
    ("seed", Kind::Int),
];

/// PySpark's `TrainValidationSplit`: the validation of an estimator over its param maps on one
/// random split of the dataset.
#[pyclass(
    subclass,
    name = "TrainValidationSplit",
    module = "pyspark.ml.connect.tuning"
)]
pub struct PyTrainValidationSplit {
    uid: String,
    values: ParamValues,
}

validator!(
    PyTrainValidationSplit,
    TRAIN_VALIDATION_SPLIT_CLASS,
    ["collectSubModels", "parallelism", "seed", "trainRatio"]
);

/// PySpark's `TrainValidationSplitModel`: the best model of a train validation split, the metric
/// of each param map, and the sub-models of each param map, as PySpark's attributes of the
/// instance.
#[pyclass(
    subclass,
    dict,
    name = "TrainValidationSplitModel",
    module = "pyspark.ml.connect.tuning"
)]
pub struct PyTrainValidationSplitModel {
    uid: String,
    values: ParamValues,
}

validator!(
    PyTrainValidationSplitModel,
    TRAIN_VALIDATION_SPLIT_MODEL_CLASS,
    ["seed", "trainRatio"]
);

impl PyTrainValidationSplitModel {
    fn set_results(
        model: &Bound<'_, Self>,
        best_model: Py<PyAny>,
        validation_metrics: Option<&Bound<'_, PyAny>>,
        sub_models: Py<PyAny>,
    ) -> PyResult<()> {
        model.setattr("bestModel", best_model)?;
        model.setattr(
            "validationMetrics",
            or_empty_list(model.py(), validation_metrics)?,
        )?;
        model.setattr("subModels", sub_models)
    }

    fn of<'py>(
        py: Python<'py>,
        best_model: Py<PyAny>,
        validation_metrics: Option<&Bound<'py, PyAny>>,
        sub_models: Py<PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        let model = object::new_object(
            py,
            Self {
                uid: params_api::random_uid(py, "TrainValidationSplitModel")?,
                values: ParamValues::new(),
            },
        )?;
        Self::set_results(&model, best_model, validation_metrics, sub_models)?;
        Ok(model)
    }
}

/// The fit of the train validation split `slf` of `dataset`, as `TrainValidationSplit._fit`.
fn train_validation_split_fit(
    slf: &Bound<'_, PyTrainValidationSplit>,
    dataset: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let py = slf.py();
    let est = slf.call_method1("getOrDefault", (slf.getattr("estimator")?,))?;
    let epm = slf.call_method1("getOrDefault", (slf.getattr("estimatorParamMaps")?,))?;
    let num_models = epm.len()?;
    let eva = slf.call_method1("getOrDefault", (slf.getattr("evaluator")?,))?;
    let train_ratio: f64 = slf
        .call_method1("getOrDefault", (slf.getattr("trainRatio")?,))?
        .extract()?;
    let seed = split_seed(slf)?;
    let df = split_dataframe(dataset)?;
    let uid = slf.getattr("uid")?.extract::<String>()?;
    let (train, validation) = train_validation_split(&df, train_ratio, seed, &uid);
    let (train, validation) = (py_dataframe(py, train)?, py_dataframe(py, validation)?);
    let (metrics, sub_models) = with_cached(&train, &validation, |train, validation| {
        let collect = slf.call_method0("getCollectSubModels")?;
        let sub_models = if collect.is_truthy()? {
            Some(PyList::new(py, (0..num_models).map(|_| py.None()))?)
        } else {
            None
        };
        let pool = thread_pool(slf.as_any(), num_models)?;
        let metrics = PyList::new(py, (0..num_models).map(|_| py.None()))?;
        let result = parallel_fits(
            &pool,
            dataset,
            &est,
            train,
            &eva,
            validation,
            &epm,
            &collect,
            |j, metric, sub_model| {
                metrics.as_any().set_item(&j, metric)?;
                if let Some(sub_models) = &sub_models {
                    sub_models.as_any().set_item(&j, sub_model)?;
                }
                Ok(())
            },
        );
        pool.call_method0("close")?;
        result.map(|()| (metrics, sub_models))
    })?;
    let index = best_index(&eva, metrics.as_any())?;
    let best_model = est.call_method1("fit", (dataset, epm.get_item(index)?))?;
    let sub_models = match sub_models {
        Some(sub_models) => sub_models.into_any().unbind(),
        None => py.None(),
    };
    let model = PyTrainValidationSplitModel::of(
        py,
        best_model.unbind(),
        Some(metrics.as_any()),
        sub_models,
    )?;
    if slf.hasattr("_copyValues")? {
        return Ok(slf.call_method1("_copyValues", (model,))?.unbind());
    }
    copy_values(slf, &model, None)?;
    Ok(model.into_any().unbind())
}

native_pymethods! {
    PyTrainValidationSplit;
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
        "parallelism" => ("getParallelism", get_parallelism, param_parallelism),
        "seed" => ("getSeed", get_seed, param_seed),
        "trainRatio" => ("getTrainRatio", get_train_ratio, param_train_ratio),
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
                          trainRatio=0.75, parallelism=1, collectSubModels=False, seed=None)"
    )]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let (uid, values) = of_init_params(
            py,
            "TrainValidationSplit",
            TRAIN_VALIDATION_SPLIT_PARAMS,
            args,
            kwargs,
        )?;
        Ok(Self { uid, values })
    }

    #[pyo3(
        name = "setParams",
        signature = (*args, **kwargs),
        text_signature = "(self, *, estimator=None, estimatorParamMaps=None, evaluator=None, \
                          trainRatio=0.75, parallelism=1, collectSubModels=False, seed=None)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(
            slf,
            "TrainValidationSplit",
            TRAIN_VALIDATION_SPLIT_PARAMS,
            args,
            kwargs,
        )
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

    #[pyo3(name = "setTrainRatio")]
    fn set_train_ratio<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        set_one(slf, "trainRatio", value)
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

    /// The validation of `dataset`, as `Estimator.fit` and `TrainValidationSplit._fit`.
    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyAny>>> {
        fit_with(slf, dataset, params, || train_validation_split_fit(slf, dataset))
    }

    #[pyo3(name = "fitMultiple")]
    #[allow(non_snake_case)]
    fn fit_multiple<'py>(
        slf: &Bound<'py, Self>,
        dataset: &Bound<'py, PyAny>,
        paramMaps: &Bound<'py, PyAny>,
    ) -> PyResult<Py<params_api::PyFitMultipleIterator>> {
        params_api::fit_multiple(slf.as_any(), dataset, paramMaps)
    }

    /// A copy, as `TrainValidationSplit.copy` (see [`copy_validator`]).
    #[pyo3(name = "copy", signature = (extra=None))]
    fn copy<'py>(slf: &Bound<'py, Self>, extra: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, Self>> {
        copy_validator(slf, extra)
    }

    /// The writer, as `TrainValidationSplit.write` over Spark Connect (`RemoteMLWriter`, which
    /// saves as `TrainValidationSplitWriter`).
    fn write(slf: &Bound<'_, Self>) -> PyResult<Py<object::PyMLWriter>> {
        object::PyMLWriter::new(object::WriteTarget::Python(save_train_validation_split))
            .object_of(slf.as_any())
    }

    fn save(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.call_method0("write")?.call_method1("save", (path,))?;
        Ok(())
    }

    #[classmethod]
    fn read(cls: &Bound<'_, pyo3::types::PyType>) -> PyResult<Py<object::PyMLReader>> {
        let reader = object::PyMLReader::python(load_train_validation_split);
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

native_pymethods! {
    PyTrainValidationSplitModel;
    persistence: python;
    params: [
        "estimator" => ("getEstimator", get_estimator, param_estimator),
        "estimatorParamMaps" => (
            "getEstimatorParamMaps",
            get_estimator_param_maps,
            param_estimator_param_maps
        ),
        "evaluator" => ("getEvaluator", get_evaluator, param_evaluator),
        "seed" => ("getSeed", get_seed, param_seed),
        "trainRatio" => ("getTrainRatio", get_train_ratio, param_train_ratio),
    ];

    /// Visit the Python objects that the validator holds, of Python's garbage collector.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        self.gc_traverse(&visit)
    }

    /// Break a reference cycle that the garbage collector found unreachable.
    fn __clear__(&mut self) {
        self.gc_clear();
    }

    /// `TrainValidationSplitModel(bestModel, ...)`, of a uid of the class of the object, as
    /// `Identifiable._randomUID` names it (`MyTrainValidationSplitModel_...` of a Python subclass).
    #[new]
    #[classmethod]
    #[pyo3(signature = (bestModel=None, validationMetrics=None, subModels=None))]
    #[allow(non_snake_case)]
    fn new(
        cls: &Bound<'_, pyo3::types::PyType>,
        bestModel: Option<Py<PyAny>>,
        validationMetrics: Option<&Bound<'_, PyAny>>,
        subModels: Option<Py<PyAny>>,
    ) -> PyResult<Py<Self>> {
        let py = cls.py();
        let uid = params_api::random_uid(py, &cls.name()?.to_string())?;
        let model = crate::reduce::new_of_class(cls, Self { uid, values: ParamValues::new() })?;
        // The published class runs PySpark's initializer; pickle only calls __new__.
        let python_init = match object::public_class::<Self>(py) {
            Some(public) => cls.is_subclass(&public)?,
            None => false,
        };
        if !python_init {
            Self::set_results(
                &model,
                bestModel.unwrap_or_else(|| py.None()),
                validationMetrics,
                subModels.unwrap_or_else(|| py.None()),
            )?;
        }
        Ok(model.unbind())
    }

    /// The transform of `dataset` by the best model, as `TrainValidationSplitModel._transform`.
    #[pyo3(signature = (dataset, params=None))]
    fn transform<'py>(
        slf: &Bound<'py, Self>,
        dataset: &Bound<'py, PyAny>,
        params: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        transform_best(slf.as_any(), dataset, params)
    }

    /// A copy, as `TrainValidationSplitModel.copy`: of a new uid, of a copy of the best model of
    /// `extra`, of copies of the metrics and the sub-models (which a model of no sub-models fails,
    /// of PySpark's `assert`), and of the params of the model and of `extra`.
    #[pyo3(name = "copy", signature = (extra=None))]
    fn copy(slf: &Bound<'_, Self>, extra: Option<&Bound<'_, PyAny>>) -> PyResult<Py<Self>> {
        let py = slf.py();
        let extra = extra_or_empty(py, extra);
        let best_model = slf.getattr("bestModel")?.call_method1("copy", (&extra,))?;
        let validation_metrics = list_of(&slf.getattr("validationMetrics")?)?;
        let sub_models = slf.getattr("subModels")?;
        if sub_models.is_none() {
            return Err(pyo3::exceptions::PyAssertionError::new_err(()));
        }
        let sub_models = copied_models(&sub_models)?;
        let model = Self::of(
            py,
            best_model.unbind(),
            Some(&validation_metrics),
            sub_models.into_any().unbind(),
        )?;
        copy_values(slf, &model, Some(&extra))?;
        Ok(model.unbind())
    }

    /// The writer, as `TrainValidationSplitModel.write` over Spark Connect (`RemoteMLWriter`,
    /// which saves as `TrainValidationSplitModelWriter`, of its option `persistSubModels`).
    fn write(slf: &Bound<'_, Self>) -> PyResult<Py<object::PyMLWriter>> {
        object::PyMLWriter::new(object::WriteTarget::Python(save_train_validation_split_model))
            .object_of(slf.as_any())
    }

    fn save(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.call_method0("write")?.call_method1("save", (path,))?;
        Ok(())
    }

    #[classmethod]
    fn read(cls: &Bound<'_, pyo3::types::PyType>) -> PyResult<Py<object::PyMLReader>> {
        let reader = object::PyMLReader::python(load_train_validation_split_model);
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

/// Save the train validation split `instance`, as `TrainValidationSplitWriter.saveImpl`.
fn save_train_validation_split(
    instance: &Bound<'_, PyAny>,
    _spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
    _options: &Bound<'_, PyAny>,
) -> PyResult<()> {
    validate_params(instance)?;
    save_impl(
        instance.cast::<PyTrainValidationSplit>()?,
        session,
        path,
        Vec::new(),
    )
}

/// Save the model `instance`, as `TrainValidationSplitModelWriter.saveImpl`: the validator's
/// metadata of `validationMetrics` and `persistSubModels`; the best model at `bestModel`; and, of
/// `persistSubModels`, each sub-model at `subModels/<j>`.
fn save_train_validation_split_model(
    instance: &Bound<'_, PyAny>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
    options: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let py = instance.py();
    validate_params(instance)?;
    let persist = persist_sub_models(instance, options)?;
    let extra = vec![
        ("validationMetrics", instance.getattr("validationMetrics")?),
        (
            "persistSubModels",
            persist.into_pyobject(py)?.to_owned().into_any(),
        ),
    ];
    let model = instance.cast::<PyTrainValidationSplitModel>()?;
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
        let n_maps = instance.call_method0("getEstimatorParamMaps")?.len()?;
        for param_index in 0..n_maps {
            let model = sub_models.get_item(param_index)?;
            save_model_at(
                &model,
                spark,
                join_path(&sub_models_path, &param_index.to_string()),
            )?;
        }
    }
    Ok(())
}

/// Load the train validation split at `path`, as `TrainValidationSplitReader.load`.
fn load_train_validation_split(
    py: Python<'_>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
) -> PyResult<Py<PyAny>> {
    let metadata = load_metadata_dict(py, session, path)?;
    let (estimator, evaluator, param_maps) = load_shared(py, spark, session, path, &metadata)?;
    let (uid, values) = (
        params_api::random_uid(py, "TrainValidationSplit")?,
        ParamValues::new(),
    );
    let tvs = crate::ml::object::new_object(py, PyTrainValidationSplit { uid, values })?;
    set_shared(&tvs, &estimator, &param_maps, &evaluator)?;
    reset_uid(&tvs, &metadata.get_item("uid")?)?;
    get_and_set_params(&tvs, &metadata, &["estimatorParamMaps"])?;
    Ok(tvs.into_any().unbind())
}

/// Load the model at `path`, as `TrainValidationSplitModelReader.load`: of its best model and
/// metrics, and of its sub-models where they were saved.
fn load_train_validation_split_model(
    py: Python<'_>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
) -> PyResult<Py<PyAny>> {
    let metadata = load_metadata_dict(py, session, path)?;
    let (estimator, evaluator, param_maps) = load_shared(py, spark, session, path, &metadata)?;
    let best_model = load_params_instance(py, spark, session, &join_path(path, "bestModel"))?;
    let validation_metrics = metadata.get_item("validationMetrics")?;
    let persist = metadata.contains("persistSubModels")?
        && metadata.get_item("persistSubModels")?.is_truthy()?;
    let sub_models = if persist {
        let models = PyList::new(py, (0..param_maps.len()).map(|_| py.None()))?;
        for param_index in 0..param_maps.len() {
            let model_path = join_path(&join_path(path, "subModels"), &param_index.to_string());
            models.set_item(
                param_index,
                load_params_instance(py, spark, session, &model_path)?,
            )?;
        }
        models.into_any().unbind()
    } else {
        py.None()
    };
    let model = PyTrainValidationSplitModel::of(
        py,
        best_model.unbind(),
        Some(&validation_metrics),
        sub_models,
    )?;
    reset_uid(&model, &metadata.get_item("uid")?)?;
    set_shared(&model, &estimator, &param_maps, &evaluator)?;
    get_and_set_params(&model, &metadata, &["estimatorParamMaps"])?;
    Ok(model.into_any().unbind())
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::ml::object::register_class::<PyTrainValidationSplit>(m)?;
    crate::ml::object::register_class::<PyTrainValidationSplitModel>(m)
}
