// SPDX-License-Identifier: Apache-2.0
//! Split, cache and evaluate datasets for Python estimators.
use super::*;

/// The DataFrame of `dataset`, of which a validator's split reads `select`: an object without it
/// raises its AttributeError, as the split of PySpark does (of a pandas DataFrame).
pub(super) fn split_dataframe(dataset: &Bound<'_, PyAny>) -> PyResult<DataFrame> {
    if let Ok(df) = dataset.cast::<PyDataFrame>() {
        return Ok(crate::dataframe::Frame::of(df)?.dataframe.clone());
    }
    dataset.getattr("select")?;
    Err(PyTypeError::new_err(format!(
        "a validator splits a Spark DataFrame, not '{}'",
        dataset.get_type().name()?
    )))
}

/// The seed of a split, `F.rand(seed)`: the int of the param, or a random seed of None. PySpark's
/// `F.rand` sends the seed as a literal, so an int beyond a long (which the param takes) raises the
/// `VALUE_NOT_BETWEEN` of its literal at the fit, before any request.
pub(super) fn split_seed<T: Validator>(slf: &Bound<'_, T>) -> PyResult<Option<i64>> {
    let obj = slf.as_any();
    let seed = obj.call_method1("getOrDefault", (obj.getattr("seed")?,))?;
    if seed.is_none() {
        return Ok(None);
    }
    match seed.extract::<i64>() {
        Ok(seed) => Ok(Some(seed)),
        Err(_) if seed.is_instance_of::<pyo3::types::PyInt>() => {
            Err(crate::functions::value_not_between(slf.py()))
        }
        Err(error) => Err(error),
    }
}

/// The Python DataFrame of `df`.
pub(super) fn py_dataframe<'py>(py: Python<'py>, df: DataFrame) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyDataFrame::new(df).into_pyobject(py)?.into_any())
}

/// The result of a split of the core, whose errors of values (an empty fold) are PySpark's
/// ValueErrors.
pub(super) fn split_result<T>(result: Result<T, Box<SparkError>>) -> PyResult<T> {
    result.or_else(|error| {
        if error.kind == SparkErrorKind::ValueError && error.error_class.is_empty() {
            Err(PyValueError::new_err(error.message.clone()))
        } else {
            Err(error).to_pyerr()
        }
    })
}

/// Run `body` of `train` and `validation` cached, as `with _cache_spark_dataset(train) as train,
/// _cache_spark_dataset(validation) as validation:`.
pub(super) fn with_cached<'py, R>(
    train: &Bound<'py, PyAny>,
    validation: &Bound<'py, PyAny>,
    body: impl FnOnce(&Bound<'py, PyAny>, &Bound<'py, PyAny>) -> PyResult<R>,
) -> PyResult<R> {
    let cache = train
        .py()
        .import("pyspark.ml.util")?
        .getattr("_cache_spark_dataset")?;
    let train_cm = cache.call1((train,))?;
    let train = train_cm.call_method0("__enter__")?;
    let result = (|| {
        let validation_cm = cache.call1((validation,))?;
        let validation = validation_cm.call_method0("__enter__")?;
        let result = body(&train, &validation);
        exit_context(&validation_cm, result)
    })();
    exit_context(&train_cm, result)
}

/// PySpark's pool of the fits of a validator, `ThreadPool(processes=min(parallelism,
/// numModels))`. Closed after the fit (PySpark leaves it open), its threads end when their tasks
/// do.
pub(super) fn thread_pool<'py>(
    slf: &Bound<'py, PyAny>,
    num_models: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let py = slf.py();
    let parallelism = slf.call_method0("getParallelism")?;
    let processes = py
        .import("builtins")?
        .getattr("min")?
        .call1((parallelism, num_models))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("processes", processes)?;
    py.import("multiprocessing.pool")?
        .getattr("ThreadPool")?
        .call((), Some(&kwargs))
}

/// The fits of `est` of each param map of `epm` on `train`, each evaluated by `eva` on
/// `validation`, in the threads of `pool`, as `_parallelFitTasks` and the `imap_unordered` of the
/// validators: `on_result(index, metric, sub_model)` of each, in the order in which they end.
#[allow(clippy::too_many_arguments)]
pub(super) fn parallel_fits<'py>(
    pool: &Bound<'py, PyAny>,
    dataset: &Bound<'py, PyAny>,
    est: &Bound<'py, PyAny>,
    train: &Bound<'py, PyAny>,
    eva: &Bound<'py, PyAny>,
    validation: &Bound<'py, PyAny>,
    epm: &Bound<'py, PyAny>,
    collect: &Bound<'py, PyAny>,
    mut on_result: impl FnMut(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>) -> PyResult<()>,
) -> PyResult<()> {
    let py = pool.py();
    let tasks = py
        .import("pyspark.ml.tuning")?
        .getattr("_parallelFitTasks")?
        .call1((est, train, eva, validation, epm, collect))?;
    let target = py
        .import("pyspark.util")?
        .getattr("inheritable_thread_target")?
        .call1((dataset.getattr("sparkSession")?,))?;
    let tasks = py
        .import("builtins")?
        .getattr("map")?
        .call1((target, tasks))?;
    // `lambda f: f()`.
    let call = py
        .import("operator")?
        .getattr("methodcaller")?
        .call1(("__call__",))?;
    for item in pool
        .call_method1("imap_unordered", (call, tasks))?
        .try_iter()?
    {
        let item = item?;
        on_result(item.get_item(0)?, item.get_item(1)?, item.get_item(2)?)?;
    }
    Ok(())
}

/// The index of the best metric of `metrics`, as `np.argmax(metrics)` of an evaluator whose larger
/// metrics are better, else `np.argmin(metrics)`.
pub(super) fn best_index<'py>(
    eva: &Bound<'py, PyAny>,
    metrics: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = eva.py().import("numpy")?;
    if eva.call_method0("isLargerBetter")?.is_truthy()? {
        np.call_method1("argmax", (metrics,))
    } else {
        np.call_method1("argmin", (metrics,))
    }
}
