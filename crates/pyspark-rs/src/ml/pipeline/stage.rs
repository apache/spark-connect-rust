// SPDX-License-Identifier: Apache-2.0
//! Copy and fit the Python stages of a pipeline, including user-defined stages.
use super::*;

/// `[stage.copy(extra) for stage in stages]`.
pub(super) fn copied_stages<'py>(
    stages: &Bound<'py, PyAny>,
    extra: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let copies = PyList::empty(stages.py());
    for stage in stages.try_iter()? {
        copies.append(stage?.call_method1("copy", (extra,))?)?;
    }
    Ok(copies)
}

/// The fit of the pipeline `slf` of `dataset`, as `Pipeline._fit`: up to its last estimator, a
/// transformer transforms and an estimator fits (and its model transforms, but of the last), and
/// the stages after it are kept as they are, in a new PipelineModel.
pub(super) fn pipeline_fit(
    slf: &Bound<'_, PyPipeline>,
    dataset: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let py = slf.py();
    // The native classes are PySpark's estimators and transformers of the import of their package.
    py.import("pyspark.ml.connect")?;
    let base = py.import("pyspark.ml.base")?;
    let estimator = base.getattr("Estimator")?;
    let transformer = base.getattr("Transformer")?;
    // As `Pipeline._fit`, which iterates the stages three times: to check their types, to find the
    // last estimator, and to fit them. So the stages of an iterator, such as a generator, which the
    // first consumes, give PySpark's PipelineModel of no stages.
    let stages = slf.call_method0("getStages")?;
    for stage in stages.try_iter()? {
        let stage = stage?;
        if !(stage.is_instance(&estimator)? || stage.is_instance(&transformer)?) {
            return Err(PyTypeError::new_err(format!(
                "Cannot recognize a pipeline stage of type {}.",
                stage.get_type().str()?
            )));
        }
    }
    let mut last_estimator = None;
    for (i, stage) in stages.try_iter()?.enumerate() {
        if stage?.is_instance(&estimator)? {
            last_estimator = Some(i);
        }
    }
    let mut dataset = dataset.clone();
    let transformers = PyList::empty(py);
    for (i, stage) in stages.try_iter()?.enumerate() {
        let stage = stage?;
        match last_estimator {
            Some(last) if i <= last => {
                if stage.is_instance(&transformer)? {
                    transformers.append(&stage)?;
                    dataset = stage.call_method1("transform", (&dataset,))?;
                } else {
                    let model = stage.call_method1("fit", (&dataset,))?;
                    transformers.append(&model)?;
                    if i < last {
                        dataset = model.call_method1("transform", (&dataset,))?;
                    }
                }
            }
            _ => transformers.append(stage)?,
        }
    }
    Ok(PyPipelineModel::of_stages(transformers.as_any())?
        .into_any()
        .unbind())
}
