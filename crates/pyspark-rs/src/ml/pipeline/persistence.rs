// SPDX-License-Identifier: Apache-2.0
//! Save and load Python pipelines and their stages in the PySpark pipeline format.
use super::*;
use crate::ml::persistence::{
    load_metadata_dict, load_params_instance, metadata_class, metadata_str, writable,
};
use spark_connect::ml::{join_path, json_object, save_metadata, stage_path, Metadata};
use spark_connect::SparkSession;

/// The class of the metadata of a Pipeline, PySpark's, of which PySpark loads what this saves.
const PIPELINE_CLASS: &str = "pyspark.ml.pipeline.Pipeline";
/// The class of the metadata of a PipelineModel (see [`PIPELINE_CLASS`]).
const PIPELINE_MODEL_CLASS: &str = "pyspark.ml.pipeline.PipelineModel";

/// Save the pipeline `instance`, as `PipelineWriter.saveImpl`: of its stages.
pub(super) fn save_pipeline(
    instance: &Bound<'_, PyAny>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
    _options: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let stages = instance.call_method0("getStages")?;
    let class = metadata_class::<PyPipeline>(instance, PIPELINE_CLASS)?;
    save_with_stages(instance, &class, &stages, spark, session, path)
}

/// Save the model `instance`, as `PipelineModelWriter.saveImpl`: of its stages.
pub(super) fn save_pipeline_model(
    instance: &Bound<'_, PyAny>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
    _options: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let stages = instance.getattr("stages")?;
    let class = metadata_class::<PyPipelineModel>(instance, PIPELINE_MODEL_CLASS)?;
    save_with_stages(instance, &class, &stages, spark, session, path)
}

/// Save `instance` of the class `class` and its stages `stages` to `path`, as
/// `PipelineSharedReadWrite.validateStages` and `saveImpl`: the metadata of the uids of the stages
/// (`stageUids`, of the language "Python") and of the defaults of `_defaultParamMap` (of the Params
/// of a Python subclass, which a Pipeline of PySpark's has none of), and each stage, of its own
/// writer and the session `spark`, at `stages/<index>_<uid>` (of `len(stages)`). As PySpark's, each
/// of the three iterates the stages: the check of `validateStages` consumes stages of a one-shot
/// iterator (a generator), so that the metadata has no uids and no stage is written.
fn save_with_stages(
    instance: &Bound<'_, PyAny>,
    class: &str,
    stages: &Bound<'_, PyAny>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
) -> PyResult<()> {
    let py = instance.py();
    for stage in stages.try_iter()? {
        let stage = stage?;
        // As `validateStages`.
        if !writable(&stage)? {
            return Err(PyValueError::new_err((
                "Pipeline write will fail on this pipeline because stage %s of type %s is not \
                 MLWritable",
                stage.getattr("uid")?.unbind(),
                stage.get_type().unbind(),
            )));
        }
    }
    let uids = stages
        .try_iter()?
        .map(|stage| stage?.getattr("uid")?.extract::<String>())
        .collect::<PyResult<Vec<_>>>()?;
    let uid: String = instance.getattr("uid")?.extract()?;
    // As PySpark's `{"stageUids": stageUids, "language": "Python"}`, of its order.
    let param_map = json_object(&[
        ("stageUids", serde_json::json!(uids).to_string()),
        ("language", serde_json::json!("Python").to_string()),
    ]);
    let default_map = default_params_json(instance)?;
    // Of strings.
    crate::interrupt::interruptible_without_parts(py, session, || {
        let version = session.version()?;
        let metadata = Metadata::new(class, &uid, &version, param_map, default_map);
        save_metadata(session, path, &metadata.to_json()).map_err(Box::new)
    })?;
    let stages_dir = join_path(path, "stages");
    for (index, stage) in stages.try_iter()?.enumerate() {
        let stage = stage?;
        let stage_uid: String = stage.getattr("uid")?.extract()?;
        let stage_path = stage_path(&stage_uid, index, stages.len()?, &stages_dir);
        stage
            .call_method0("write")?
            .call_method1("session", (spark,))?
            .call_method1("save", (stage_path,))?;
    }
    Ok(())
}

/// The `defaultParamMap` of the metadata of `instance`, as `DefaultParamsWriter` writes it of
/// `_defaultParamMap` (`json.dumps` of the defaults by the names of their Params): of an object of
/// PySpark's maps, the defaults of the Params of a Python subclass (`_setDefault(myParam=3)`), and
/// else none, as of PySpark's Pipeline, which has none.
fn default_params_json(instance: &Bound<'_, PyAny>) -> PyResult<String> {
    let py = instance.py();
    let has_maps = instance
        .getattr(pyo3::intern!(py, "__dict__"))
        .and_then(|attributes| attributes.contains("_defaultParamMap"))
        .unwrap_or(false);
    let defaults = PyDict::new(py);
    if has_maps {
        let map = instance.getattr(pyo3::intern!(py, "_defaultParamMap"))?;
        for (param, value) in map.cast_into::<PyDict>()?.iter() {
            defaults.set_item(param.getattr(pyo3::intern!(py, "name"))?, value)?;
        }
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("separators", (",", ":"))?;
    py.import("json")?
        .getattr("dumps")?
        .call((defaults,), Some(&kwargs))?
        .extract()
}

/// Load the pipeline at `path`, as `PipelineReader.load`: `Pipeline(stages=stages)._resetUid(uid)`.
pub(super) fn load_pipeline(
    py: Python<'_>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
) -> PyResult<Py<PyAny>> {
    let (uid, stages) = load_with_stages(py, spark, session, path)?;
    let pipeline = PyPipeline {
        uid,
        stages: Some(stages.into_any().unbind()),
    };
    Ok(crate::ml::object::new_py(py, pipeline)?.into_any())
}

/// Load the model at `path`, as `PipelineModelReader.load`:
/// `PipelineModel(stages=stages)._resetUid(uid)`.
pub(super) fn load_pipeline_model(
    py: Python<'_>,
    spark: &Bound<'_, PyAny>,
    session: &SparkSession,
    path: &str,
) -> PyResult<Py<PyAny>> {
    let (uid, stages) = load_with_stages(py, spark, session, path)?;
    let model = PyPipelineModel::of_stages(stages.as_any())?;
    params_api::assign_uid(&model, &uid)?;
    Ok(model.into_any().unbind())
}

/// The uid and the stages of the object saved at `path`, as `DefaultParamsReader.loadMetadata`
/// and `PipelineSharedReadWrite.load` read them: each stage of `stageUids`, by
/// [`load_params_instance`].
fn load_with_stages<'py>(
    py: Python<'py>,
    spark: &Bound<'py, PyAny>,
    session: &SparkSession,
    path: &str,
) -> PyResult<(String, Bound<'py, PyList>)> {
    let metadata = load_metadata_dict(py, session, path)?;
    let stage_uids = metadata.get_item("paramMap")?.get_item("stageUids")?;
    let stages_dir = join_path(path, "stages");
    let stages = PyList::empty(py);
    for (index, stage_uid) in stage_uids.try_iter()?.enumerate() {
        let stage_uid = metadata_str(&stage_uid?)?;
        let stage_path = stage_path(&stage_uid, index, stage_uids.len()?, &stages_dir);
        stages.append(load_params_instance(py, spark, session, &stage_path)?)?;
    }
    let uid = metadata_str(&metadata.get_item("uid")?)?;
    Ok((uid, stages))
}
