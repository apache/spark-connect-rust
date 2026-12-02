// SPDX-License-Identifier: Apache-2.0
//! Read and write the stages and parameter maps shared by both validators.
use super::*;

/// The params that a validator writes apart from the others of its metadata.
const SKIP_PARAMS: &[&str] = &["estimator", "evaluator", "estimatorParamMaps"];

/// The map of the uids of the nested stages of `estimator` to them, as
/// `MetaAlgorithmReadWrite.getUidMap`.
fn uid_map<'py>(estimator: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    estimator
        .py()
        .import("pyspark.ml.util")?
        .getattr("MetaAlgorithmReadWrite")?
        .call_method1("getUidMap", (estimator,))
}

/// Check that the validator `instance` saves, as `_ValidatorSharedReadWrite.validateParams`: its
/// evaluator, its estimator and the estimator's nested stages write (see [`writable`]), and each
/// param of its param maps is a param of one of them.
pub(super) fn validate_params(instance: &Bound<'_, PyAny>) -> PyResult<()> {
    let estimator = instance.call_method0("getEstimator")?;
    let evaluator = instance.call_method0("getEvaluator")?;
    let uids = uid_map(&estimator)?;
    let mut elems = vec![evaluator];
    for stage in uids.call_method0("values")?.try_iter()? {
        elems.push(stage?);
    }
    for elem in elems {
        if !writable(&elem)? {
            return Err(PyValueError::new_err(format!(
                "Validator write will fail because it contains {} which is not writable.",
                elem.getattr("uid")?.str()?
            )));
        }
    }
    for param_map in instance.call_method0("getEstimatorParamMaps")?.try_iter()? {
        for param in param_map?.try_iter()? {
            let param = param?;
            if !uids.contains(param.getattr("parent")?)? {
                return Err(PyValueError::new_err(format!(
                    "Validator save requires all Params in estimatorParamMaps to apply to its \
                     Estimator, An extraneous Param was found: {}",
                    param.repr()?
                )));
            }
        }
    }
    Ok(())
}

/// `json.dumps(value, separators=(",", ":"))`, as `DefaultParamsWriter` writes the metadata.
fn compact_json(value: &Bound<'_, PyAny>) -> PyResult<String> {
    let py = value.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("separators", (",", ":"))?;
    py.import("json")?
        .getattr("dumps")?
        .call((value,), Some(&kwargs))?
        .extract()
}

/// The params of `slf` that its metadata writes, as `DefaultParamsWriter.extractJsonParams`
/// (`extractParamMap()` of the params not in `skip`): of each default in the order of
/// `_defaultParamMap`, its set value or the default, and then each set param without a default, in
/// the order of `_paramMap`. Of an object of PySpark's maps (of its public class), they are those
/// of its `extractParamMap()`, of the Params of a Python subclass too (`myParam`), as PySpark's
/// writer writes them.
fn json_params<'py, T: Validator>(
    slf: &Bound<'py, T>,
    skip: &[&str],
) -> PyResult<Bound<'py, PyDict>> {
    let py = slf.py();
    if let Some(map) = python_params(slf.as_any(), "extractParamMap")? {
        for name in skip {
            if map.contains(*name)? {
                map.del_item(*name)?;
            }
        }
        return Ok(map);
    }
    let this = slf.try_borrow()?;
    let values = this.values();
    let defaults = values.default_names(T::DEFAULTS);
    drop(this);
    let params = PyDict::new(py);
    for name in &defaults {
        let value = match slf.try_borrow()?.values().get(py, name) {
            Some(value) => Some(value),
            None => params_api::default_of(slf, name)?,
        };
        if let Some(value) = value {
            params.set_item(*name, value)?;
        }
    }
    let set = slf
        .try_borrow()?
        .values()
        .set
        .iter()
        .map(|(name, value)| (*name, value.clone_ref(py)))
        .collect::<Vec<_>>();
    for (name, value) in set {
        if !defaults.contains(&name) {
            params.set_item(name, value)?;
        }
    }
    for name in skip {
        if params.contains(*name)? {
            params.del_item(*name)?;
        }
    }
    Ok(params)
}

/// The params of the map of PySpark's of `obj` that `name` gives (`extractParamMap()`, or the
/// attribute `_defaultParamMap`), by the names of their Params, in its order; None of an object of
/// no maps of PySpark's (of a native class of no public class).
fn python_params<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
    let py = obj.py();
    let has_maps = obj
        .getattr(pyo3::intern!(py, "__dict__"))
        .and_then(|attributes| attributes.contains("_defaultParamMap"))
        .unwrap_or(false);
    if !has_maps {
        return Ok(None);
    }
    let map = if name == "extractParamMap" {
        obj.call_method0(name)?
    } else {
        obj.getattr(name)?
    };
    let params = PyDict::new(py);
    for (param, value) in map.cast_into::<PyDict>()?.iter() {
        params.set_item(param.getattr(pyo3::intern!(py, "name"))?, value)?;
    }
    Ok(Some(params))
}

/// The defaults of `slf`, as `_defaultParamMap`, in its order: of an object of PySpark's maps,
/// those of its `_defaultParamMap`, of the Params of a Python subclass too.
fn default_params<'py, T: Validator>(slf: &Bound<'py, T>) -> PyResult<Bound<'py, PyDict>> {
    let py = slf.py();
    if let Some(defaults) = python_params(slf.as_any(), "_defaultParamMap")? {
        return Ok(defaults);
    }
    let names = slf.try_borrow()?.values().default_names(T::DEFAULTS);
    let defaults = PyDict::new(py);
    for name in names {
        if let Some(value) = params_api::default_of(slf, name)? {
            defaults.set_item(name, value)?;
        }
    }
    Ok(defaults)
}

/// Save the validator `instance` to `path`, as `_ValidatorSharedReadWrite.saveImpl`: each param
/// value of its param maps that is a stage (an estimator that is not a meta-estimator, a
/// transformer or an evaluator) saved by its own writer at `epm_<name><n>`, else as its JSON; the
/// metadata of its params and of `extra`; then its evaluator and its estimator.
pub(super) fn save_impl<T: Validator>(
    instance: &Bound<'_, T>,
    session: &SparkSession,
    path: &str,
    extra: Vec<(&str, Bound<'_, PyAny>)>,
) -> PyResult<()> {
    let py = instance.py();
    let util = py.import("pyspark.ml.util")?;
    let meta_algorithm = util.getattr("MetaAlgorithmReadWrite")?;
    let ml_writable = util.getattr("MLWritable")?;
    let base = py.import("pyspark.ml.base")?;
    let estimator_class = base.getattr("Estimator")?;
    let transformer_class = base.getattr("Transformer")?;
    let evaluator_class = py.import("pyspark.ml.evaluation")?.getattr("Evaluator")?;
    let dumps = py.import("json")?.getattr("dumps")?;
    let mut num_params_not_json = 0;
    let json_param_maps = PyList::empty(py);
    for param_map in instance
        .as_any()
        .call_method0("getEstimatorParamMaps")?
        .try_iter()?
    {
        let json_param_map = PyList::empty(py);
        for item in param_map?.call_method0("items")?.try_iter()? {
            let item = item?;
            let (param, value) = (item.get_item(0)?, item.get_item(1)?);
            let json_param = PyDict::new(py);
            json_param.set_item("parent", param.getattr("parent")?)?;
            json_param.set_item("name", param.getattr("name")?)?;
            let stage = (value.is_instance(&estimator_class)?
                && !meta_algorithm
                    .call_method1("isMetaEstimator", (&value,))?
                    .is_truthy()?)
                || value.is_instance(&transformer_class)?
                || value.is_instance(&evaluator_class)?;
            if stage {
                let relative_path =
                    format!("epm_{}{num_params_not_json}", param.getattr("name")?.str()?);
                let param_path = join_path(path, &relative_path);
                num_params_not_json += 1;
                value.call_method1("save", (param_path,))?;
                json_param.set_item("value", relative_path)?;
                json_param.set_item("isJson", false)?;
            } else if value.is_instance(&ml_writable)? {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "ValidatorSharedReadWrite.saveImpl does not handle parameters of type: \
                     MLWritable that are not Estimator/Evaluator/Transformer, and if parameter is \
                     estimator, it cannot be meta estimator such as Validator or OneVsRest",
                ));
            } else {
                json_param.set_item("value", dumps.call1((&value,))?)?;
                json_param.set_item("isJson", true)?;
            }
            json_param_map.append(json_param)?;
        }
        json_param_maps.append(json_param_map)?;
    }
    let params = json_params(instance, SKIP_PARAMS)?;
    params.set_item("estimatorParamMaps", json_param_maps)?;
    let param_map = compact_json(params.as_any())?;
    let default_param_map = compact_json(default_params(instance)?.as_any())?;
    let extra = extra
        .iter()
        .map(|(key, value)| Ok((key.to_string(), compact_json(value)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let uid: String = instance.as_any().getattr("uid")?.extract()?;
    let class = metadata_class::<T>(instance.as_any(), T::METADATA_CLASS)?;
    // Of strings.
    crate::interrupt::interruptible_without_parts(py, session, || {
        let version = session.version()?;
        let mut metadata = Metadata::new(&class, &uid, &version, param_map, default_param_map);
        metadata.extra = extra;
        save_metadata(session, path, &metadata.to_json()).map_err(Box::new)
    })?;
    instance
        .as_any()
        .call_method0("getEvaluator")?
        .call_method1("save", (join_path(path, "evaluator"),))?;
    instance
        .as_any()
        .call_method0("getEstimator")?
        .call_method1("save", (join_path(path, "estimator"),))?;
    Ok(())
}

/// Whether a model's writer saves the sub-models, as
/// `getValidatorModelWriterPersistSubModelsParam` reads the writer's `optionMap`, `options`: of
/// its option `persistsubmodels`, if `in` it, of the `lower()` of its value ("true" or "false"),
/// else of whether the model has sub-models.
pub(super) fn persist_sub_models(
    instance: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    if !options.contains("persistsubmodels")? {
        return Ok(!instance.getattr("subModels")?.is_none());
    }
    let value = options
        .get_item("persistsubmodels")?
        .call_method0("lower")?;
    if value.eq("true")? {
        return Ok(true);
    }
    if value.eq("false")? {
        return Ok(false);
    }
    Err(PyValueError::new_err(format!(
        "persistSubModels option value {} is invalid, the possible values are True, 'True' or \
         False, 'False'",
        value.str()?
    )))
}

/// `model.write().session(spark).save(path)`.
pub(super) fn save_model_at(
    model: &Bound<'_, PyAny>,
    spark: &Bound<'_, PyAny>,
    path: String,
) -> PyResult<()> {
    model
        .call_method0("write")?
        .call_method1("session", (spark,))?
        .call_method1("save", (path,))?;
    Ok(())
}

/// The estimator, the evaluator and the param maps of the validator saved at `path` of the
/// metadata `metadata`, as `_ValidatorSharedReadWrite.load`: each param of a param map is the
/// param of the name of its stage (of the uid of `parent`), of the value of its JSON, or of the
/// stage saved at its path. A metadata of PySpark's JVM writer has the JSON of each field.
pub(super) fn load_shared<'py>(
    py: Python<'py>,
    spark: &Bound<'py, PyAny>,
    session: &SparkSession,
    path: &str,
    metadata: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyList>)> {
    let evaluator = load_params_instance(py, spark, session, &join_path(path, "evaluator"))?;
    let estimator = load_params_instance(py, spark, session, &join_path(path, "estimator"))?;
    let uids = uid_map(&estimator)?;
    uids.set_item(evaluator.getattr("uid")?, &evaluator)?;
    let json_param_maps = metadata
        .get_item("paramMap")?
        .get_item("estimatorParamMaps")?;
    let python_writer = metadata
        .get_item("class")?
        .call_method1("startswith", ("pyspark.ml.",))?
        .is_truthy()?;
    let loads = py.import("json")?.getattr("loads")?;
    let param_maps = PyList::empty(py);
    for json_param_map in json_param_maps.try_iter()? {
        let param_map = PyDict::new(py);
        for json_param in json_param_map?.try_iter()? {
            let json_param = json_param?;
            let stage = uids.get_item(json_param.get_item("parent")?)?;
            let param = stage.getattr(
                json_param
                    .get_item("name")?
                    .cast_into::<pyo3::types::PyString>()?,
            )?;
            let field = |key: &str| -> PyResult<Bound<'py, PyAny>> {
                let value = json_param.get_item(key)?;
                if python_writer {
                    Ok(value)
                } else {
                    loads.call1((value,))
                }
            };
            let is_json = !json_param.contains("isJson")? || field("isJson")?.is_truthy()?;
            let value = if is_json {
                loads.call1((json_param.get_item("value")?,))?
            } else {
                let relative_path = metadata_str(&field("value")?)?;
                load_params_instance(py, spark, session, &join_path(path, &relative_path))?
            };
            param_map.set_item(param, value)?;
        }
        param_maps.append(param_map)?;
    }
    Ok((estimator, evaluator, param_maps))
}

/// `VersionUtils.majorMinorVersion` of the version of a metadata.
fn major_minor_version(version: &Bound<'_, PyAny>) -> PyResult<(i64, i64)> {
    version
        .py()
        .import("pyspark.util")?
        .getattr("VersionUtils")?
        .call_method1("majorMinorVersion", (version,))?
        .extract()
}

/// Set the params of the metadata `metadata` in `instance`, as `DefaultParamsReader.getAndSetParams`
/// (of the params not in `skip`), and its defaults, of the converters of the params, as
/// `_setDefault` of a metadata of Spark 2.4 or later, which has them.
pub(super) fn get_and_set_params<T: Validator>(
    instance: &Bound<'_, T>,
    metadata: &Bound<'_, PyAny>,
    skip: &[&str],
) -> PyResult<()> {
    let py = instance.py();
    let param_map = metadata.get_item("paramMap")?;
    for name in param_map.try_iter()? {
        let name = name?;
        let param = instance.as_any().call_method1("getParam", (&name,))?;
        let key: String = name.extract()?;
        if !skip.contains(&key.as_str()) {
            instance
                .as_any()
                .call_method1("set", (&param, param_map.get_item(&name)?))?;
        }
    }
    let (major, minor) = major_minor_version(&metadata.get_item("sparkVersion")?)?;
    if major > 2 || (major == 2 && minor >= 4) {
        if !metadata.contains("defaultParamMap")? {
            return Err(pyo3::exceptions::PyAssertionError::new_err(
                "Error loading metadata: Expected `defaultParamMap` section not found",
            ));
        }
        let defaults = metadata.get_item("defaultParamMap")?;
        for name in defaults.try_iter()? {
            let name = name?;
            // `getParam` first, which raises of a param that the class does not have, then
            // PySpark's `_setDefault`, of the param's converter and its TypeError, in PySpark's
            // `_defaultParamMap` of the object.
            instance.as_any().call_method1("getParam", (&name,))?;
            let value = PyDict::new(py);
            value.set_item(&name, defaults.get_item(&name)?)?;
            instance
                .as_any()
                .call_method("_setDefault", (), Some(&value))?;
        }
    }
    Ok(())
}

/// `instance._resetUid(uid)` of a loaded validator: of `str(uid)`, an attribute of the object, as
/// its `self.uid = newUid` sets it (see `params_api::assign_uid`), with its maps in the order of
/// the names of the params.
pub(super) fn reset_uid<T: Validator>(
    instance: &Bound<'_, T>,
    uid: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let uid = uid.str()?.to_string();
    params_api::assign_uid(instance, &uid)?;
    instance.try_borrow_mut()?.values_mut().sort();
    Ok(())
}

/// The estimator, evaluator and param maps of a loaded validator, set in `instance` as its
/// constructor of them sets them (`estimator=..., estimatorParamMaps=..., evaluator=...`).
pub(super) fn set_shared<T: Validator>(
    instance: &Bound<'_, T>,
    estimator: &Bound<'_, PyAny>,
    param_maps: &Bound<'_, PyList>,
    evaluator: &Bound<'_, PyAny>,
) -> PyResult<()> {
    params_api::set_by_name(instance, "estimator", estimator)?;
    params_api::set_by_name(instance, "estimatorParamMaps", param_maps.as_any())?;
    params_api::set_by_name(instance, "evaluator", evaluator)?;
    Ok(())
}
