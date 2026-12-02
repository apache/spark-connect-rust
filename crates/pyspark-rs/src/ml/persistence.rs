// SPDX-License-Identifier: Apache-2.0
//! Resolve Python ML classes and load their metadata and nested stages.
use super::*;
use spark_connect::ml::load_metadata_text;
use spark_connect::SparkSession;

/// The class of the metadata of `instance`, a Pipeline, a validator or a OneVsRest (or a model of
/// one), as PySpark's `DefaultParamsWriter` writes it (`instance.__module__ + "." +
/// instance.__class__.__name__`): `class`, PySpark's class of the native class `T`, which PySpark
/// loads, of an object of the native class or of its public class, and the module and the name of
/// the class of an object of a Python subclass of them (`__main__.MyPipeline`), as of a subclass of
/// PySpark's class.
pub(super) fn metadata_class<T: pyo3::PyTypeInfo>(
    instance: &Bound<'_, PyAny>,
    class: &str,
) -> PyResult<String> {
    let py = instance.py();
    let ty = instance.get_type();
    let public = crate::ml::object::public_class::<T>(py);
    if ty.is(py.get_type::<T>()) || public.is_some_and(|public| ty.is(&public)) {
        return Ok(class.to_string());
    }
    instance
        .getattr("__module__")?
        .add(".")?
        .add(instance.getattr("__class__")?.getattr("__name__")?)?
        .extract()
}

/// Whether `obj` writes, as PySpark's `isinstance(obj, MLWritable)`: an `MLWritable` of PySpark's,
/// or an object of a native class (or of a Python subclass of one), which has PySpark's `write`
/// but is no subclass of `MLWritable`, a plain class that no class can be registered with.
pub(super) fn writable(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = obj.py();
    let ml_writable = py.import("pyspark.ml.util")?.getattr("MLWritable")?;
    if obj.is_instance(&ml_writable)? {
        return Ok(true);
    }
    let natives = py.import("pyspark._pyspark")?;
    for class in obj.get_type().getattr("__mro__")?.try_iter()? {
        let class = class?;
        let name = class.getattr("__name__")?;
        let native = natives
            .getattr(name.cast::<pyo3::types::PyString>()?)
            .is_ok_and(|native| native.is(&class));
        if native {
            return obj.hasattr("write");
        }
    }
    Ok(false)
}

/// The metadata at `<path>/metadata`, as `DefaultParamsReader.loadMetadata` and `_parseMetaData`
/// read it: `json.loads` of its text, a dict of Python's values (of the floats NaN and Infinity and
/// the ints of any size that Python writes), whose `class` it reads (a KeyError if it has none).
pub(super) fn load_metadata_dict<'py>(
    py: Python<'py>,
    session: &SparkSession,
    path: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let text = crate::interrupt::interruptible_without_parts(py, session, || {
        load_metadata_text(session, path).map_err(Box::new)
    })?;
    let metadata = py.import("json")?.call_method1("loads", (text,))?;
    metadata.get_item("class")?;
    Ok(metadata)
}

/// The string `value` of a metadata, of which Python makes a path or a uid; a TypeError of
/// Python's `+` of a string when it is none.
pub(super) fn metadata_str(value: &Bound<'_, PyAny>) -> PyResult<String> {
    value.extract::<String>().map_err(|_| {
        let name = value
            .get_type()
            .name()
            .map(|name| name.to_string())
            .unwrap_or_default();
        PyTypeError::new_err(format!("can only concatenate str (not \"{name}\") to str"))
    })
}

/// The object saved at `path`, as `DefaultParamsReader.loadParamsInstance`: of the class of its
/// metadata (a Python class of PySpark, or the PySpark class of a JVM class), `load` of `path`.
/// The class is the native one of `pyspark.ml.connect` of the same name where there is one that
/// loads, else PySpark's (or the user's).
pub(super) fn load_params_instance<'py>(
    py: Python<'py>,
    spark: &Bound<'py, PyAny>,
    session: &SparkSession,
    path: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = spark;
    let metadata = load_metadata_dict(py, session, path)?;
    let class = metadata.get_item("class")?;
    // As `isPythonParamsInstance` and the `replace` of a JVM class, of the errors of a class that
    // is no string.
    let python_class: String = if class
        .call_method1("startswith", ("pyspark.ml.",))?
        .is_truthy()?
    {
        class.extract()?
    } else {
        class
            .call_method1("replace", ("org.apache.spark", "pyspark"))?
            .extract()?
    };
    class_of(py, &python_class)?.call_method1("load", (path,))
}

/// The Python class of the fully qualified name `name`, as `DefaultParamsReader.__get_class`, or
/// the native class of `pyspark.ml.connect` of the same module and name, if it loads.
fn class_of<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    // As `__get_class`, a name of no module imports the module "", which raises its ValueError.
    let (module, class) = name.rsplit_once('.').unwrap_or(("", name));
    if let Some(rest) = module.strip_prefix("pyspark.ml.") {
        if !rest.starts_with("connect") {
            let native = py
                .import(format!("pyspark.ml.connect.{rest}").as_str())
                .and_then(|module| module.getattr(class));
            if let Ok(native) = native {
                if native.hasattr("load")? {
                    return Ok(native);
                }
            }
        }
    }
    py.import(module)?.getattr(class)
}
