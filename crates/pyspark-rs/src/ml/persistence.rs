// SPDX-License-Identifier: Apache-2.0
//! Python ML readers and writers, class resolution, and loading metadata and nested stages.
use super::object::{
    fetch_arg_of, new_object, new_py, public_class, register_class, session_of, NativeClass,
};
use super::*;
use pyo3::types::PyString;
use spark_connect::ml::{load_metadata_text, MlOperator, MlRef, OperatorType};
use spark_connect::SparkSession;
use std::collections::HashMap;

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
    let public = public_class::<T>(py);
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

/// What a writer saves: an operator that is not fitted (an estimator, a transformer or an
/// evaluator), of its params, a fitted model's object, of its params, or an object of PySpark's
/// Python format, the `_instance` of the writer.
pub(super) enum WriteTarget {
    Operator(MlOperator, Params),
    Object(MlRef, Params),
    /// An object of PySpark's Python format (a Pipeline, a validator), which its `PythonSave`
    /// saves.
    Python(PythonSave),
}

/// The save of an object `instance` of PySpark's Python format to `path`, of the Python session
/// `spark` and its client `session`, and of the writer's `optionMap`, as its `MLWriter.saveImpl`
/// (the writer of a validator's model reads its `persistSubModels` of it).
pub(super) type PythonSave = for<'py> fn(
    &Bound<'py, PyAny>,
    &Bound<'py, PyAny>,
    &SparkSession,
    &str,
    &Bound<'py, PyAny>,
) -> PyResult<()>;

/// The load of an object of PySpark's Python format from `path`, of the Python session `spark` and
/// its client `session`, as its `MLReader.load`.
pub(super) type PythonLoad =
    for<'py> fn(Python<'py>, &Bound<'py, PyAny>, &SparkSession, &str) -> PyResult<Py<PyAny>>;

// PySpark's `RemoteMLWriter` over Spark Connect, a plain Python class, whose state is the
// attributes of its `__init__(instance)`, in the object's attributes: `_sparkSession` (of
// `BaseReadWrite.__init__`), `shouldOverwrite` and `optionMap` (of `MLWriter.__init__`), and
// `_instance`. PySpark's own `session`, `sparkSession`, `overwrite` and `option`, which its public
// class takes, read and set them, and `save` reads them at the save, as PySpark's does; so a writer
// constructs, copies and pickles as PySpark's plain object. A writer that `write()` makes holds the
// save of its object too, of the object's params as of then, of which the `save` of a writer saves
// its `_instance` (see `save`). Commented, not documented: PyO3 makes a doc comment the class's
// docstring, where PySpark's class has none.
#[pyclass(
    subclass,
    weakref,
    dict,
    name = "RemoteMLWriter",
    module = "pyspark.ml.connect.readwrite"
)]
pub struct PyMLWriter {
    // What the save of the writer's object saves, of its params as of the writer's making; None of
    // a writer of the constructor, a copy or a pickle.
    target: Option<WriteTarget>,
    // The error of PySpark's serialization of the params, which the save raises.
    error: Option<PyErr>,
}

impl PyMLWriter {
    pub(super) fn new(target: WriteTarget) -> Self {
        Self {
            target: Some(target),
            error: None,
        }
    }

    pub(super) fn with_error(mut self, error: Option<PyErr>) -> Self {
        self.error = error;
        self
    }

    /// The writer of the object `instance`, as PySpark's `try_remote_write` makes it
    /// (`RemoteMLWriter(instance)`): of the public class, of the attributes of PySpark's
    /// `__init__`, in its order.
    pub(super) fn object_of(self, instance: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let py = instance.py();
        let writer = new_object(py, self)?;
        writer.setattr(pyo3::intern!(py, "_sparkSession"), py.None())?;
        writer.setattr(pyo3::intern!(py, "shouldOverwrite"), false)?;
        writer.setattr(pyo3::intern!(py, "optionMap"), PyDict::new(py))?;
        writer.setattr(pyo3::intern!(py, "_instance"), instance)?;
        Ok(writer.unbind())
    }
}

#[pymethods]
impl PyMLWriter {
    // As `object.__new__` of PySpark's class: the `__init__` of the public class, PySpark's
    // `RemoteMLWriter.__init__(instance)`, takes the arguments (see `reduce::check_plain_new`).
    #[new]
    #[classmethod]
    #[pyo3(signature = (*args, **kwargs), text_signature = None)]
    fn new_plain(
        cls: &Bound<'_, pyo3::types::PyType>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::reduce::check_plain_new(cls, args, kwargs)?;
        Ok(Self {
            target: None,
            error: None,
        })
    }

    // The reduce of a plain object, of its attributes (see `readwrite_reduce`).
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        readwrite_reduce::<Self>(slf.as_any(), "_new_remote_ml_writer")
    }

    // Save to `path`, as `RemoteMLWriter.save` over Spark Connect: of the active session, of its
    // `assert session is not None` first (not the one that `session` sets, which it does not
    // read), and of the writer's `_instance`, `shouldOverwrite` and `optionMap` as of the save, in
    // that order, as it reads them. A native object is saved of its params as of now, of the
    // writer that `write()` of its native class gives (`_native_writer`), as `saveInstance` reads
    // those of the object; another object as PySpark's own `RemoteMLWriter.saveInstance` saves it
    // (`NotImplementedError: Unsupported write for <class 'NoneType'>`). The `Write` of an
    // estimator, a transformer, an evaluator or a model (of the session that holds the model) takes
    // the overwrite and the options as the protobuf fields of PySpark's `Write` take them
    // (`proto_bool`, `proto_options`); a save of PySpark's Python format overwrites of the truth of
    // `shouldOverwrite`, of the ML helper's `handleOverwrite` of the value as it is, as
    // `RemoteMLWriter.handleOverwrite` does, and its writer reads the options as PySpark's does.
    fn save(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = slf.py();
        let session = session_of(py, None)?;
        let instance = slf.getattr(pyo3::intern!(py, "_instance"))?;
        let should_overwrite = slf.getattr(pyo3::intern!(py, "shouldOverwrite"))?;
        let option_map = slf.getattr(pyo3::intern!(py, "optionMap"))?;
        let fresh = py
            .import("pyspark.ml._native_classes")?
            .call_method1("_native_writer", (&instance,))?;
        if fresh.is_none() {
            let spark = active_spark(py)?;
            py.import("pyspark.ml.connect.readwrite")?
                .getattr("RemoteMLWriter")?
                .call_method1(
                    "saveInstance",
                    (&instance, path, spark, &should_overwrite, &option_map),
                )?;
            return Ok(());
        }
        let fresh = fresh.cast_into::<Self>()?;
        let (target, error) = {
            let mut fresh = fresh.try_borrow_mut()?;
            (fresh.target.take(), fresh.error.take())
        };
        if let Some(error) = error {
            return Err(error);
        }
        let target = target.ok_or_else(|| {
            PyTypeError::new_err(format!(
                "{} has no native writer",
                instance
                    .get_type()
                    .name()
                    .map(|n| n.to_string())
                    .unwrap_or_default()
            ))
        })?;
        match target {
            WriteTarget::Object(object, params) => {
                let path = proto_path(path)?;
                let should_overwrite = proto_bool(&should_overwrite)?;
                let options = proto_options(&option_map)?;
                let session = object.session().clone();
                // Of the object and its params.
                crate::interrupt::interruptible_without_parts(py, &session, || {
                    spark_connect::ml::write_object_opt(
                        &object,
                        &params,
                        &path,
                        should_overwrite,
                        &options,
                    )
                    .map_err(Box::new)
                })
            }
            WriteTarget::Operator(operator, params) => {
                let path = proto_path(path)?;
                let should_overwrite = proto_bool(&should_overwrite)?;
                let options = proto_options(&option_map)?;
                crate::interrupt::interruptible_without_parts(py, &session, || {
                    spark_connect::ml::write_operator_opt(
                        &session,
                        &operator,
                        &params,
                        &path,
                        should_overwrite,
                        &options,
                    )
                    .map_err(Box::new)
                })
            }
            WriteTarget::Python(save) => {
                // As `RemoteMLWriter.saveInstance` of a meta-algorithm: the ML helper deletes the
                // path of a true `shouldOverwrite` (`handleOverwrite`, of the path and the value as
                // PySpark's `serialize` sends them), then the Python writer saves of the active
                // session, of the params that `_native_writer` synced.
                let spark = active_spark(py)?;
                if should_overwrite.is_truthy()? {
                    let args = vec![fetch_arg_of(path)?, fetch_arg_of(&should_overwrite)?];
                    // A fetch of the ML helper, of a path and a bool.
                    crate::interrupt::interruptible_without_parts(py, &session, || {
                        spark_connect::ml::fetch(
                            &spark_connect::ml::MlTarget::helper(&session),
                            "handleOverwrite",
                            args,
                        )
                        .map(|_| ())
                        .map_err(Box::new)
                    })?;
                }
                let path = python_path(path)?;
                save(&instance, &spark, &session, &path, &option_map)
            }
        }
    }
}

/// The `should_overwrite` of a `Write` of the Python value `value` (a writer's `shouldOverwrite`),
/// as PySpark's `pb2.MlCommand.Write(should_overwrite=...)` takes it: None as unset (which the
/// server reads as false), and anything else as protobuf's bool field takes it (a bool, or an int,
/// true but of 0), with upb's TypeError of another value (`'str' object cannot be interpreted as
/// an integer`).
fn proto_bool(value: &Bound<'_, PyAny>) -> PyResult<Option<bool>> {
    if value.is_none() {
        return Ok(None);
    }
    crate::pbmsg::bool_value(value).map(Some)
}

/// The `options` of a `Write` of the Python value `options` (a writer's `optionMap`), as PySpark's
/// `pb2.MlCommand.Write(options=...)` takes it: None as none, and else the entries that upb's map
/// takes of its `update` (`MutableMapping.update`, of a mapping, an object of `keys` or pairs; of
/// the items of a tuple as the arguments, as `PyObject_CallMethod` passes a tuple), of keys and
/// values of str or UTF-8 bytes (`proto_string`).
fn proto_options(options: &Bound<'_, PyAny>) -> PyResult<HashMap<String, String>> {
    let py = options.py();
    let mut entries = HashMap::new();
    if options.is_none() {
        return Ok(entries);
    }
    let map = PyDict::new(py);
    let mut args = vec![map.clone().into_any()];
    match options.cast::<PyTuple>() {
        Ok(tuple) => args.extend(tuple.iter()),
        Err(_) => args.push(options.clone()),
    }
    py.import("collections.abc")?
        .getattr("MutableMapping")?
        .getattr("update")?
        .call1(PyTuple::new(py, args)?)?;
    for (key, value) in map.iter() {
        entries.insert(proto_string(&key)?, proto_string(&value)?);
    }
    Ok(entries)
}

/// The reduce of `object`, a writer or a reader of the native class `T`, as `object.__reduce_ex__`
/// gives it of PySpark's plain object, of the state of its attributes (see
/// `reduce::plain_object_state`): `copyreg.__newobj__` of the class of an object of a subclass,
/// which a pickle names by reference; and of an object of the public class of `T` (or of `T`),
/// which no module has by its name (`pyspark.ml.connect.readwrite.RemoteMLWriter` is PySpark's
/// class), the function `new` of the native module, which makes an object of it. So a copy and a
/// pickle of a writer or a reader are of its class and its attributes, at every protocol.
fn readwrite_reduce<'py, T: pyo3::PyTypeInfo>(
    object: &Bound<'py, PyAny>,
    new: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = object.py();
    let cls = object.get_type();
    let own = cls.is(py.get_type::<T>()) || public_class::<T>(py).is_some_and(|p| cls.is(&p));
    if !own {
        return crate::reduce::plain_reduce(object);
    }
    let new = py.import("pyspark._pyspark")?.getattr(new)?;
    let args = PyTuple::empty(py).into_any();
    match crate::reduce::plain_object_state(object)? {
        Some(state) => PyTuple::new(py, [new, args, state]),
        None => PyTuple::new(py, [new, args]),
    }
}

/// A writer of no attributes, of the public class (see [`new_object`]), which `copy` and `pickle`
/// make of the reduce of a writer (see `readwrite_reduce`), as `copyreg.__newobj__` makes one of
/// PySpark's class.
#[pyfunction]
#[pyo3(name = "_new_remote_ml_writer")]
fn new_remote_ml_writer(py: Python<'_>) -> PyResult<Py<PyMLWriter>> {
    new_py(
        py,
        PyMLWriter {
            target: None,
            error: None,
        },
    )
}

/// A reader of no attributes, of the public class, which `copy` and `pickle` make of the reduce of
/// a reader (see [`new_remote_ml_writer`]).
#[pyfunction]
#[pyo3(name = "_new_remote_ml_reader")]
fn new_remote_ml_reader(py: Python<'_>) -> PyResult<Py<PyMLReader>> {
    new_py(py, PyMLReader { kind: None })
}

/// The constructor of a native class of what a `Read` returns: its object (of a model), uid and
/// params.
pub(super) type FromRead =
    for<'py> fn(Python<'py>, spark_connect::ml::ReadResult) -> PyResult<Py<PyAny>>;

// PySpark's `RemoteMLReader` over Spark Connect, a plain Python class, whose state is the
// attributes of its `__init__(clazz)`, in the object's attributes: `_sparkSession` (of
// `BaseReadWrite.__init__`) and `_clazz`. PySpark's own `session` and `sparkSession`, which its
// public class takes, read and set them, and `load` reads `_clazz` at the load, as PySpark's
// does; so a reader constructs, copies and pickles as PySpark's plain object. A reader that
// `read()` makes holds the load of its class too, of which the `load` of a reader loads (see
// `load`). Commented, not documented (see `PyMLWriter`).
#[pyclass(
    subclass,
    weakref,
    dict,
    name = "RemoteMLReader",
    module = "pyspark.ml.connect.readwrite"
)]
pub struct PyMLReader {
    // What the load of the reader's class loads; None of a reader of the constructor, a copy or a
    // pickle.
    kind: Option<ReaderKind>,
}

// The writer and the reader of no helpers, of no Python object of their own: their state is in
// their instance dicts, but the writer's error, which a save raises.
impl NativeClass for PyMLWriter {}
impl NativeClass for PyMLReader {}

/// What a reader loads: a `Read` of a JVM class, or an object of PySpark's Python format.
#[derive(Clone)]
enum ReaderKind {
    Jvm(std::borrow::Cow<'static, str>, OperatorType, FromRead),
    Python(PythonLoad),
}

impl PyMLReader {
    /// The reader of `read()` of the class `cls`: of the JVM class `jvm_class` of the native class
    /// `T` and its public class, and of another class (a Python subclass of the public class), of
    /// the JVM class that PySpark's `RemoteMLReader` names of the Python class
    /// (`cls.__module__` of `org.apache.spark` for `pyspark`, and `cls.__name__`), which the server
    /// refuses (`CONNECT_ML.UNSUPPORTED_EXCEPTION`), as of PySpark's subclass.
    pub(super) fn of_class<T: pyo3::PyTypeInfo>(
        cls: &Bound<'_, pyo3::types::PyType>,
        jvm_class: &'static str,
        op_type: OperatorType,
        from_read: FromRead,
    ) -> PyResult<Self> {
        let py = cls.py();
        let own = cls.is(py.get_type::<T>()) || public_class::<T>(py).is_some_and(|p| cls.is(&p));
        let name: std::borrow::Cow<'static, str> = if own {
            jvm_class.into()
        } else {
            let module: String = cls.getattr("__module__")?.extract()?;
            let name: String = cls.getattr("__name__")?.extract()?;
            format!("{}.{name}", module.replace("pyspark", "org.apache.spark")).into()
        };
        Ok(Self {
            kind: Some(ReaderKind::Jvm(name, op_type, from_read)),
        })
    }

    /// The reader of an object of PySpark's Python format, which `load` loads.
    pub(super) fn python(load: PythonLoad) -> Self {
        Self {
            kind: Some(ReaderKind::Python(load)),
        }
    }

    /// The reader of the class `clazz`, as PySpark's `try_remote_read` makes it
    /// (`RemoteMLReader(clazz)`): of the public class, of the attributes of PySpark's `__init__`,
    /// in its order.
    pub(super) fn object_of(self, clazz: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let py = clazz.py();
        let reader = new_object(py, self)?;
        reader.setattr(pyo3::intern!(py, "_sparkSession"), py.None())?;
        reader.setattr(pyo3::intern!(py, "_clazz"), clazz)?;
        Ok(reader.unbind())
    }
}

#[pymethods]
impl PyMLReader {
    // As `object.__new__` of PySpark's class: the `__init__` of the public class, PySpark's
    // `RemoteMLReader.__init__(clazz)`, takes the arguments (see `reduce::check_plain_new`).
    #[new]
    #[classmethod]
    #[pyo3(signature = (*args, **kwargs), text_signature = None)]
    fn new_plain(
        cls: &Bound<'_, pyo3::types::PyType>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::reduce::check_plain_new(cls, args, kwargs)?;
        Ok(Self { kind: None })
    }

    // The reduce of a plain object, of its attributes (see `readwrite_reduce`).
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        readwrite_reduce::<Self>(slf.as_any(), "_new_remote_ml_reader")
    }

    // Load from `path`, as `RemoteMLReader.load` over Spark Connect: of the active session, of its
    // `assert session is not None` first (not the one that `session` sets, which it does not
    // read), and of the reader's `_clazz` as of the load. A native class (its public class, or a
    // Python subclass of them) loads of the reader that `read()` of it gives (`_native_reader`),
    // and another class or object as PySpark's own `RemoteMLReader.loadInstance` loads it
    // (`RuntimeError: Unsupported read for <class 'int'>`).
    fn load(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let session = session_of(py, None)?;
        let clazz = slf.getattr(pyo3::intern!(py, "_clazz"))?;
        let fresh = py
            .import("pyspark.ml._native_classes")?
            .call_method1("_native_reader", (&clazz,))?;
        if fresh.is_none() {
            let spark = active_spark(py)?;
            return Ok(py
                .import("pyspark.ml.connect.readwrite")?
                .getattr("RemoteMLReader")?
                .call_method1("loadInstance", (&clazz, path, spark))?
                .unbind());
        }
        let kind = fresh.cast_into::<Self>()?.try_borrow()?.kind.clone();
        match kind {
            Some(ReaderKind::Jvm(jvm_class, op_type, from_read)) => {
                let path = proto_path(path)?;
                let read = crate::interrupt::interruptible_without_parts(py, &session, || {
                    spark_connect::ml::read(&session, jvm_class.as_ref(), op_type, &path)
                        .map_err(Box::new)
                })?;
                from_read(py, read)
            }
            Some(ReaderKind::Python(load)) => {
                let spark = active_spark(py)?;
                let path = python_path(path)?;
                load(py, &spark, &session, &path)
            }
            None => Err(PyTypeError::new_err(format!(
                "{} has no native reader",
                clazz.str()?
            ))),
        }
    }
}

/// The path of a `Write` or a `Read`, as PySpark's protobuf string field of
/// `MlCommand.Write(path=...)` takes the Python value: None as the empty path (which the server
/// refuses), and anything else as `proto_string` takes it.
fn proto_path(path: &Bound<'_, PyAny>) -> PyResult<String> {
    if path.is_none() {
        return Ok(String::new());
    }
    proto_string(path)
}

/// The Python value `value` of a protobuf string field (of a message or of the entries of a map),
/// as upb takes it: a str as it is (of the UnicodeEncodeError of a lone surrogate), bytes of their
/// UTF-8 (of the UnicodeDecodeError of other bytes), and anything else upb's TypeError.
fn proto_string(value: &Bound<'_, PyAny>) -> PyResult<String> {
    if value.is_instance_of::<PyString>() {
        return value.extract();
    }
    if value.is_instance_of::<pyo3::types::PyBytes>() {
        return value.call_method1("decode", ("utf-8",))?.extract();
    }
    Err(PyTypeError::new_err(
        "bad argument type for built-in operation",
    ))
}

/// The path of a save or a load of PySpark's Python format (a Pipeline, a validator), as its
/// `os.path.join(path, "metadata")` takes it: a str or an `os.PathLike` (of its `os.fspath`), and
/// the TypeError of `os.path.join` of anything else (of bytes, that it mixes them with a str).
fn python_path(path: &Bound<'_, PyAny>) -> PyResult<String> {
    let py = path.py();
    py.import("os.path")?
        .getattr("join")?
        .call1((path, "metadata"))?;
    py.import("os")?
        .getattr("fspath")?
        .call1((path,))?
        .extract()
}

/// The active session, as the Python object that `SparkSession.getActiveSession()` returns: of
/// the saves and loads of PySpark's Python format, which `RemoteMLWriter` and `RemoteMLReader`
/// make of it, and of the objects that PySpark's own `saveInstance` and `loadInstance` save and
/// load.
fn active_spark(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    let spark = py
        .import("pyspark.sql")?
        .getattr("SparkSession")?
        .call_method0("getActiveSession")?;
    if spark.is_none() {
        // As PySpark's `assert session is not None` of no active session.
        return Err(pyo3::exceptions::PyAssertionError::new_err(()));
    }
    Ok(spark)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_class::<PyMLWriter>(m)?;
    register_class::<PyMLReader>(m)?;
    m.add_function(wrap_pyfunction!(new_remote_ml_writer, m)?)?;
    m.add_function(wrap_pyfunction!(new_remote_ml_reader, m)?)?;
    Ok(())
}
