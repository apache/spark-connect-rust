//! The copies and pickles of the native objects of the binding that PySpark has as plain Python
//! objects, such as the Observations, the data types and the objects of `pyspark.ml`: of their
//! class, and of the state that the copy and the pickle of a plain object keep (its `__dict__` and
//! the values of the `__slots__` of its class), as PySpark's copies share what its shallow copy
//! shares.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use spark_connect::column::Column;

/// The object of the native state `init` of the class `cls`, `T` itself or a Python subclass of
/// it, as PyO3's `tp_new` of a `#[new]` makes one of a subclass: so a copy of an object of a
/// subclass, and the object that `_of_state` gives back of its pickle, are of the subclass, as
/// the copies and pickles of PySpark's plain objects are of their class.
pub(crate) fn new_of_class<'py, T: pyo3::PyClass>(
    cls: &Bound<'py, pyo3::types::PyType>,
    init: impl Into<PyClassInitializer<T>>,
) -> PyResult<Bound<'py, T>> {
    let py = cls.py();
    if cls.is(py.get_type::<T>()) {
        return Bound::new(py, init);
    }
    if !cls.is_subclass_of::<T>()? {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{} is not a subtype of {}",
            cls.name()?,
            py.get_type::<T>().name()?
        )));
    }
    // SAFETY: `cls` is a subclass of `T`, of which PyO3's `tp_new_impl`, the `tp_new` of a
    // `#[new]`, makes an object of an initializer of `T`.
    unsafe {
        let ptr = pyo3::impl_::pymethods::tp_new_impl::<PyClassInitializer<T>, T>(
            py,
            init.into(),
            cls.as_type_ptr(),
        )?;
        Ok(Bound::from_owned_ptr(py, ptr).cast_into_unchecked())
    }
}

/// The module `copyreg`, as CPython's `object.__reduce_ex__` and `object.__getstate__` take it: the
/// module of `sys.modules`, of no call of the import machinery, which a pickle of many objects
/// would make for each one, or else the module that `import copyreg` makes.
pub(crate) fn copyreg_module(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    // SAFETY: the GIL is held (`py`); `PyImport_GetModuleDict` returns a borrowed reference to the
    // dict of the modules of the interpreter, which is taken as a new reference here.
    let modules = unsafe { Bound::from_borrowed_ptr(py, pyo3::ffi::PyImport_GetModuleDict()) };
    if let Ok(modules) = modules.cast_into::<PyDict>() {
        if let Some(module) = modules.get_item(pyo3::intern!(py, "copyreg"))? {
            return Ok(module);
        }
    }
    Ok(py.import("copyreg")?.into_any())
}

/// The attribute `name` of the module `copyreg` (see [`copyreg_module`]). An import puts its module
/// in `sys.modules` before the module's code runs, so while another thread imports `copyreg`, the
/// module there may lack the attribute yet. CPython's `PyImport_GetModule` waits for that import,
/// of a check of the module's spec at each call; here an attribute that the module lacks is read of
/// the module of `import copyreg`, which waits for it, so the read of a module that has it is as
/// cheap as before.
fn copyreg_attr<'py>(py: Python<'py>, name: &Bound<'py, PyString>) -> PyResult<Bound<'py, PyAny>> {
    if let Some(value) = copyreg_module(py)?.getattr_opt(name)? {
        return Ok(value);
    }
    py.import("copyreg")?.getattr(name)
}

/// `copyreg.__newobj__`, which the reduce of a plain object names, as `object.__reduce_ex__`
/// reads it of the module at each call (see [`copyreg_attr`]).
pub(crate) fn newobj(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    copyreg_attr(py, pyo3::intern!(py, "__newobj__"))
}

/// The state of `object` that a pickle of a plain Python object keeps, which
/// `object.__getstate__` gives from the protocol 2: its `__dict__`, or None when that is empty,
/// paired with the values of the `__slots__` of its class that are set, when there are some
/// (`copyreg._slotnames`), and None when there is neither, as the reduce then has no state.
/// `object` has a `__dict__`.
pub(crate) fn plain_object_state<'py>(
    object: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = object.py();
    let attributes = object.getattr(pyo3::intern!(py, "__dict__"))?;
    let attributes = (attributes.len()? > 0).then_some(attributes);
    let slots = slot_values(object)?;
    if slots.is_empty() {
        return Ok(attributes);
    }
    let attributes = attributes.unwrap_or_else(|| py.None().into_bound(py));
    Ok(Some(
        PyTuple::new(py, [attributes, slots.into_any()])?.into_any(),
    ))
}

/// The values of the `__slots__` of the class of `object` that are set, by their names
/// (`copyreg._slotnames`), which the state of the pickle of a plain object pairs with its
/// `__dict__`.
pub(crate) fn slot_values<'py>(object: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let py = object.py();
    let slots = PyDict::new(py);
    let class = object.get_type();
    // As `copyreg._slotnames(cls)`, which returns the names kept in the class's own `__dict__`
    // (`__slotnames__`) when they are there, as CPython's `object.__getstate__` reads them first,
    // and else finds them and keeps them there: of no call of it once they are kept.
    let namespace = class.getattr(pyo3::intern!(py, "__dict__"))?;
    let kept = pyo3::intern!(py, "__slotnames__");
    let names = match namespace.contains(kept)? {
        true => namespace.get_item(kept)?,
        false => py.None().into_bound(py),
    };
    let names = if names.is_none() {
        copyreg_attr(py, pyo3::intern!(py, "_slotnames"))?.call1((class,))?
    } else {
        names
    };
    for name in names.try_iter()? {
        let name = name?.cast_into::<PyString>()?;
        if let Some(value) = object.getattr_opt(&name)? {
            slots.set_item(name, value)?;
        }
    }
    Ok(slots)
}

/// The reduce of `object`, of a native class of no state of its own, as `object.__reduce_ex__`
/// gives it of PySpark's plain object from the protocol 2: `copyreg.__newobj__` of its class,
/// which a pickle names by reference, with the state of a plain object (`plain_object_state`) when
/// there is one. So it pickles and copies at every protocol: below 2, the default reduce of a class
/// of a native base fails, as copyreg's does.
pub(crate) fn plain_reduce<'py>(object: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let py = object.py();
    let newobj = newobj(py)?;
    let args = PyTuple::new(py, [object.get_type()])?.into_any();
    match plain_object_state(object)? {
        Some(state) => PyTuple::new(py, [newobj, args, state]),
        None => PyTuple::new(py, [newobj, args]),
    }
}

/// The check of `object.__new__` of the arguments of `cls`, a class of PySpark's plain classes of
/// no `__new__` of their own (or a subclass): the arguments of the `__init__` of a subclass are
/// left to it, and a class without an `__init__` of its own takes none
/// (`TypeError: ChiSquareTest() takes no arguments`).
pub(crate) fn check_plain_new(
    cls: &Bound<'_, pyo3::types::PyType>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let py = cls.py();
    let given = !args.is_empty() || kwargs.is_some_and(|kwargs| !kwargs.is_empty());
    let object_init = py
        .get_type::<PyAny>()
        .getattr(pyo3::intern!(py, "__init__"))?;
    if given && cls.getattr(pyo3::intern!(py, "__init__"))?.is(&object_init) {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{}() takes no arguments",
            cls.name()?
        )));
    }
    Ok(())
}

/// The Python list of the columns, each a Column of the wrapper of `Column`, as the grouping
/// columns and the grouping sets of grouped data hold them.
pub(crate) fn column_list<'py>(
    py: Python<'py>,
    columns: &[Column],
) -> PyResult<Bound<'py, PyList>> {
    let items = columns
        .iter()
        .map(|column| crate::column::column_object(py, column.clone()))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

#[cfg(test)]
mod copyreg_tests {
    use super::*;

    #[test]
    fn copyreg_is_the_module_of_sys_modules_and_newobj_its_attribute() {
        Python::initialize();
        Python::attach(|py| {
            let module = py.import("copyreg").unwrap();
            assert!(copyreg_module(py).unwrap().is(&module));
            let function = module.getattr("__newobj__").unwrap();
            assert!(newobj(py).unwrap().is(&function));
        });
    }

    #[test]
    fn the_slot_values_are_of_the_slot_names_that_copyreg_keeps_in_the_class() {
        Python::initialize();
        Python::attach(|py| {
            let globals = PyDict::new(py);
            py.run(
                c"class Slotted:\n    __slots__ = ('a', 'b')\nobject = Slotted()\nobject.a = 1\n",
                Some(&globals),
                None,
            )
            .unwrap();
            let object = globals.get_item("object").unwrap().unwrap();
            let class = object.get_type();
            assert!(class
                .getattr("__dict__")
                .unwrap()
                .get_item("__slotnames__")
                .is_err());
            for _ in 0..2 {
                let slots = slot_values(&object).unwrap();
                assert_eq!(slots.len(), 1);
                assert_eq!(
                    slots
                        .get_item("a")
                        .unwrap()
                        .unwrap()
                        .extract::<i64>()
                        .unwrap(),
                    1
                );
            }
            let kept = class
                .getattr("__dict__")
                .unwrap()
                .get_item("__slotnames__")
                .unwrap();
            assert_eq!(kept.extract::<Vec<String>>().unwrap(), ["a", "b"]);
        });
    }
}
