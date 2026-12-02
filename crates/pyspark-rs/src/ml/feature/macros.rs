// SPDX-License-Identifier: Apache-2.0
//! Python bindings shared by feature estimators and transformers.

/// A transformer of `pyspark.ml.feature` (`$wrapper`, over the core `$core`): PySpark's Params API,
/// persistence and `copy` of [`native_pymethods!`] over the params `$rows` (of
/// `scripts/gen_native_params_table.py`), its constructor and `setParams`, its setters
/// `$setters` (`(set_input_col, "setInputCol", "inputCol", Str)`), and its `transform`. Its own
/// defaults (`OwnDefaults`) are what a load keeps of the uid it was made of, of an outputCol.
macro_rules! feature_transformer {
    ($wrapper:ident, $core:ident, $name:literal, $jvm:literal, $defaults:literal,
     [$($row:tt)*],
     [$(($param:literal, $kind:ident)),* $(,)?],
     [$(($setter:ident, $pysetter:literal, $wire:literal, $setter_kind:ident)),* $(,)?]
     $(, { $($extra:tt)* })?) => {
        #[pyclass(subclass, name = $name, module = "pyspark.ml.connect.feature")]
        pub struct $wrapper {
            inner: core::$core,
            unsendable: Vec<&'static str>,
            raw: Vec<(&'static str, Py<PyAny>)>,
            own_defaults: params_api::OwnDefaults,
            /// Whether the value is written, which `__traverse__` checks first (see
            /// `crate::gc::GcReady`).
            gc_ready: crate::gc::GcReady,
        }
        impl Native for $wrapper {
            type Core = core::$core;
            fn inner(&self) -> &Self::Core { &self.inner }
            fn core_params_mut(core: &mut Self::Core) -> &mut Params { core.params_mut() }
            fn params(&self) -> &Params { self.inner.params() }
            fn params_mut(&mut self) -> &mut Params { self.inner.params_mut() }
            fn unsendable(&self) -> &[&'static str] { &self.unsendable }
            fn unsendable_mut(&mut self) -> &mut Vec<&'static str> { &mut self.unsendable }
            fn raw_params_mut(&mut self) -> Option<&mut Vec<(&'static str, Py<PyAny>)>> { Some(&mut self.raw) }
            fn raw_params(&self) -> Option<&[(&'static str, Py<PyAny>)]> { Some(&self.raw) }
            fn own_defaults(&self) -> Option<&params_api::OwnDefaults> { Some(&self.own_defaults) }
            fn own_defaults_mut(&mut self) -> Option<&mut params_api::OwnDefaults> { Some(&mut self.own_defaults) }
        }
        native_pymethods! {
            $wrapper;
            jvm: $jvm, op: Transformer;
            params: [$($row)*];
            #[new]
            #[pyo3(signature = (*args, **kwargs))]
            // As PySpark's constructor: Python's binding of its keyword-only signature (a positional
            // argument, an unexpected keyword), then the keyword arguments, which their converters
            // convert. The defaults that PySpark's constructor fetches of the active session (the
            // locale and the stop words of StopWordsRemover) are those that its `__init__`, which
            // the public class runs, sets (`_setDefault`), which the native object takes of the
            // param maps (`_sync`): so a construction or a load sends PySpark's requests, once
            // each. The object of no `__init__` of PySpark's fetches them where it reads them (see
            // `params_api::class_default`).
            fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
                bind_params("__init__", $name, &[], &[$(($param, Kind::$kind)),*], args, kwargs)?;
                let own_defaults = Vec::new();
                let mut this = Self {
                    inner: core::$core::new(),
                    unsendable: Vec::new(),
                    raw: Vec::new(),
                    own_defaults,
                    gc_ready: crate::gc::GcReady::new(),
                };
                init_params(&mut this, $name, &[], &[$(($param, Kind::$kind)),*], args, kwargs)?;
                Ok(this)
            }
            /// Visit the Python values of the params that the stage holds, of Python's garbage
            /// collector, as PySpark's param maps hold them (see `params_api::visit_values`).
            fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
                if !self.gc_ready.get() {
                    return Ok(());
                }
                params_api::visit_values(&self.raw, &visit)?;
                params_api::visit_values(&self.own_defaults, &visit)
            }
            /// Break a reference cycle that the garbage collector found unreachable: the stage
            /// drops the Python values of its params.
            fn __clear__(&mut self) {
                if self.gc_ready.get() {
                    self.raw.clear();
                    self.own_defaults.clear();
                }
            }
            // PySpark's setParams, keyword-only, which sets the params that it is given and
            // returns the object (see set_params_of): the public class takes PySpark's own
            // function, of its signature, and its own `__signature__` of PySpark's constructor
            // (see `_native_classes`).
            #[pyo3(name = "setParams", signature = (*args, **kwargs))]
            fn set_params_native<'py>(
                slf: Bound<'py, Self>,
                args: &Bound<'py, PyTuple>,
                kwargs: Option<&Bound<'py, PyDict>>,
            ) -> PyResult<Bound<'py, Self>> {
                set_params_of(slf, $name, &[$(($param, Kind::$kind)),*], args, kwargs)
            }
            $(
                #[pyo3(name = $pysetter)]
                fn $setter<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> { set_param(slf, $wire, Kind::$setter_kind, value) }
            )*
            /// The transform of `dataset`, as `Transformer.transform`: of a copy of the stage of a
            /// non-empty param map `params`, which the copy applies.
            #[pyo3(signature = (dataset, params=None))]
            fn transform<'py>(
                slf: &Bound<'py, Self>,
                dataset: &Bound<'py, PyAny>,
                params: Option<&Bound<'py, PyAny>>,
            ) -> PyResult<Py<PyAny>> {
                let map = params.filter(|p| p.cast::<PyDict>().is_ok_and(|d| !d.is_empty()));
                if let Some(map) = map {
                    let copy = params_api::copy(slf, Some(map))?;
                    return Ok(copy.as_any().call_method1("transform", (dataset,))?.unbind());
                }
                Ok(transform_native(slf, dataset, params)?.into_py(slf.py())?.into_any())
            }
            $($($extra)*)?
        }

        impl params_api::NativeInstance for $wrapper {
            fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
                crate::ml::object::new_py(py, Self {
                    inner: self.inner.clone(),
                    unsendable: self.unsendable.clone(),
                    raw: self.raw.iter().map(|(name, value)| (*name, value.clone_ref(py))).collect(),
                    own_defaults: params_api::clone_own_defaults(py, &self.own_defaults),
                    gc_ready: crate::gc::GcReady::new(),
                })
            }

            fn uid(&self) -> String {
                Transformer::operator(&self.inner).uid.clone()
            }

            fn set_uid(&mut self, uid: &str) {
                Transformer::operator_mut(&mut self.inner).uid = uid.to_string();
            }
        }
    };
}

/// An estimator of `pyspark.ml.feature` (`$wrapper`, over the core `$core`), with the same surface
/// as [`feature_transformer!`]: PySpark's Params API, persistence and `copy` of
/// [`native_pymethods!`], its constructor, `setParams`, its setters `$setters`, and `fitMultiple`.
/// Its own defaults (`OwnDefaults`) are what a load keeps of the uid it was made of.
///
/// The first arm fits the typed model `$model`, with the defaults of the estimator
/// copied to it, or calls the Python subclass's model factory and parameter-copy hooks. The second takes the `fit` of its own, in `{ $($fit)* }`, for
/// a class whose fit gives another type (QuantileDiscretizer's `Bucketizer`).
macro_rules! feature_estimator {
    ($wrapper:ident, $core:ident, $model:ident, $name:literal, $jvm:literal, $defaults:literal,
     [$($row:tt)*],
     [$(($param:literal, $kind:ident)),* $(,)?],
     [$(($setter:ident, $pysetter:literal, $wire:literal, $setter_kind:ident)),* $(,)?]) => {
        feature_estimator!($wrapper, $core, $name, $jvm, $defaults, [$($row)*],
            [$(($param, $kind)),*], [$(($setter, $pysetter, $wire, $setter_kind)),*], {
            #[pyo3(signature = (dataset, params=None))]
            fn fit(
                slf: &Bound<'_, Self>,
                dataset: &Bound<'_, PyAny>,
                params: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<Fitted<Py<PyAny>>> {
                fit_with_model_factory(slf, dataset, params, |py, model, df| {
                    $model::fitted(py, model, df, object::SummaryDataset::None)
                })
            }
        });
    };
    ($wrapper:ident, $core:ident, $name:literal, $jvm:literal, $defaults:literal,
     [$($row:tt)*],
     [$(($param:literal, $kind:ident)),* $(,)?],
     [$(($setter:ident, $pysetter:literal, $wire:literal, $setter_kind:ident)),* $(,)?],
     { $($fit:tt)* }) => {
        #[pyclass(subclass, name = $name, module = "pyspark.ml.connect.feature")]
        pub struct $wrapper {
            inner: core::$core,
            unsendable: Vec<&'static str>,
            raw: Vec<(&'static str, Py<PyAny>)>,
            own_defaults: params_api::OwnDefaults,
            /// Whether the value is written, which `__traverse__` checks first (see
            /// `crate::gc::GcReady`).
            gc_ready: crate::gc::GcReady,
        }
        impl Native for $wrapper {
            type Core = core::$core;
            fn inner(&self) -> &Self::Core { &self.inner }
            fn core_params_mut(core: &mut Self::Core) -> &mut Params { core.params_mut() }
            fn params(&self) -> &Params { self.inner.params() }
            fn params_mut(&mut self) -> &mut Params { self.inner.params_mut() }
            fn unsendable(&self) -> &[&'static str] { &self.unsendable }
            fn unsendable_mut(&mut self) -> &mut Vec<&'static str> { &mut self.unsendable }
            fn raw_params_mut(&mut self) -> Option<&mut Vec<(&'static str, Py<PyAny>)>> { Some(&mut self.raw) }
            fn raw_params(&self) -> Option<&[(&'static str, Py<PyAny>)]> { Some(&self.raw) }
            fn own_defaults(&self) -> Option<&params_api::OwnDefaults> { Some(&self.own_defaults) }
            fn own_defaults_mut(&mut self) -> Option<&mut params_api::OwnDefaults> { Some(&mut self.own_defaults) }
        }
        native_pymethods! {
            $wrapper;
            jvm: $jvm, op: Estimator;
            params: [$($row)*];
            #[new]
            #[pyo3(signature = (*args, **kwargs))]
            // As PySpark's constructor: Python's binding of its keyword-only signature (a positional
            // argument, an unexpected keyword), then the keyword arguments, which their converters
            // convert. The defaults that PySpark's constructor fetches of the active session (the
            // locale and the stop words of StopWordsRemover) are those that its `__init__`, which
            // the public class runs, sets (`_setDefault`), which the native object takes of the
            // param maps (`_sync`): so a construction or a load sends PySpark's requests, once
            // each. The object of no `__init__` of PySpark's fetches them where it reads them (see
            // `params_api::class_default`).
            fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
                bind_params("__init__", $name, &[], &[$(($param, Kind::$kind)),*], args, kwargs)?;
                let own_defaults = Vec::new();
                let mut this = Self {
                    inner: core::$core::new(),
                    unsendable: Vec::new(),
                    raw: Vec::new(),
                    own_defaults,
                    gc_ready: crate::gc::GcReady::new(),
                };
                init_params(&mut this, $name, &[], &[$(($param, Kind::$kind)),*], args, kwargs)?;
                Ok(this)
            }
            /// Visit the Python values of the params that the stage holds, of Python's garbage
            /// collector, as PySpark's param maps hold them (see `params_api::visit_values`).
            fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
                if !self.gc_ready.get() {
                    return Ok(());
                }
                params_api::visit_values(&self.raw, &visit)?;
                params_api::visit_values(&self.own_defaults, &visit)
            }
            /// Break a reference cycle that the garbage collector found unreachable: the stage
            /// drops the Python values of its params.
            fn __clear__(&mut self) {
                if self.gc_ready.get() {
                    self.raw.clear();
                    self.own_defaults.clear();
                }
            }
            // PySpark's setParams, keyword-only, which sets the params that it is given and
            // returns the object (see set_params_of): the public class takes PySpark's own
            // function, of its signature, and its own `__signature__` of PySpark's constructor
            // (see `_native_classes`).
            #[pyo3(name = "setParams", signature = (*args, **kwargs))]
            fn set_params_native<'py>(
                slf: Bound<'py, Self>,
                args: &Bound<'py, PyTuple>,
                kwargs: Option<&Bound<'py, PyDict>>,
            ) -> PyResult<Bound<'py, Self>> {
                set_params_of(slf, $name, &[$(($param, Kind::$kind)),*], args, kwargs)
            }
            $(
                #[pyo3(name = $pysetter)]
                fn $setter<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> { set_param(slf, $wire, Kind::$setter_kind, value) }
            )*
            $($fit)*
            /// The fits of a copy of the estimator, one per param map, as `Estimator.fitMultiple`, of
            /// PySpark's keywords.
            #[pyo3(name = "fitMultiple")]
            #[allow(non_snake_case)]
            fn fit_multiple<'py>(
                slf: &Bound<'py, Self>,
                dataset: &Bound<'py, PyAny>,
                paramMaps: &Bound<'py, PyAny>,
            ) -> PyResult<Py<params_api::PyFitMultipleIterator>> {
                params_api::fit_multiple(slf.as_any(), dataset, paramMaps)
            }
        }

        impl params_api::NativeInstance for $wrapper {
            fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
                crate::ml::object::new_py(py, Self {
                    inner: self.inner.clone(),
                    unsendable: self.unsendable.clone(),
                    raw: self.raw.iter().map(|(name, value)| (*name, value.clone_ref(py))).collect(),
                    own_defaults: params_api::clone_own_defaults(py, &self.own_defaults),
                    gc_ready: crate::gc::GcReady::new(),
                })
            }

            fn uid(&self) -> String {
                Estimator::operator(&self.inner).uid.clone()
            }

            fn set_uid(&mut self, uid: &str) {
                Estimator::operator_mut(&mut self.inner).uid = uid.to_string();
            }
        }
    };
}
