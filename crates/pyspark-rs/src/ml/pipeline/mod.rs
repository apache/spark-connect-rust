// SPDX-License-Identifier: Apache-2.0
//! PySpark's `Pipeline` and `PipelineModel` of `pyspark.ml.pipeline`, natively, as PySpark 4.3.0
//! has them over Spark Connect: of stages of any estimator or transformer (a native class,
//! PySpark's own or the user's), the fit of `Pipeline._fit`, the transform of
//! `PipelineModel._transform`, PySpark's `copy`, and the persistence of `PipelineWriter` and
//! `PipelineReader` in PySpark's Python format, which each of PySpark and this client loads of the
//! other.
use super::params_api::extra_or_empty;
use super::*;
use persistence::{load_pipeline, load_pipeline_model, save_pipeline, save_pipeline_model};
use stage::{copied_stages, pipeline_fit};

mod persistence;
mod stage;

/// PySpark's `Pipeline`: its `stages` (a param of the converter `identity`, the object as it was
/// set), and its uid.
#[pyclass(subclass, name = "Pipeline", module = "pyspark.ml.connect.pipeline")]
pub struct PyPipeline {
    uid: String,
    stages: Option<Py<PyAny>>,
}

impl params_api::ParamsHolder for PyPipeline {
    fn set_value(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        Ok(match name {
            "stages" => self.stages.as_ref().map(|stages| stages.clone_ref(py)),
            _ => None,
        })
    }

    fn put(&mut self, py: Python<'_>, name: &'static str, value: Converted) -> PyResult<()> {
        match (name, value) {
            ("stages", Converted::Raw(value)) => {
                self.stages = Some(value);
                Ok(())
            }
            // The converter `identity` keeps a None as it is.
            ("stages", Converted::Null) => {
                self.stages = Some(py.None());
                Ok(())
            }
            (name, _) => Err(PyValueError::new_err(format!(
                "Cannot find param with name {name}."
            ))),
        }
    }

    fn unset(&mut self, name: &'static str) -> PyResult<()> {
        if name == "stages" {
            self.stages = None;
        }
        Ok(())
    }
}

impl params_api::NativeInstance for PyPipeline {
    fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
        crate::ml::object::new_py(
            py,
            Self {
                uid: self.uid.clone(),
                stages: self.stages.as_ref().map(|stages| stages.clone_ref(py)),
            },
        )
    }

    fn uid(&self) -> String {
        self.uid.clone()
    }

    fn set_uid(&mut self, uid: &str) {
        self.uid = uid.to_string();
    }
}

const PIPELINE_PARAMS: &[(&str, Kind)] = &[("stages", Kind::Identity)];

native_pymethods! {
    PyPipeline;
    persistence: python;
    params: [
        "stages" => ("getStages", get_stages, param_stages),
    ];

    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, stages=None)")]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut this = Self {
            uid: params_api::random_uid(py, "Pipeline")?,
            stages: None,
        };
        for (_, _, value) in bind_params("__init__", "Pipeline", &[], PIPELINE_PARAMS, args, kwargs)? {
            this.stages = Some(value.unbind());
        }
        Ok(this)
    }

    /// Visit the stages, of Python's garbage collector, as PySpark's param map holds them. Of an
    /// `Option<Py<_>>` alone, whose zeroed memory is None: no `crate::gc::GcReady`.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        if let Some(stages) = &self.stages {
            visit.call(stages)?;
        }
        Ok(())
    }

    /// Break a reference cycle that the garbage collector found unreachable: the Pipeline drops
    /// its stages.
    fn __clear__(&mut self) {
        self.stages = None;
    }

    #[pyo3(
        name = "setParams",
        signature = (*args, **kwargs),
        text_signature = "(self, *, stages=None)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        for (name, _, value) in
            bind_params("setParams", "Pipeline", &[], PIPELINE_PARAMS, args, kwargs)?
        {
            params_api::set_by_name(&slf, name, &value)?;
        }
        Ok(slf)
    }

    #[pyo3(name = "setStages")]
    fn set_stages<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        params_api::set_by_name(&slf, "stages", value)?;
        Ok(slf)
    }

    /// The fit of the stages, as `Estimator.fit` (a param map fits a copy, a list or tuple of
    /// them fits once each) and `Pipeline._fit`.
    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyAny>>> {
        fit_with(slf, dataset, params, || pipeline_fit(slf, dataset))
    }

    /// The fits of a copy of the pipeline, one per param map, as `Estimator.fitMultiple`.
    #[pyo3(name = "fitMultiple")]
    #[allow(non_snake_case)]
    fn fit_multiple<'py>(
        slf: &Bound<'py, Self>,
        dataset: &Bound<'py, PyAny>,
        paramMaps: &Bound<'py, PyAny>,
    ) -> PyResult<Py<params_api::PyFitMultipleIterator>> {
        params_api::fit_multiple(slf.as_any(), dataset, paramMaps)
    }

    /// A copy of the pipeline, as `Pipeline.copy`: of the same uid and params, with `extra`, of
    /// the copies of its stages, each with `extra`.
    #[pyo3(name = "copy", signature = (extra=None))]
    fn copy<'py>(slf: &Bound<'py, Self>, extra: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let extra = extra_or_empty(py, extra);
        let that = params_api::copy(slf, Some(&extra))?;
        let stages = copied_stages(&that.call_method0("getStages")?, &extra)?;
        that.call_method1("setStages", (stages,))
    }

    /// The writer of the pipeline, as `Pipeline.write` over Spark Connect (`RemoteMLWriter`,
    /// which saves it as `PipelineWriter` does).
    fn write(slf: &Bound<'_, Self>) -> PyResult<Py<object::PyMLWriter>> {
        object::PyMLWriter::new(object::WriteTarget::Python(save_pipeline))
            .object_of(slf.as_any())
    }

    /// Save to `path`, as `MLWritable.save`: `self.write().save(path)`.
    fn save(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.call_method0("write")?.call_method1("save", (path,))?;
        Ok(())
    }

    /// The reader of the class, as `Pipeline.read` over Spark Connect (`PipelineReader`).
    #[classmethod]
    fn read(cls: &Bound<'_, pyo3::types::PyType>) -> PyResult<Py<object::PyMLReader>> {
        let reader = object::PyMLReader::python(load_pipeline);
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

/// PySpark stores `stages` in the instance dictionary. The stage loop reads that attribute
/// so reassignment, deletion, and Python subclass overrides take effect.
#[pyclass(
    subclass,
    dict,
    name = "PipelineModel",
    module = "pyspark.ml.connect.pipeline"
)]
pub struct PyPipelineModel {
    uid: String,
}

impl PyPipelineModel {
    fn of_stages<'py>(stages: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = stages.py();
        let class = object::public_class::<Self>(py).unwrap_or_else(|| py.get_type::<Self>());
        Ok(class.call1((stages,))?.cast_into::<Self>()?)
    }
}

impl params_api::ParamsHolder for PyPipelineModel {
    fn set_value(&self, _py: Python<'_>, _name: &str) -> PyResult<Option<Py<PyAny>>> {
        Ok(None)
    }

    fn put(&mut self, _py: Python<'_>, name: &'static str, _value: Converted) -> PyResult<()> {
        Err(PyValueError::new_err(format!(
            "Cannot find param with name {name}."
        )))
    }
}

impl params_api::NativeInstance for PyPipelineModel {
    fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
        object::new_py(
            py,
            Self {
                uid: self.uid.clone(),
            },
        )
    }

    fn uid(&self) -> String {
        self.uid.clone()
    }

    fn set_uid(&mut self, uid: &str) {
        self.uid = uid.to_string();
    }
}

native_pymethods! {
    PyPipelineModel;
    persistence: python;
    params: [];

    #[new]
    #[classmethod]
    #[pyo3(signature = (stages=None))]
    fn new<'py>(
        cls: &Bound<'py, pyo3::types::PyType>,
        stages: Option<Py<PyAny>>,
    ) -> PyResult<Py<Self>> {
        let py = cls.py();
        let uid = params_api::random_uid(py, &cls.name()?.to_string())?;
        let model = crate::reduce::new_of_class(cls, Self { uid })?;
        // The public Python constructor assigns stages after Params initialization. Leave the
        // dictionary empty on its __new__ path, including when unpickling a model.
        let python_init = match object::public_class::<Self>(py) {
            Some(public) => cls.is_subclass(&public)?,
            None => false,
        };
        if !python_init {
            model.setattr("stages", stages)?;
        }
        Ok(model.unbind())
    }

    /// The transform of `dataset` by each stage in order, as `Transformer.transform` (a param map
    /// transforms of a copy) and `PipelineModel._transform`.
    #[pyo3(signature = (dataset, params=None))]
    fn transform<'py>(
        slf: &Bound<'py, Self>,
        dataset: &Bound<'py, PyAny>,
        params: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Some(map) = params.filter(|p| p.cast::<PyDict>().is_ok_and(|d| !d.is_empty())) {
            let copy = slf.call_method1("copy", (map,))?;
            return copy.call_method1("transform", (dataset,));
        }
        check_params(params)?;
        let stages = slf.getattr("stages")?;
        let mut dataset = dataset.clone();
        for stage in stages.try_iter()? {
            dataset = stage?.call_method1("transform", (&dataset,))?;
        }
        Ok(dataset)
    }

    /// A copy of the model, as `PipelineModel.copy`: of a new uid, of the copies of its stages,
    /// each with `extra`.
    #[pyo3(name = "copy", signature = (extra=None))]
    fn copy(slf: &Bound<'_, Self>, extra: Option<&Bound<'_, PyAny>>) -> PyResult<Py<Self>> {
        let py = slf.py();
        let extra = extra_or_empty(py, extra);
        let stages = copied_stages(&slf.getattr("stages")?, &extra)?;
        Ok(Self::of_stages(stages.as_any())?.unbind())
    }

    /// The writer of the model, as `PipelineModel.write` over Spark Connect (`RemoteMLWriter`,
    /// which saves it as `PipelineModelWriter` does).
    fn write(slf: &Bound<'_, Self>) -> PyResult<Py<object::PyMLWriter>> {
        object::PyMLWriter::new(object::WriteTarget::Python(save_pipeline_model))
            .object_of(slf.as_any())
    }

    fn save(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.call_method0("write")?.call_method1("save", (path,))?;
        Ok(())
    }

    #[classmethod]
    fn read(cls: &Bound<'_, pyo3::types::PyType>) -> PyResult<Py<object::PyMLReader>> {
        let reader = object::PyMLReader::python(load_pipeline_model);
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

/// Register the Pipeline and the PipelineModel.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    super::object::register_class::<PyPipeline>(m)?;
    super::object::register_class::<PyPipelineModel>(m)?;
    Ok(())
}
