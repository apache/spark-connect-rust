// SPDX-License-Identifier: Apache-2.0
//! Python wrapper for a fitted model without a dedicated Python model class.

use super::{check_params, dataset_of, object};
use crate::dataframe::PyDataFrame;
use crate::errors::ResultExt;
use pyo3::prelude::*;
use spark_connect::ml::Model;
use spark_connect::DataFrame;

/// A fitted ML model (result of `Estimator.fit`), wrapping a boxed core `Model`.
#[pyclass(subclass, name = "MLModel", module = "pyspark.ml.connect")]
pub struct PyMLModel {
    /// The references of `model` to the parts of plans, of its training summary (see
    /// `Model::held_parts`), which `__traverse__` reports.
    parts: crate::gc::Parts,
    model: Box<dyn Model>,
    /// The session of the DataFrame that the model was fitted on.
    session_id: String,
    /// Whether the value is written, which `__traverse__` checks first (see `crate::gc::GcReady`).
    gc_ready: crate::gc::GcReady,
}

impl PyMLModel {
    /// The model of the core model `model`, fitted on a DataFrame of the session `session_id`.
    pub(crate) fn new(py: Python<'_>, model: Box<dyn Model>, session_id: String) -> Self {
        Self {
            parts: crate::gc::Parts::of(py, model.held_parts()),
            model,
            session_id,
            gc_ready: crate::gc::GcReady::new(),
        }
    }
}

// Of no helpers, of no Python object.
impl object::NativeClass for PyMLModel {}

#[pymethods]
impl PyMLModel {
    /// Apply the model to `dataset`, a Spark DataFrame, as `try_remote_transform_relation` of
    /// `pyspark.ml` sends it, with the output columns of the JVM model: it raises its own error
    /// of an input column that it cannot read, or of an output column that the dataset has
    /// already, when the transformed DataFrame is analyzed or run.
    #[pyo3(signature = (dataset, params=None))]
    fn transform(
        &self,
        py: Python<'_>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<crate::dataframe::NewDataFrame> {
        check_params(params)?;
        let input = dataset_of(dataset, "transform")?;
        Ok(PyDataFrame::new(self.transform_dataframe(py, &input)?))
    }

    /// Visit the parts of the plans of the training summary of the model, of Python's garbage
    /// collector (see `crate::gc::Parts`).
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        if !self.gc_ready.get() {
            return Ok(());
        }
        self.parts.visit(&visit)
    }

    /// Break a reference cycle that the garbage collector found unreachable: the model drops its
    /// training summary.
    fn __clear__(&mut self) {
        if self.gc_ready.get() {
            self.parts.release();
            self.model.clear_held_parts();
        }
    }
}

impl PyMLModel {
    /// The transform of the DataFrame `df` by the JVM model, of `df` as it is.
    fn transform_dataframe(&self, py: Python<'_>, df: &DataFrame) -> PyResult<DataFrame> {
        let mut model = self.model.clone_box();
        let session = df.spark_session();
        if session.session_id() != self.session_id {
            // As PySpark, the transform of a DataFrame of another session refers to the model
            // on the server of that session, which raises CONNECT_ML.CACHE_INVALID when the
            // DataFrame is analyzed or run, as it caches no such model. (The Rust API rejects
            // the transform itself.) Its requests build the relation of `df`, as its input, and
            // count its levels for the depth bound, as PySpark's `TransformerRelation`; the
            // transform is of the placeholder of `df`, which builds nothing of it.
            let placeholder = DataFrame::from_sent_relation(session, df.placeholder_relation());
            Ok(spark_connect::ml::transform_without_owner(
                df,
                model.build_ml_relation(&placeholder).to_pyerr()?,
            ))
        } else {
            // Of the plan of `df`, which the transform is built over, and of the summary datasets
            // that the copy of the model holds (see `ModelCore::transform_job`).
            let parts = df.held_parts().into_iter().chain(model.held_parts());
            let _in_use = crate::gc::in_use_of_values(py, parts);
            crate::gc::run_detached(py, crate::gc::take_counting(), || {
                model.transform(df).map_err(Box::new)
            })
            .to_pyerr()
        }
    }
}
