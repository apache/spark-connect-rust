// SPDX-License-Identifier: Apache-2.0
//! Power iteration clustering and its graph assignment and persistence operations.
use super::*;
use spark_connect::ml::PowerIterationClustering;

/// Native PowerIterationClustering backed by Spark Connect's JVM ML API. It is not an estimator:
/// `assignClusters` runs the algorithm, and it saves as PySpark's
/// `PowerIterationClusteringWrapper` transformer, of its uid.
#[pyclass(
    subclass,
    name = "PowerIterationClustering",
    module = "pyspark.ml.connect.clustering"
)]
pub struct PyPowerIterationClustering {
    inner: PowerIterationClustering,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
    uid: String,
}

const POWER_ITERATION_CLUSTERING_PARAMS: &[(&str, Kind)] = &[
    ("k", Kind::Int),
    ("maxIter", Kind::Int),
    ("initMode", Kind::Str),
    ("srcCol", Kind::Str),
    ("dstCol", Kind::Str),
    ("weightCol", Kind::Str),
];

native_pymethods! {
    PyPowerIterationClustering;
    jvm: "org.apache.spark.ml.clustering.PowerIterationClusteringWrapper", op: Transformer;
    params: [
        "dstCol" => ("getDstCol", get_dst_col, param_dst_col),
        "initMode" => ("getInitMode", get_init_mode, param_init_mode),
        "k" => ("getK", get_k, param_k),
        "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
        "srcCol" => ("getSrcCol", get_src_col, param_src_col),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, k=2, maxIter=20, initMode='random', srcCol='src', dstCol='dst', weightCol=None)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: PowerIterationClustering::new(),
            unsendable: Vec::new(),
            own_defaults: Vec::new(),
            gc_ready: crate::gc::GcReady::new(),
            uid: spark_connect::ml::MlOperator::new(
                "org.apache.spark.ml.clustering.PowerIterationClustering",
                spark_connect::ml::OperatorType::Transformer,
            )
            .uid,
        };
        init_params(
            &mut this,
            "PowerIterationClustering",
            &[],
            POWER_ITERATION_CLUSTERING_PARAMS,
            args,
            kwargs,
        )?;
        Ok(this)
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        if !self.gc_ready.get() {
            return Ok(());
        }
        params_api::visit_values(&self.own_defaults, &visit)
    }

    fn __clear__(&mut self) {
        if self.gc_ready.get() {
            self.own_defaults.clear();
        }
    }

    #[pyo3(
        name = "setParams",
        signature = (*args, **kwargs),
        text_signature = "(self, *, k=2, maxIter=20, initMode='random', srcCol='src', dstCol='dst', weightCol=None)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(
            slf,
            "PowerIterationClustering",
            POWER_ITERATION_CLUSTERING_PARAMS,
            args,
            kwargs,
        )
    }

    #[pyo3(name = "setK")]
    fn set_k<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "k", Kind::Int, value)
    }

    #[pyo3(name = "setMaxIter")]
    fn set_max_iter<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxIter", Kind::Int, value)
    }

    #[pyo3(name = "setInitMode")]
    fn set_init_mode<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "initMode", Kind::Str, value)
    }

    #[pyo3(name = "setSrcCol")]
    fn set_src_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "srcCol", Kind::Str, value)
    }

    #[pyo3(name = "setDstCol")]
    fn set_dst_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "dstCol", Kind::Str, value)
    }

    #[pyo3(name = "setWeightCol")]
    fn set_weight_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "weightCol", Kind::Str, value)
    }

    /// As PySpark's `assignClusters`, a helper call (`invoke_helper_relation`) of the dataset and
    /// the params: of the active session of the thread, whose absence is the AssertionError of its
    /// `assert`, and of the dataset as `serialize` sends it, a DataFrame as its relation and
    /// another value as a literal, which the server rejects when the result is analyzed or
    /// collected (a value that cannot be one raises PySpark's error of its conversion).
    #[pyo3(name = "assignClusters")]
    fn assign_clusters(slf: &Bound<'_, Self>, dataset: &Bound<'_, PyAny>) -> PyResult<crate::dataframe::NewDataFrame> {
        let py = slf.py();
        if let Some(class) = object::public_class::<Self>(py) {
            if slf.is_instance(&class)? && slf.getattr("_java_obj")?.is_none() {
                return Err(pyo3::exceptions::PyAssertionError::new_err(()));
            }
        }
        // PySpark calls the individual getters, including Python subclass overrides, before
        // asking for the active session and serializing the arguments to the helper.
        let mut values = Vec::with_capacity(6);
        for getter in ["getK", "getMaxIter", "getInitMode", "getSrcCol", "getDstCol"] {
            values.push(slf.call_method0(getter)?);
        }
        let weight_col = slf.getattr("weightCol")?;
        values.push(if slf.call_method1("isDefined", (weight_col,))?.is_truthy()? {
            slf.call_method0("getWeightCol")?
        } else {
            pyo3::types::PyString::new(py, "").into_any()
        });
        let session = crate::session::active_session(py)
            .ok_or_else(|| pyo3::exceptions::PyAssertionError::new_err(()))?
            .borrow(py)
            .session
            .clone();
        let input = object::fetch_arg_of(dataset)?;
        let args = values.iter().map(object::fetch_arg_of).collect::<PyResult<Vec<_>>>()?;
        Ok(PyDataFrame::new(
            PowerIterationClustering::assign_clusters_with_args(&session, input, args).to_pyerr()?,
        ))
    }
}

impl params_api::NativeInstance for PyPowerIterationClustering {
    fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
        object::new_py(
            py,
            Self {
                inner: self.inner.clone(),
                unsendable: self.unsendable.clone(),
                own_defaults: params_api::clone_own_defaults(py, &self.own_defaults),
                gc_ready: crate::gc::GcReady::new(),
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

native!(PyPowerIterationClustering => PowerIterationClustering { defaults: own_defaults });

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyPowerIterationClustering>(m)?;
    Ok(())
}
