// SPDX-License-Identifier: Apache-2.0
//! Bisecting k-means estimator, fitted model and training summary.
use super::*;
use spark_connect::ml::BisectingKMeans;

/// Bisecting K-means fitted and cached by Spark Connect.
#[pyclass(
    subclass,
    name = "BisectingKMeans",
    module = "pyspark.ml.connect.clustering"
)]
pub struct PyBisectingKMeans {
    inner: BisectingKMeans,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
}

const BISECTING_KMEANS_PARAMS: &[(&str, Kind)] = &[
    ("featuresCol", Kind::Str),
    ("predictionCol", Kind::Str),
    ("maxIter", Kind::Int),
    ("seed", Kind::Int),
    ("k", Kind::Int),
    ("minDivisibleClusterSize", Kind::Float),
    ("distanceMeasure", Kind::Str),
    ("weightCol", Kind::Str),
];

native_pymethods! {
    PyBisectingKMeans;
    jvm: "org.apache.spark.ml.clustering.BisectingKMeans", op: Estimator;
    params: [
        "distanceMeasure" => ("getDistanceMeasure", get_distance_measure, param_distance_measure),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "k" => ("getK", get_k, param_k),
        "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
        "minDivisibleClusterSize" => (
            "getMinDivisibleClusterSize",
            get_min_divisible_cluster_size,
            param_min_divisible_cluster_size
        ),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "seed" => ("getSeed", get_seed, param_seed),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, featuresCol='features', predictionCol='prediction', maxIter=20, seed=None, k=4, minDivisibleClusterSize=1.0, distanceMeasure='euclidean', weightCol=None)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: BisectingKMeans::new(),
            unsendable: Vec::new(),
            own_defaults: Vec::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(
            &mut this,
            "BisectingKMeans",
            &[],
            BISECTING_KMEANS_PARAMS,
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
        text_signature = "(self, *, featuresCol='features', predictionCol='prediction', maxIter=20, seed=None, k=4, minDivisibleClusterSize=1.0, distanceMeasure='euclidean', weightCol=None)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(
            slf,
            "BisectingKMeans",
            BISECTING_KMEANS_PARAMS,
            args,
            kwargs,
        )
    }

    #[pyo3(name = "setFeaturesCol")]
    fn set_feature_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "featuresCol", Kind::Str, value)
    }

    #[pyo3(name = "setPredictionCol")]
    fn set_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "predictionCol", Kind::Str, value)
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

    #[pyo3(name = "setSeed")]
    fn set_seed<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "seed", Kind::Int, value)
    }

    #[pyo3(name = "setDistanceMeasure")]
    fn set_distance_measure<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "distanceMeasure", Kind::Str, value)
    }

    #[pyo3(name = "setWeightCol")]
    fn set_weight_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "weightCol", Kind::Str, value)
    }

    #[pyo3(name = "setMinDivisibleClusterSize")]
    fn set_min_divisible_cluster_size<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minDivisibleClusterSize", Kind::Float, value)
    }

    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyBisectingKMeansModel>>> {
        fit_with(slf, dataset, params, || {
            fit_native_model(slf, dataset, |py, model, df| {
                PyBisectingKMeansModel::fitted(
                    py,
                    model,
                    df,
                    object::SummaryDataset::Transformed,
                )
            })
        })
    }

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

impl params_api::NativeInstance for PyBisectingKMeans {
    fn duplicate(&self, py: Python<'_>) -> PyResult<Py<Self>> {
        object::new_py(
            py,
            Self {
                inner: self.inner.clone(),
                unsendable: self.unsendable.clone(),
                own_defaults: params_api::clone_own_defaults(py, &self.own_defaults),
                gc_ready: crate::gc::GcReady::new(),
            },
        )
    }

    fn uid(&self) -> String {
        Estimator::operator(&self.inner).uid.clone()
    }

    fn set_uid(&mut self, uid: &str) {
        Estimator::operator_mut(&mut self.inner).uid = uid.to_string();
    }
}

native!(PyBisectingKMeans => BisectingKMeans { defaults: own_defaults });

native_model! {
    PyBisectingKMeansModel = "BisectingKMeansModel" in "pyspark.ml.connect.clustering",
        jvm: "org.apache.spark.ml.clustering.BisectingKMeansModel";
    params: [
        "distanceMeasure" => ("getDistanceMeasure", get_distance_measure, param_distance_measure),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "k" => ("getK", get_k, param_k),
        "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
        "minDivisibleClusterSize" => (
            "getMinDivisibleClusterSize",
            get_min_divisible_cluster_size,
            param_min_divisible_cluster_size
        ),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "seed" => ("getSeed", get_seed, param_seed),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    setters: [
        "setFeaturesCol" => (set_features_col, "featuresCol"),
        "setPredictionCol" => (set_prediction_col, "predictionCol"),
    ];
    properties: [
        "numFeatures" => (num_features, "numFeatures"),
    ];
    methods: [
        "predict" => (predict, "predict", (value)),
    ];
    relations: [];
    relation_methods: [];
    summary: Some(bisecting_kmeans_summary);
    cached: [];

    /// The sum of the squared distances of the points of `dataset` to their cluster centers, as
    /// `BisectingKMeansModel.computeCost`: deprecated since 3.0.0, so it raises PySpark's
    /// FutureWarning first, attributed as PySpark's is, to the line of its `warnings.warn` in
    /// `pyspark.ml.clustering` (see `_native_classes._warn_as`), and then fetches the cost from
    /// the server.
    #[pyo3(name = "computeCost")]
    fn compute_cost(slf: &Bound<'_, Self>, dataset: Py<PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let pysparks = py
            .import("pyspark.ml.clustering")?
            .getattr("_upstream_bisecting_kmeans_compute_cost")?;
        py.import("pyspark.ml._native_classes")?.call_method1(
            "_warn_as",
            (
                pysparks,
                "Deprecated in 3.0.0. It will be removed in future versions. Use \
                 ClusteringEvaluator instead. You can also get the cost on the training \
                 dataset in the summary.",
                py.get_type::<pyo3::exceptions::PyFutureWarning>(),
            ),
        )?;
        let target = slf.try_borrow()?.core.target()?;
        let out = object::fetch_py(py, &target, "computeCost", &[dataset.into_bound(py)])?;
        object::fetch_output_to_py(py, out)
    }

    /// The cluster centers, as `BisectingKMeansModel.clusterCenters`: the rows of the server's
    /// `clusterCenterMatrix`, as NumPy arrays.
    #[pyo3(name = "clusterCenters")]
    fn cluster_centers(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let target = slf.try_borrow()?.core.target()?;
        let out = object::fetch_py(py, &target, "clusterCenterMatrix", &[])?;
        let matrix = object::fetch_output_to_py(py, out)?;
        let rows = matrix.bind(py).call_method0("toArray")?;
        Ok(PyList::new(py, rows.try_iter()?.collect::<PyResult<Vec<_>>>()?)?
            .into_any()
            .unbind())
    }

    /// The training summary of the fit, as `HasTrainingSummary.summary` over Spark Connect: the
    /// same object on every call, of a model that this client fitted, else PySpark's RuntimeError.
    #[getter]
    fn summary(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        slf.try_borrow()?.core.summary_object(slf.as_any(), bisecting_kmeans_summary)
    }

    /// Whether the model has a training summary, as `HasTrainingSummary.hasSummary` over Spark
    /// Connect: of a model that this client fitted, not of a loaded one.
    #[getter]
    #[pyo3(name = "hasSummary")]
    fn has_summary(&self) -> bool {
        self.core.summary.is_some()
    }
}

/// The training summary object of a BisectingKMeansModel, as `_summaryCls` makes it (of no fetch).
fn bisecting_kmeans_summary(
    py: Python<'_>,
    _model: &object::ModelCore,
    target: spark_connect::ml::MlTarget,
) -> PyResult<Py<PyAny>> {
    Ok(crate::ml::object::new_py(py, PyBisectingKMeansSummary::from(py, target))?.into_any())
}

native_summary! {
    PyBisectingKMeansSummary = "BisectingKMeansSummary" in "pyspark.ml.connect.clustering";
    properties: [
        "clusterSizes" => (cluster_sizes, "clusterSizes"),
        "featuresCol" => (features_col, "featuresCol"),
        "k" => (k, "k"),
        "numIter" => (num_iter, "numIter"),
        "predictionCol" => (prediction_col, "predictionCol"),
        "trainingCost" => (training_cost, "trainingCost"),
    ];
    methods: [];
    relations: [
        "cluster" => (cluster, "cluster"),
        "predictions" => (predictions, "predictions"),
    ];
    relation_methods: [];
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyBisectingKMeans>(m)?;
    object::register_class::<PyBisectingKMeansModel>(m)?;
    object::register_class::<PyBisectingKMeansSummary>(m)?;
    Ok(())
}
