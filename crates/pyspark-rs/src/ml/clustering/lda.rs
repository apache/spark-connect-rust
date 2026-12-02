// SPDX-License-Identifier: Apache-2.0
//! Latent Dirichlet allocation estimator and its local and distributed models.
use super::*;
use crate::ml::object::ModelObject;
use crate::ml::persistence::{PyMLReader, PyMLWriter};
use spark_connect::ml::LDA;

/// Native LDA backed by Spark Connect's JVM ML API.
#[pyclass(subclass, name = "LDA", module = "pyspark.ml.connect.clustering")]
pub struct PyLDA {
    inner: LDA,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
}

const LDA_PARAMS: &[(&str, Kind)] = &[
    ("featuresCol", Kind::Str),
    ("maxIter", Kind::Int),
    ("seed", Kind::Int),
    ("checkpointInterval", Kind::Int),
    ("k", Kind::Int),
    ("optimizer", Kind::Str),
    ("learningOffset", Kind::Float),
    ("learningDecay", Kind::Float),
    ("subsamplingRate", Kind::Float),
    ("optimizeDocConcentration", Kind::Bool),
    ("docConcentration", Kind::FloatList),
    ("topicConcentration", Kind::Float),
    ("topicDistributionCol", Kind::Str),
    ("keepLastCheckpoint", Kind::Bool),
];

native_pymethods! {
    PyLDA;
    jvm: "org.apache.spark.ml.clustering.LDA", op: Estimator;
    params: [
        "checkpointInterval" => (
            "getCheckpointInterval",
            get_checkpoint_interval,
            param_checkpoint_interval
        ),
        "docConcentration" => (
            "getDocConcentration",
            get_doc_concentration,
            param_doc_concentration
        ),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "k" => ("getK", get_k, param_k),
        "keepLastCheckpoint" => (
            "getKeepLastCheckpoint",
            get_keep_last_checkpoint,
            param_keep_last_checkpoint
        ),
        "learningDecay" => ("getLearningDecay", get_learning_decay, param_learning_decay),
        "learningOffset" => ("getLearningOffset", get_learning_offset, param_learning_offset),
        "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
        "optimizeDocConcentration" => (
            "getOptimizeDocConcentration",
            get_optimize_doc_concentration,
            param_optimize_doc_concentration
        ),
        "optimizer" => ("getOptimizer", get_optimizer, param_optimizer),
        "seed" => ("getSeed", get_seed, param_seed),
        "subsamplingRate" => ("getSubsamplingRate", get_subsampling_rate, param_subsampling_rate),
        "topicConcentration" => (
            "getTopicConcentration",
            get_topic_concentration,
            param_topic_concentration
        ),
        "topicDistributionCol" => (
            "getTopicDistributionCol",
            get_topic_distribution_col,
            param_topic_distribution_col
        ),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, featuresCol='features', maxIter=20, seed=None, checkpointInterval=10, k=10, optimizer='online', learningOffset=1024.0, learningDecay=0.51, subsamplingRate=0.05, optimizeDocConcentration=True, docConcentration=None, topicConcentration=None, topicDistributionCol='topicDistribution', keepLastCheckpoint=True)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: LDA::new(),
            unsendable: Vec::new(),
            own_defaults: Vec::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(&mut this, "LDA", &[], LDA_PARAMS, args, kwargs)?;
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
        text_signature = "(self, *, featuresCol='features', maxIter=20, seed=None, checkpointInterval=10, k=10, optimizer='online', learningOffset=1024.0, learningDecay=0.51, subsamplingRate=0.05, optimizeDocConcentration=True, docConcentration=None, topicConcentration=None, topicDistributionCol='topicDistribution', keepLastCheckpoint=True)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(slf, "LDA", LDA_PARAMS, args, kwargs)
    }

    #[pyo3(name = "setFeaturesCol")]
    fn set_feature_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "featuresCol", Kind::Str, value)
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

    #[pyo3(name = "setCheckpointInterval")]
    fn set_checkpoint_interval<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "checkpointInterval", Kind::Int, value)
    }

    #[pyo3(name = "setK")]
    fn set_k<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "k", Kind::Int, value)
    }

    #[pyo3(name = "setOptimizer")]
    fn set_optimizer<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "optimizer", Kind::Str, value)
    }

    #[pyo3(name = "setLearningOffset")]
    fn set_learning_offset<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "learningOffset", Kind::Float, value)
    }

    #[pyo3(name = "setLearningDecay")]
    fn set_learning_decay<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "learningDecay", Kind::Float, value)
    }

    #[pyo3(name = "setSubsamplingRate")]
    fn set_subsampling_rate<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "subsamplingRate", Kind::Float, value)
    }

    #[pyo3(name = "setOptimizeDocConcentration")]
    fn set_optimize_doc_concentration<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "optimizeDocConcentration", Kind::Bool, value)
    }

    #[pyo3(name = "setDocConcentration")]
    fn set_doc_concentration<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "docConcentration", Kind::FloatList, value)
    }

    #[pyo3(name = "setTopicConcentration")]
    fn set_topic_concentration<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "topicConcentration", Kind::Float, value)
    }

    #[pyo3(name = "setTopicDistributionCol")]
    fn set_topic_distribution_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "topicDistributionCol", Kind::Str, value)
    }

    #[pyo3(name = "setKeepLastCheckpoint")]
    fn set_keep_last_checkpoint<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "keepLastCheckpoint", Kind::Bool, value)
    }

    /// The model of a fit, as PySpark's `LDA._create_model`: a DistributedLDAModel of the optimizer
    /// "em", else a LocalLDAModel. Neither has a training summary.
    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyLDAModel>>> {
        // The model of the base class, of the `make` of the subclass, of which `Fitted` makes the
        // object of the subclass.
        fit_with(slf, dataset, params, || {
            if slf.try_borrow()?.inner.optimizer() == "em" {
                return fit_native_model(slf, dataset, |py, model, df| {
                    PyDistributedLDAModel::fitted(
                        py,
                        model,
                        df,
                        object::SummaryDataset::None,
                    )
                });
            }
            fit_native_model(slf, dataset, |py, model, df| {
                PyLocalLDAModel::fitted(py, model, df, object::SummaryDataset::None)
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

impl params_api::NativeInstance for PyLDA {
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

native!(PyLDA => LDA { defaults: own_defaults });

native_model! {
    PyLDAModel = "LDAModel" in "pyspark.ml.connect.clustering", base,
        jvm: "org.apache.spark.ml.clustering.LDAModel";
    params: [
        "checkpointInterval" => (
            "getCheckpointInterval",
            get_checkpoint_interval,
            param_checkpoint_interval
        ),
        "docConcentration" => (
            "getDocConcentration",
            get_doc_concentration,
            param_doc_concentration
        ),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "k" => ("getK", get_k, param_k),
        "keepLastCheckpoint" => (
            "getKeepLastCheckpoint",
            get_keep_last_checkpoint,
            param_keep_last_checkpoint
        ),
        "learningDecay" => ("getLearningDecay", get_learning_decay, param_learning_decay),
        "learningOffset" => ("getLearningOffset", get_learning_offset, param_learning_offset),
        "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
        "optimizeDocConcentration" => (
            "getOptimizeDocConcentration",
            get_optimize_doc_concentration,
            param_optimize_doc_concentration
        ),
        "optimizer" => ("getOptimizer", get_optimizer, param_optimizer),
        "seed" => ("getSeed", get_seed, param_seed),
        "subsamplingRate" => ("getSubsamplingRate", get_subsampling_rate, param_subsampling_rate),
        "topicConcentration" => (
            "getTopicConcentration",
            get_topic_concentration,
            param_topic_concentration
        ),
        "topicDistributionCol" => (
            "getTopicDistributionCol",
            get_topic_distribution_col,
            param_topic_distribution_col
        ),
    ];
    setters: [
        "setFeaturesCol" => (set_features_col, "featuresCol"),
        "setSeed" => (set_seed, "seed"),
        "setTopicDistributionCol" => (set_topic_distribution_col, "topicDistributionCol"),
    ];
    properties: [];
    methods: [
        "estimatedDocConcentration" => (
            estimated_doc_concentration,
            "estimatedDocConcentration",
            ()
        ),
        "isDistributed" => (is_distributed, "isDistributed", ()),
        "logLikelihood" => (log_likelihood, "logLikelihood", (dataset)),
        "logPerplexity" => (log_perplexity, "logPerplexity", (dataset)),
        "topicsMatrix" => (topics_matrix, "topicsMatrix", ()),
        "vocabSize" => (vocab_size, "vocabSize", ()),
    ];
    relations: [];
    relation_methods: [
        "describeTopics" => (describe_topics, "describeTopics", "($self, maxTermsPerTopic=10)"),
    ];
    summary: None;
    cached: [];
}

/// A subclass `$ty` of PySpark's `LDAModel` (`LocalLDAModel`, `DistributedLDAModel`) and of the
/// JVM class `$jvm`, of the members of the base class [`PyLDAModel`], which holds the model, and
/// of PySpark's persistence of a model (`write`, `save`, `read`, `load`), which the base class
/// does not have, and of its own members `$body`. Its objects are made of the base's of a fit,
/// of a server-side object or of a read, whose copies are of the subclass.
macro_rules! lda_model {
    ($ty:ident = $name:literal, jvm: $jvm:literal; $($body:tt)*) => {
        #[pyclass(subclass, extends = PyLDAModel, name = $name, module = "pyspark.ml.connect.clustering")]
        pub struct $ty;

        // Of the helpers of `PyLDAModel`.
        impl $crate::ml::object::NativeClass for $ty {}

        impl $ty {
            /// The model of a fit (as `native_model!`'s `fitted`), of the base class, which
            /// [`PyLDAModel::into_object`] makes an object of this class of.
            fn fitted(
                py: Python<'_>,
                model: Box<dyn Model>,
                df: &DataFrame,
                summary: object::SummaryDataset,
            ) -> PyResult<PyLDAModel> {
                PyLDAModel::__fitted_with(py, model, df, summary, Self::__make)
            }

            /// The model of the server-side object that `object` gives of the uid of the model,
            /// of the constructor of its class and then of the object (as `native_model!`'s
            /// `of_constructor`).
            #[allow(dead_code)]
            fn of_constructor<'py>(
                py: Python<'py>,
                object: impl FnOnce(&str) -> PyResult<spark_connect::ml::MlRef>,
            ) -> PyResult<Bound<'py, Self>> {
                let class = crate::ml::object::public_class::<Self>(py)
                    .unwrap_or_else(|| py.get_type::<Self>());
                let model = class.call0()?.cast_into::<Self>()?;
                PyLDAModel::__bind_constructed(model.as_super(), object)?;
                Ok(model)
            }

            fn __from_read(
                py: Python<'_>,
                read: spark_connect::ml::ReadResult,
            ) -> PyResult<Py<PyAny>> {
                let base = PyLDAModel::__loaded_with(py, $jvm, $name, read, Self::__make)?;
                Ok(base.into_object(py)?.into_any())
            }

            /// The object of this class of the core `core`, as a copy makes it.
            fn __make(py: Python<'_>, core: object::ModelCore) -> PyResult<Py<PyLDAModel>> {
                let base = PyLDAModel { core, make: Self::__make };
                let this = crate::ml::object::new_py(py, PyClassInitializer::from(base).add_subclass(Self))?;
                Ok(this.into_bound(py).into_super().unbind())
            }
        }

        #[pymethods]
        impl $ty {
            /// Initialize the concrete model with the same constructor semantics as LDAModel.
            #[new]
            #[pyo3(signature = (java_model=None))]
            fn __new__(
                py: Python<'_>,
                java_model: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<PyClassInitializer<Self>> {
                let core = object::ModelCore::from_java_model::<Self>(py, $jvm, $name, java_model)?;
                let base = PyLDAModel { core, make: Self::__make };
                Ok(PyClassInitializer::from(base).add_subclass(Self))
            }

            fn write(slf: &Bound<'_, Self>) -> PyResult<Py<PyMLWriter>> {
                let writer = slf.as_super().try_borrow()?.core.writer(slf.py())?;
                writer.object_of(slf.as_any())
            }

            fn save(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<()> {
                slf.call_method0("write")?.call_method1("save", (path,))?;
                Ok(())
            }

            #[classmethod]
            fn read(cls: &Bound<'_, pyo3::types::PyType>) -> PyResult<Py<PyMLReader>> {
                let reader = PyMLReader::of_class::<$ty>(
                    cls,
                    $jvm,
                    spark_connect::ml::OperatorType::Model,
                    <$ty>::__from_read,
                )?;
                reader.object_of(cls.as_any())
            }

            #[classmethod]
            fn load(
        cls: &Bound<'_, pyo3::types::PyType>,
        path: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
                Ok(cls.call_method0("read")?.call_method1("load", (path,))?.unbind())
            }

            $($body)*
        }
    };
}

/// The LocalLDAModel that `DistributedLDAModel.toLocal` returns, of the server's object of the
/// model of `target`, as PySpark's `LocalLDAModel(RemoteModelRef(...))`: of the constructor of the
/// class, of a fresh uid and no params. The cache of `functools.cache` is kept by the model (see
/// [`object::ModelCore::cached_of`]).
fn local_model_of_distributed(
    py: Python<'_>,
    target: spark_connect::ml::MlTarget,
) -> PyResult<Py<PyAny>> {
    let object = object::fetch_py(py, &target, "toLocal", &[])?
        .into_object()
        .to_pyerr()?;
    Ok(PyLocalLDAModel::of_constructor(py, |_| Ok(object))?
        .into_any()
        .unbind())
}

lda_model! {
    PyLocalLDAModel = "LocalLDAModel", jvm: "org.apache.spark.ml.clustering.LocalLDAModel";
}

lda_model! {
    PyDistributedLDAModel = "DistributedLDAModel",
        jvm: "org.apache.spark.ml.clustering.DistributedLDAModel";

    /// The LocalLDAModel of the model, as `DistributedLDAModel.toLocal`, a method of
    /// `functools.cache`: made once per object, which a copy does not share.
    #[pyo3(name = "toLocal")]
    fn to_local(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        object::ModelCore::cached_of(
            slf.as_super(),
            |base| &base.core,
            true,
            "toLocal",
            local_model_of_distributed,
        )
    }

    /// The log likelihood of the training set, as `DistributedLDAModel.trainingLogLikelihood`.
    #[pyo3(name = "trainingLogLikelihood")]
    fn training_log_likelihood(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let target = slf.as_super().try_borrow()?.core.target()?;
        let out = object::fetch_py(py, &target, "trainingLogLikelihood", &[])?;
        object::fetch_output_to_py(py, out)
    }

    /// The log probability of the current parameter estimate, as `DistributedLDAModel.logPrior`.
    #[pyo3(name = "logPrior")]
    fn log_prior(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let target = slf.as_super().try_borrow()?.core.target()?;
        let out = object::fetch_py(py, &target, "logPrior", &[])?;
        object::fetch_output_to_py(py, out)
    }

    /// The checkpoint files of the training, as `DistributedLDAModel.getCheckpointFiles`.
    #[pyo3(name = "getCheckpointFiles")]
    fn get_checkpoint_files(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let target = slf.as_super().try_borrow()?.core.target()?;
        let out = object::fetch_py(py, &target, "getCheckpointFiles", &[])?;
        object::fetch_output_to_py(py, out)
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyLDA>(m)?;
    object::register_class::<PyLDAModel>(m)?;
    object::register_class::<PyLocalLDAModel>(m)?;
    object::register_class::<PyDistributedLDAModel>(m)?;
    Ok(())
}
