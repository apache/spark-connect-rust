// SPDX-License-Identifier: Apache-2.0
//! Decision tree, random forest and gradient-boosted classifiers, fitted models and forest summaries.
use super::*;
use spark_connect::ml::{DecisionTreeClassifier, GBTClassifier, RandomForestClassifier};

/// Decision tree classifier fitted and cached by Spark Connect.
#[pyclass(
    subclass,
    name = "DecisionTreeClassifier",
    module = "pyspark.ml.connect.classification"
)]
pub struct PyDecisionTreeClassifier {
    inner: DecisionTreeClassifier,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
}

const DECISION_TREE_CLASSIFIER_PARAMS: &[(&str, Kind)] = &[
    ("featuresCol", Kind::Str),
    ("labelCol", Kind::Str),
    ("predictionCol", Kind::Str),
    ("probabilityCol", Kind::Str),
    ("rawPredictionCol", Kind::Str),
    ("maxDepth", Kind::Int),
    ("maxBins", Kind::Int),
    ("minInstancesPerNode", Kind::Int),
    ("minInfoGain", Kind::Float),
    ("pruneTree", Kind::Bool),
    ("maxMemoryInMB", Kind::Int),
    ("cacheNodeIds", Kind::Bool),
    ("checkpointInterval", Kind::Int),
    ("impurity", Kind::Str),
    ("seed", Kind::Int),
    ("leafCol", Kind::Str),
    ("minWeightFractionPerNode", Kind::Float),
    ("weightCol", Kind::Str),
];

native_pymethods! {
    PyDecisionTreeClassifier;
    jvm: "org.apache.spark.ml.classification.DecisionTreeClassifier", op: Estimator;
    params: [
        "cacheNodeIds" => ("getCacheNodeIds", get_cache_node_ids, param_cache_node_ids),
        "checkpointInterval" => (
            "getCheckpointInterval",
            get_checkpoint_interval,
            param_checkpoint_interval
        ),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "impurity" => ("getImpurity", get_impurity, param_impurity),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "leafCol" => ("getLeafCol", get_leaf_col, param_leaf_col),
        "maxBins" => ("getMaxBins", get_max_bins, param_max_bins),
        "maxDepth" => ("getMaxDepth", get_max_depth, param_max_depth),
        "maxMemoryInMB" => ("getMaxMemoryInMB", get_max_memory_in_mb, param_max_memory_in_mb),
        "minInfoGain" => ("getMinInfoGain", get_min_info_gain, param_min_info_gain),
        "minInstancesPerNode" => (
            "getMinInstancesPerNode",
            get_min_instances_per_node,
            param_min_instances_per_node
        ),
        "minWeightFractionPerNode" => (
            "getMinWeightFractionPerNode",
            get_min_weight_fraction_per_node,
            param_min_weight_fraction_per_node
        ),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "probabilityCol" => ("getProbabilityCol", get_probability_col, param_probability_col),
        "pruneTree" => ("getPruneTree", get_prune_tree, param_prune_tree),
        "rawPredictionCol" => (
            "getRawPredictionCol",
            get_raw_prediction_col,
            param_raw_prediction_col
        ),
        "seed" => ("getSeed", get_seed, param_seed),
        "thresholds" => ("getThresholds", get_thresholds, param_thresholds),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, featuresCol='features', labelCol='label', predictionCol='prediction', probabilityCol='probability', rawPredictionCol='rawPrediction', maxDepth=5, maxBins=32, minInstancesPerNode=1, minInfoGain=0.0, pruneTree=True, maxMemoryInMB=256, cacheNodeIds=False, checkpointInterval=10, impurity='gini', seed=None, weightCol=None, leafCol='', minWeightFractionPerNode=0.0)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: DecisionTreeClassifier::new(),
            unsendable: Vec::new(),
            own_defaults: Vec::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(
            &mut this,
            "DecisionTreeClassifier",
            &[],
            DECISION_TREE_CLASSIFIER_PARAMS,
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
        text_signature = "(self, *, featuresCol='features', labelCol='label', predictionCol='prediction', probabilityCol='probability', rawPredictionCol='rawPrediction', maxDepth=5, maxBins=32, minInstancesPerNode=1, minInfoGain=0.0, pruneTree=True, maxMemoryInMB=256, cacheNodeIds=False, checkpointInterval=10, impurity='gini', seed=None, weightCol=None, leafCol='', minWeightFractionPerNode=0.0)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(
            slf,
            "DecisionTreeClassifier",
            DECISION_TREE_CLASSIFIER_PARAMS,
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

    #[pyo3(name = "setLabelCol")]
    fn set_label_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "labelCol", Kind::Str, value)
    }

    #[pyo3(name = "setPredictionCol")]
    fn set_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "predictionCol", Kind::Str, value)
    }

    #[pyo3(name = "setProbabilityCol")]
    fn set_probability_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "probabilityCol", Kind::Str, value)
    }

    #[pyo3(name = "setRawPredictionCol")]
    fn set_raw_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "rawPredictionCol", Kind::Str, value)
    }

    #[pyo3(name = "setMaxDepth")]
    fn set_max_depth<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxDepth", Kind::Int, value)
    }

    #[pyo3(name = "setMaxBins")]
    fn set_max_bins<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxBins", Kind::Int, value)
    }

    #[pyo3(name = "setMinInstancesPerNode")]
    fn set_min_instances_per_node<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minInstancesPerNode", Kind::Int, value)
    }

    #[pyo3(name = "setMinInfoGain")]
    fn set_min_info_gain<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minInfoGain", Kind::Float, value)
    }

    #[pyo3(name = "setPruneTree")]
    fn set_prune_tree<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "pruneTree", Kind::Bool, value)
    }

    #[pyo3(name = "setMaxMemoryInMB")]
    fn set_max_memory_in_mb<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxMemoryInMB", Kind::Int, value)
    }

    #[pyo3(name = "setCacheNodeIds")]
    fn set_cache_node_ids<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "cacheNodeIds", Kind::Bool, value)
    }

    #[pyo3(name = "setCheckpointInterval")]
    fn set_checkpoint_interval<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "checkpointInterval", Kind::Int, value)
    }

    #[pyo3(name = "setImpurity")]
    fn set_impurity<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "impurity", Kind::Str, value)
    }

    #[pyo3(name = "setSeed")]
    fn set_seed<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "seed", Kind::Int, value)
    }

    #[pyo3(name = "setLeafCol")]
    fn set_leaf_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "leafCol", Kind::Str, value)
    }

    #[pyo3(name = "setMinWeightFractionPerNode")]
    fn set_min_weight_fraction_per_node<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minWeightFractionPerNode", Kind::Float, value)
    }

    #[pyo3(name = "setWeightCol")]
    fn set_weight_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "weightCol", Kind::Str, value)
    }

    #[pyo3(name = "setThresholds")]
    fn set_thresholds<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "thresholds", Kind::FloatList, value)
    }

    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyDecisionTreeClassificationModel>>> {
        fit_with(slf, dataset, params, || {
            fit_native_model(slf, dataset, |py, model, df| {
                PyDecisionTreeClassificationModel::fitted(
                    py,
                    model,
                    df,
                    object::SummaryDataset::None,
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

    /// The supportedImpurities of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedImpurities() -> Vec<&'static str> {
        vec!["entropy", "gini"]
    }
}

impl params_api::NativeInstance for PyDecisionTreeClassifier {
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

/// Gradient-boosted binary classifier fitted and cached by Spark Connect.
#[pyclass(
    subclass,
    name = "GBTClassifier",
    module = "pyspark.ml.connect.classification"
)]
pub struct PyGBTClassifier {
    inner: GBTClassifier,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
}

const GBT_CLASSIFIER_PARAMS: &[(&str, Kind)] = &[
    ("featuresCol", Kind::Str),
    ("labelCol", Kind::Str),
    ("predictionCol", Kind::Str),
    ("maxDepth", Kind::Int),
    ("maxBins", Kind::Int),
    ("minInstancesPerNode", Kind::Int),
    ("minInfoGain", Kind::Float),
    ("maxMemoryInMB", Kind::Int),
    ("cacheNodeIds", Kind::Bool),
    ("checkpointInterval", Kind::Int),
    ("lossType", Kind::Str),
    ("maxIter", Kind::Int),
    ("stepSize", Kind::Float),
    ("seed", Kind::Int),
    ("subsamplingRate", Kind::Float),
    ("impurity", Kind::Str),
    ("featureSubsetStrategy", Kind::Str),
    ("validationTol", Kind::Float),
    ("validationIndicatorCol", Kind::Str),
    ("leafCol", Kind::Str),
    ("minWeightFractionPerNode", Kind::Float),
    ("weightCol", Kind::Str),
];

native_pymethods! {
    PyGBTClassifier;
    jvm: "org.apache.spark.ml.classification.GBTClassifier", op: Estimator;
    params: [
        "cacheNodeIds" => ("getCacheNodeIds", get_cache_node_ids, param_cache_node_ids),
        "checkpointInterval" => (
            "getCheckpointInterval",
            get_checkpoint_interval,
            param_checkpoint_interval
        ),
        "featureSubsetStrategy" => (
            "getFeatureSubsetStrategy",
            get_feature_subset_strategy,
            param_feature_subset_strategy
        ),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "impurity" => ("getImpurity", get_impurity, param_impurity),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "leafCol" => ("getLeafCol", get_leaf_col, param_leaf_col),
        "lossType" => ("getLossType", get_loss_type, param_loss_type),
        "maxBins" => ("getMaxBins", get_max_bins, param_max_bins),
        "maxDepth" => ("getMaxDepth", get_max_depth, param_max_depth),
        "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
        "maxMemoryInMB" => ("getMaxMemoryInMB", get_max_memory_in_mb, param_max_memory_in_mb),
        "minInfoGain" => ("getMinInfoGain", get_min_info_gain, param_min_info_gain),
        "minInstancesPerNode" => (
            "getMinInstancesPerNode",
            get_min_instances_per_node,
            param_min_instances_per_node
        ),
        "minWeightFractionPerNode" => (
            "getMinWeightFractionPerNode",
            get_min_weight_fraction_per_node,
            param_min_weight_fraction_per_node
        ),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "probabilityCol" => ("getProbabilityCol", get_probability_col, param_probability_col),
        "rawPredictionCol" => (
            "getRawPredictionCol",
            get_raw_prediction_col,
            param_raw_prediction_col
        ),
        "seed" => ("getSeed", get_seed, param_seed),
        "stepSize" => ("getStepSize", get_step_size, param_step_size),
        "subsamplingRate" => ("getSubsamplingRate", get_subsampling_rate, param_subsampling_rate),
        "thresholds" => ("getThresholds", get_thresholds, param_thresholds),
        "validationIndicatorCol" => (
            "getValidationIndicatorCol",
            get_validation_indicator_col,
            param_validation_indicator_col
        ),
        "validationTol" => ("getValidationTol", get_validation_tol, param_validation_tol),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, featuresCol='features', labelCol='label', predictionCol='prediction', maxDepth=5, maxBins=32, minInstancesPerNode=1, minInfoGain=0.0, maxMemoryInMB=256, cacheNodeIds=False, checkpointInterval=10, lossType='logistic', maxIter=20, stepSize=0.1, seed=None, subsamplingRate=1.0, impurity='variance', featureSubsetStrategy='all', validationTol=0.01, validationIndicatorCol=None, leafCol='', minWeightFractionPerNode=0.0, weightCol=None)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: GBTClassifier::new(),
            unsendable: Vec::new(),
            own_defaults: Vec::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(
            &mut this,
            "GBTClassifier",
            &[],
            GBT_CLASSIFIER_PARAMS,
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
        text_signature = "(self, *, featuresCol='features', labelCol='label', predictionCol='prediction', maxDepth=5, maxBins=32, minInstancesPerNode=1, minInfoGain=0.0, maxMemoryInMB=256, cacheNodeIds=False, checkpointInterval=10, lossType='logistic', maxIter=20, stepSize=0.1, seed=None, subsamplingRate=1.0, impurity='variance', featureSubsetStrategy='all', validationTol=0.01, validationIndicatorCol=None, leafCol='', minWeightFractionPerNode=0.0, weightCol=None)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(slf, "GBTClassifier", GBT_CLASSIFIER_PARAMS, args, kwargs)
    }

    #[pyo3(name = "setFeaturesCol")]
    fn set_feature_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "featuresCol", Kind::Str, value)
    }

    #[pyo3(name = "setLabelCol")]
    fn set_label_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "labelCol", Kind::Str, value)
    }

    #[pyo3(name = "setPredictionCol")]
    fn set_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "predictionCol", Kind::Str, value)
    }

    #[pyo3(name = "setProbabilityCol")]
    fn set_probability_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "probabilityCol", Kind::Str, value)
    }

    #[pyo3(name = "setRawPredictionCol")]
    fn set_raw_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "rawPredictionCol", Kind::Str, value)
    }

    #[pyo3(name = "setMaxDepth")]
    fn set_max_depth<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxDepth", Kind::Int, value)
    }

    #[pyo3(name = "setMaxBins")]
    fn set_max_bins<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxBins", Kind::Int, value)
    }

    #[pyo3(name = "setMinInstancesPerNode")]
    fn set_min_instances_per_node<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minInstancesPerNode", Kind::Int, value)
    }

    #[pyo3(name = "setMinInfoGain")]
    fn set_min_info_gain<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minInfoGain", Kind::Float, value)
    }

    #[pyo3(name = "setMaxMemoryInMB")]
    fn set_max_memory_in_mb<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxMemoryInMB", Kind::Int, value)
    }

    #[pyo3(name = "setCacheNodeIds")]
    fn set_cache_node_ids<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "cacheNodeIds", Kind::Bool, value)
    }

    #[pyo3(name = "setCheckpointInterval")]
    fn set_checkpoint_interval<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "checkpointInterval", Kind::Int, value)
    }

    #[pyo3(name = "setImpurity")]
    fn set_impurity<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "impurity", Kind::Str, value)
    }

    #[pyo3(name = "setFeatureSubsetStrategy")]
    fn set_feature_subset_strategy<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "featureSubsetStrategy", Kind::Str, value)
    }

    #[pyo3(name = "setSeed")]
    fn set_seed<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "seed", Kind::Int, value)
    }

    #[pyo3(name = "setSubsamplingRate")]
    fn set_subsampling_rate<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "subsamplingRate", Kind::Float, value)
    }

    #[pyo3(name = "setLeafCol")]
    fn set_leaf_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "leafCol", Kind::Str, value)
    }

    #[pyo3(name = "setMinWeightFractionPerNode")]
    fn set_min_weight_fraction_per_node<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minWeightFractionPerNode", Kind::Float, value)
    }

    #[pyo3(name = "setWeightCol")]
    fn set_weight_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "weightCol", Kind::Str, value)
    }

    #[pyo3(name = "setThresholds")]
    fn set_thresholds<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "thresholds", Kind::FloatList, value)
    }

    #[pyo3(name = "setLossType")]
    fn set_loss_type<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "lossType", Kind::Str, value)
    }

    #[pyo3(name = "setMaxIter")]
    fn set_max_iter<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxIter", Kind::Int, value)
    }

    #[pyo3(name = "setStepSize")]
    fn set_step_size<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "stepSize", Kind::Float, value)
    }

    #[pyo3(name = "setValidationIndicatorCol")]
    fn set_validation_indicator_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "validationIndicatorCol", Kind::Str, value)
    }

    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyGBTClassificationModel>>> {
        fit_with(slf, dataset, params, || {
            fit_native_model(slf, dataset, |py, model, df| {
                PyGBTClassificationModel::fitted(
                    py,
                    model,
                    df,
                    object::SummaryDataset::None,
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

    /// The supportedFeatureSubsetStrategies of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedFeatureSubsetStrategies() -> Vec<&'static str> {
        vec!["auto", "all", "onethird", "sqrt", "log2"]
    }

    /// The supportedImpurities of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedImpurities() -> Vec<&'static str> {
        vec!["variance"]
    }

    /// The supportedLossTypes of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedLossTypes() -> Vec<&'static str> {
        vec!["logistic"]
    }
}

impl params_api::NativeInstance for PyGBTClassifier {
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

/// Random forest classifier fitted and cached by Spark Connect.
#[pyclass(
    subclass,
    name = "RandomForestClassifier",
    module = "pyspark.ml.connect.classification"
)]
pub struct PyRandomForestClassifier {
    inner: RandomForestClassifier,
    unsendable: Vec<&'static str>,
    own_defaults: params_api::OwnDefaults,
    gc_ready: crate::gc::GcReady,
}

const RANDOM_FOREST_PARAMS: &[(&str, Kind)] = &[
    ("featuresCol", Kind::Str),
    ("labelCol", Kind::Str),
    ("predictionCol", Kind::Str),
    ("probabilityCol", Kind::Str),
    ("rawPredictionCol", Kind::Str),
    ("maxDepth", Kind::Int),
    ("maxBins", Kind::Int),
    ("minInstancesPerNode", Kind::Int),
    ("minInfoGain", Kind::Float),
    ("pruneTree", Kind::Bool),
    ("maxMemoryInMB", Kind::Int),
    ("cacheNodeIds", Kind::Bool),
    ("checkpointInterval", Kind::Int),
    ("impurity", Kind::Str),
    ("numTrees", Kind::Int),
    ("featureSubsetStrategy", Kind::Str),
    ("seed", Kind::Int),
    ("subsamplingRate", Kind::Float),
    ("leafCol", Kind::Str),
    ("minWeightFractionPerNode", Kind::Float),
    ("weightCol", Kind::Str),
    ("bootstrap", Kind::Bool),
];

native_pymethods! {
    PyRandomForestClassifier;
    jvm: "org.apache.spark.ml.classification.RandomForestClassifier", op: Estimator;
    params: [
        "bootstrap" => ("getBootstrap", get_bootstrap, param_bootstrap),
        "cacheNodeIds" => ("getCacheNodeIds", get_cache_node_ids, param_cache_node_ids),
        "checkpointInterval" => (
            "getCheckpointInterval",
            get_checkpoint_interval,
            param_checkpoint_interval
        ),
        "featureSubsetStrategy" => (
            "getFeatureSubsetStrategy",
            get_feature_subset_strategy,
            param_feature_subset_strategy
        ),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "impurity" => ("getImpurity", get_impurity, param_impurity),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "leafCol" => ("getLeafCol", get_leaf_col, param_leaf_col),
        "maxBins" => ("getMaxBins", get_max_bins, param_max_bins),
        "maxDepth" => ("getMaxDepth", get_max_depth, param_max_depth),
        "maxMemoryInMB" => ("getMaxMemoryInMB", get_max_memory_in_mb, param_max_memory_in_mb),
        "minInfoGain" => ("getMinInfoGain", get_min_info_gain, param_min_info_gain),
        "minInstancesPerNode" => (
            "getMinInstancesPerNode",
            get_min_instances_per_node,
            param_min_instances_per_node
        ),
        "minWeightFractionPerNode" => (
            "getMinWeightFractionPerNode",
            get_min_weight_fraction_per_node,
            param_min_weight_fraction_per_node
        ),
        "numTrees" => ("getNumTrees", get_num_trees, param_num_trees),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "probabilityCol" => ("getProbabilityCol", get_probability_col, param_probability_col),
        "pruneTree" => ("getPruneTree", get_prune_tree, param_prune_tree),
        "rawPredictionCol" => (
            "getRawPredictionCol",
            get_raw_prediction_col,
            param_raw_prediction_col
        ),
        "seed" => ("getSeed", get_seed, param_seed),
        "subsamplingRate" => ("getSubsamplingRate", get_subsampling_rate, param_subsampling_rate),
        "thresholds" => ("getThresholds", get_thresholds, param_thresholds),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    #[new]
    #[pyo3(signature = (*args, **kwargs), text_signature = "(*, featuresCol='features', labelCol='label', predictionCol='prediction', probabilityCol='probability', rawPredictionCol='rawPrediction', maxDepth=5, maxBins=32, minInstancesPerNode=1, minInfoGain=0.0, pruneTree=True, maxMemoryInMB=256, cacheNodeIds=False, checkpointInterval=10, impurity='gini', numTrees=20, featureSubsetStrategy='auto', seed=None, subsamplingRate=1.0, leafCol='', minWeightFractionPerNode=0.0, weightCol=None, bootstrap=True)")]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut this = Self {
            inner: RandomForestClassifier::new(),
            unsendable: Vec::new(),
            own_defaults: Vec::new(),
            gc_ready: crate::gc::GcReady::new(),
        };
        init_params(
            &mut this,
            "RandomForestClassifier",
            &[],
            RANDOM_FOREST_PARAMS,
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
        text_signature = "(self, *, featuresCol='features', labelCol='label', predictionCol='prediction', probabilityCol='probability', rawPredictionCol='rawPrediction', maxDepth=5, maxBins=32, minInstancesPerNode=1, minInfoGain=0.0, pruneTree=True, maxMemoryInMB=256, cacheNodeIds=False, checkpointInterval=10, impurity='gini', numTrees=20, featureSubsetStrategy='auto', seed=None, subsamplingRate=1.0, leafCol='', minWeightFractionPerNode=0.0, weightCol=None, bootstrap=True)"
    )]
    fn set_params<'py>(
        slf: Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        set_params_of(
            slf,
            "RandomForestClassifier",
            RANDOM_FOREST_PARAMS,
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

    #[pyo3(name = "setLabelCol")]
    fn set_label_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "labelCol", Kind::Str, value)
    }

    #[pyo3(name = "setPredictionCol")]
    fn set_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "predictionCol", Kind::Str, value)
    }

    #[pyo3(name = "setProbabilityCol")]
    fn set_probability_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "probabilityCol", Kind::Str, value)
    }

    #[pyo3(name = "setRawPredictionCol")]
    fn set_raw_prediction_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "rawPredictionCol", Kind::Str, value)
    }

    #[pyo3(name = "setMaxDepth")]
    fn set_max_depth<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxDepth", Kind::Int, value)
    }

    #[pyo3(name = "setMaxBins")]
    fn set_max_bins<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxBins", Kind::Int, value)
    }

    #[pyo3(name = "setMinInstancesPerNode")]
    fn set_min_instances_per_node<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minInstancesPerNode", Kind::Int, value)
    }

    #[pyo3(name = "setMinInfoGain")]
    fn set_min_info_gain<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minInfoGain", Kind::Float, value)
    }

    #[pyo3(name = "setPruneTree")]
    fn set_prune_tree<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "pruneTree", Kind::Bool, value)
    }

    #[pyo3(name = "setMaxMemoryInMB")]
    fn set_max_memory_in_mb<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "maxMemoryInMB", Kind::Int, value)
    }

    #[pyo3(name = "setCacheNodeIds")]
    fn set_cache_node_ids<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "cacheNodeIds", Kind::Bool, value)
    }

    #[pyo3(name = "setCheckpointInterval")]
    fn set_checkpoint_interval<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "checkpointInterval", Kind::Int, value)
    }

    #[pyo3(name = "setImpurity")]
    fn set_impurity<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "impurity", Kind::Str, value)
    }

    #[pyo3(name = "setNumTrees")]
    fn set_num_trees<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "numTrees", Kind::Int, value)
    }

    #[pyo3(name = "setFeatureSubsetStrategy")]
    fn set_feature_subset_strategy<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "featureSubsetStrategy", Kind::Str, value)
    }

    #[pyo3(name = "setSeed")]
    fn set_seed<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "seed", Kind::Int, value)
    }

    #[pyo3(name = "setSubsamplingRate")]
    fn set_subsampling_rate<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "subsamplingRate", Kind::Float, value)
    }

    #[pyo3(name = "setLeafCol")]
    fn set_leaf_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "leafCol", Kind::Str, value)
    }

    #[pyo3(name = "setMinWeightFractionPerNode")]
    fn set_min_weight_fraction_per_node<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "minWeightFractionPerNode", Kind::Float, value)
    }

    #[pyo3(name = "setWeightCol")]
    fn set_weight_col<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "weightCol", Kind::Str, value)
    }

    #[pyo3(name = "setBootstrap")]
    fn set_bootstrap<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "bootstrap", Kind::Bool, value)
    }

    #[pyo3(name = "setThresholds")]
    fn set_thresholds<'py>(
        slf: Bound<'py, Self>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        set_param(slf, "thresholds", Kind::FloatList, value)
    }

    #[pyo3(signature = (dataset, params=None))]
    fn fit(
        slf: &Bound<'_, Self>,
        dataset: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Fitted<Py<PyRandomForestClassificationModel>>> {
        fit_with(slf, dataset, params, || {
            fit_native_model(slf, dataset, |py, model, df| {
                PyRandomForestClassificationModel::fitted(
                    py,
                    model,
                    df,
                    object::SummaryDataset::Train,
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

    /// The supportedFeatureSubsetStrategies of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedFeatureSubsetStrategies() -> Vec<&'static str> {
        vec!["auto", "all", "onethird", "sqrt", "log2"]
    }

    /// The supportedImpurities of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedImpurities() -> Vec<&'static str> {
        vec!["entropy", "gini"]
    }
}

impl params_api::NativeInstance for PyRandomForestClassifier {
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

native!(
    PyDecisionTreeClassifier => DecisionTreeClassifier { defaults: own_defaults },
    PyGBTClassifier => GBTClassifier { defaults: own_defaults },
    PyRandomForestClassifier => RandomForestClassifier { defaults: own_defaults },
);

/// The number of classes of the model of `target`, as its `numClasses` (a fetch).
fn fetch_num_classes(py: Python<'_>, target: &spark_connect::ml::MlTarget) -> PyResult<i64> {
    let out = object::fetch_py(py, target, "numClasses", &[])?;
    object::fetch_output_to_py(py, out)?.bind(py).extract()
}

/// The trees of a random forest, as PySpark's `trees` makes them: of the tree classifier's model
/// class, each of the constructor of the class and of its server-side object
/// (`DecisionTreeClassificationModel(RemoteModelRef(m))`).
fn random_forest_trees(py: Python<'_>, target: spark_connect::ml::MlTarget) -> PyResult<Py<PyAny>> {
    let objects = object::fetch_py(py, &target, "trees", &[])?
        .into_objects()
        .to_pyerr()?;
    let trees = objects
        .into_iter()
        .map(|object| {
            PyDecisionTreeClassificationModel::of_constructor(py, |_| Ok(object)).map(Bound::unbind)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, trees)?.into_any().unbind())
}

/// The trees of a gradient-boosted tree classifier, as PySpark's `trees` makes them: of the
/// regression tree model class, each of the constructor of the class and of its server-side
/// object (`DecisionTreeRegressionModel(RemoteModelRef(m))`).
fn gbt_trees(py: Python<'_>, target: spark_connect::ml::MlTarget) -> PyResult<Py<PyAny>> {
    let objects = object::fetch_py(py, &target, "trees", &[])?
        .into_objects()
        .to_pyerr()?;
    let trees = objects
        .into_iter()
        .map(|object| {
            crate::ml::regression_api::PyDecisionTreeRegressionModel::of_constructor(py, |_| {
                Ok(object)
            })
            .map(Bound::unbind)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, trees)?.into_any().unbind())
}

/// The training summary object of a random forest model, as its `_summaryCls` makes it: the
/// binary one of two classes or fewer, of the `numClasses` that the model fetches.
fn random_forest_training_summary(
    py: Python<'_>,
    model: &object::ModelCore,
    target: spark_connect::ml::MlTarget,
) -> PyResult<Py<PyAny>> {
    if fetch_num_classes(py, &model.target()?)? <= 2 {
        Ok(crate::ml::object::new_py(
            py,
            PyBinaryRandomForestClassificationTrainingSummary::from(py, target),
        )?
        .into_any())
    } else {
        Ok(crate::ml::object::new_py(
            py,
            PyRandomForestClassificationTrainingSummary::from(py, target),
        )?
        .into_any())
    }
}

native_model! {
    PyDecisionTreeClassificationModel = "DecisionTreeClassificationModel"
        in "pyspark.ml.connect.classification",
        jvm: "org.apache.spark.ml.classification.DecisionTreeClassificationModel";
    params: [
        "cacheNodeIds" => ("getCacheNodeIds", get_cache_node_ids, param_cache_node_ids),
        "checkpointInterval" => (
            "getCheckpointInterval",
            get_checkpoint_interval,
            param_checkpoint_interval
        ),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "impurity" => ("getImpurity", get_impurity, param_impurity),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "leafCol" => ("getLeafCol", get_leaf_col, param_leaf_col),
        "maxBins" => ("getMaxBins", get_max_bins, param_max_bins),
        "maxDepth" => ("getMaxDepth", get_max_depth, param_max_depth),
        "maxMemoryInMB" => ("getMaxMemoryInMB", get_max_memory_in_mb, param_max_memory_in_mb),
        "minInfoGain" => ("getMinInfoGain", get_min_info_gain, param_min_info_gain),
        "minInstancesPerNode" => (
            "getMinInstancesPerNode",
            get_min_instances_per_node,
            param_min_instances_per_node
        ),
        "minWeightFractionPerNode" => (
            "getMinWeightFractionPerNode",
            get_min_weight_fraction_per_node,
            param_min_weight_fraction_per_node
        ),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "probabilityCol" => ("getProbabilityCol", get_probability_col, param_probability_col),
        "pruneTree" => ("getPruneTree", get_prune_tree, param_prune_tree),
        "rawPredictionCol" => (
            "getRawPredictionCol",
            get_raw_prediction_col,
            param_raw_prediction_col
        ),
        "seed" => ("getSeed", get_seed, param_seed),
        "thresholds" => ("getThresholds", get_thresholds, param_thresholds),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    setters: [
        "setFeaturesCol" => (set_features_col, "featuresCol"),
        "setLeafCol" => (set_leaf_col, "leafCol"),
        "setPredictionCol" => (set_prediction_col, "predictionCol"),
        "setProbabilityCol" => (set_probability_col, "probabilityCol"),
        "setRawPredictionCol" => (set_raw_prediction_col, "rawPredictionCol"),
        "setThresholds" => (set_thresholds, "thresholds"),
    ];
    properties: [
        "depth" => (depth, "depth"),
        "featureImportances" => (feature_importances, "featureImportances"),
        "numClasses" => (num_classes, "numClasses"),
        "numFeatures" => (num_features, "numFeatures"),
        "numNodes" => (num_nodes, "numNodes"),
        "toDebugString" => (to_debug_string, "toDebugString"),
    ];
    methods: [
        "predict" => (predict, "predict", (value)),
        "predictLeaf" => (predict_leaf, "predictLeaf", (value)),
        "predictProbability" => (predict_probability, "predictProbability", (value)),
        "predictRaw" => (predict_raw, "predictRaw", (value)),
    ];
    relations: [];
    relation_methods: [];
    summary: None;
    cached: [];

    /// The supportedImpurities of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedImpurities() -> Vec<&'static str> {
        vec!["entropy", "gini"]
    }
}

native_model! {
    PyRandomForestClassificationModel = "RandomForestClassificationModel"
        in "pyspark.ml.connect.classification",
        jvm: "org.apache.spark.ml.classification.RandomForestClassificationModel";
    params: [
        "bootstrap" => ("getBootstrap", get_bootstrap, param_bootstrap),
        "cacheNodeIds" => ("getCacheNodeIds", get_cache_node_ids, param_cache_node_ids),
        "checkpointInterval" => (
            "getCheckpointInterval",
            get_checkpoint_interval,
            param_checkpoint_interval
        ),
        "featureSubsetStrategy" => (
            "getFeatureSubsetStrategy",
            get_feature_subset_strategy,
            param_feature_subset_strategy
        ),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "impurity" => ("getImpurity", get_impurity, param_impurity),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "leafCol" => ("getLeafCol", get_leaf_col, param_leaf_col),
        "maxBins" => ("getMaxBins", get_max_bins, param_max_bins),
        "maxDepth" => ("getMaxDepth", get_max_depth, param_max_depth),
        "maxMemoryInMB" => ("getMaxMemoryInMB", get_max_memory_in_mb, param_max_memory_in_mb),
        "minInfoGain" => ("getMinInfoGain", get_min_info_gain, param_min_info_gain),
        "minInstancesPerNode" => (
            "getMinInstancesPerNode",
            get_min_instances_per_node,
            param_min_instances_per_node
        ),
        "minWeightFractionPerNode" => (
            "getMinWeightFractionPerNode",
            get_min_weight_fraction_per_node,
            param_min_weight_fraction_per_node
        ),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "probabilityCol" => ("getProbabilityCol", get_probability_col, param_probability_col),
        "pruneTree" => ("getPruneTree", get_prune_tree, param_prune_tree),
        "rawPredictionCol" => (
            "getRawPredictionCol",
            get_raw_prediction_col,
            param_raw_prediction_col
        ),
        "seed" => ("getSeed", get_seed, param_seed),
        "subsamplingRate" => ("getSubsamplingRate", get_subsampling_rate, param_subsampling_rate),
        "thresholds" => ("getThresholds", get_thresholds, param_thresholds),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    params_only: ["numTrees" => num_trees];
    setters: [
        "setFeaturesCol" => (set_features_col, "featuresCol"),
        "setLeafCol" => (set_leaf_col, "leafCol"),
        "setPredictionCol" => (set_prediction_col, "predictionCol"),
        "setProbabilityCol" => (set_probability_col, "probabilityCol"),
        "setRawPredictionCol" => (set_raw_prediction_col, "rawPredictionCol"),
        "setThresholds" => (set_thresholds, "thresholds"),
    ];
    properties: [
        "featureImportances" => (feature_importances, "featureImportances"),
        "getNumTrees" => (get_num_trees, "getNumTrees"),
        "numClasses" => (num_classes, "numClasses"),
        "numFeatures" => (num_features, "numFeatures"),
        "toDebugString" => (to_debug_string, "toDebugString"),
        "totalNumNodes" => (total_num_nodes, "totalNumNodes"),
        "treeWeights" => (tree_weights, "treeWeights"),
    ];
    methods: [
        "predict" => (predict, "predict", (value)),
        "predictLeaf" => (predict_leaf, "predictLeaf", (value)),
        "predictProbability" => (predict_probability, "predictProbability", (value)),
        "predictRaw" => (predict_raw, "predictRaw", (value)),
    ];
    relations: [];
    relation_methods: [];
    summary: Some(random_forest_training_summary);
    cached: [ "trees" => (trees, random_forest_trees) ];

    /// The supportedFeatureSubsetStrategies of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedFeatureSubsetStrategies() -> Vec<&'static str> {
        vec!["auto", "all", "onethird", "sqrt", "log2"]
    }

    /// The supportedImpurities of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedImpurities() -> Vec<&'static str> {
        vec!["entropy", "gini"]
    }

    /// The training summary of the fit, as `HasTrainingSummary.summary` over Spark Connect: the
    /// same object on every call, of a model that this client fitted, else PySpark's RuntimeError.
    #[getter]
    fn summary(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let this = slf.try_borrow()?;
        this.core
            .summary_object(slf.as_any(), random_forest_training_summary)
    }

    /// Whether the model has a training summary, as `HasTrainingSummary.hasSummary` over Spark
    /// Connect: of a model that this client fitted, not of a loaded one.
    #[getter]
    #[pyo3(name = "hasSummary")]
    fn has_summary(&self) -> bool {
        self.core.summary.is_some()
    }

    /// The summary of the model on `dataset`, as `RandomForestClassificationModel.evaluate`: of
    /// the summary that the server returns of it, binary of two classes or fewer.
    fn evaluate(slf: &Bound<'_, Self>, dataset: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if dataset.extract::<PyRef<'_, PyDataFrame>>().is_err() {
            return Err(PyTypeError::new_err(format!(
                "dataset must be a DataFrame but got {}.",
                dataset.get_type()
            )));
        }
        let target = slf.try_borrow()?.core.target()?;
        let output = object::fetch_py(py, &target, "evaluate", std::slice::from_ref(dataset))?;
        let summary = spark_connect::ml::evaluated_summary(&target, output).to_pyerr()?;
        let object = if fetch_num_classes(py, &target)? <= 2 {
            crate::ml::object::new_py(py, PyBinaryRandomForestClassificationSummary::from(py, summary))?.into_any()
        } else {
            crate::ml::object::new_py(py, PyRandomForestClassificationSummary::from(py, summary))?.into_any()
        };
        crate::ml::object::evaluated(slf.as_any(), object)
    }
}

native_model! {
    PyGBTClassificationModel = "GBTClassificationModel" in "pyspark.ml.connect.classification",
        jvm: "org.apache.spark.ml.classification.GBTClassificationModel";
    params: [
        "cacheNodeIds" => ("getCacheNodeIds", get_cache_node_ids, param_cache_node_ids),
        "checkpointInterval" => (
            "getCheckpointInterval",
            get_checkpoint_interval,
            param_checkpoint_interval
        ),
        "featureSubsetStrategy" => (
            "getFeatureSubsetStrategy",
            get_feature_subset_strategy,
            param_feature_subset_strategy
        ),
        "featuresCol" => ("getFeaturesCol", get_features_col, param_features_col),
        "impurity" => ("getImpurity", get_impurity, param_impurity),
        "labelCol" => ("getLabelCol", get_label_col, param_label_col),
        "leafCol" => ("getLeafCol", get_leaf_col, param_leaf_col),
        "lossType" => ("getLossType", get_loss_type, param_loss_type),
        "maxBins" => ("getMaxBins", get_max_bins, param_max_bins),
        "maxDepth" => ("getMaxDepth", get_max_depth, param_max_depth),
        "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
        "maxMemoryInMB" => ("getMaxMemoryInMB", get_max_memory_in_mb, param_max_memory_in_mb),
        "minInfoGain" => ("getMinInfoGain", get_min_info_gain, param_min_info_gain),
        "minInstancesPerNode" => (
            "getMinInstancesPerNode",
            get_min_instances_per_node,
            param_min_instances_per_node
        ),
        "minWeightFractionPerNode" => (
            "getMinWeightFractionPerNode",
            get_min_weight_fraction_per_node,
            param_min_weight_fraction_per_node
        ),
        "predictionCol" => ("getPredictionCol", get_prediction_col, param_prediction_col),
        "probabilityCol" => ("getProbabilityCol", get_probability_col, param_probability_col),
        "rawPredictionCol" => (
            "getRawPredictionCol",
            get_raw_prediction_col,
            param_raw_prediction_col
        ),
        "seed" => ("getSeed", get_seed, param_seed),
        "stepSize" => ("getStepSize", get_step_size, param_step_size),
        "subsamplingRate" => ("getSubsamplingRate", get_subsampling_rate, param_subsampling_rate),
        "thresholds" => ("getThresholds", get_thresholds, param_thresholds),
        "validationIndicatorCol" => (
            "getValidationIndicatorCol",
            get_validation_indicator_col,
            param_validation_indicator_col
        ),
        "validationTol" => ("getValidationTol", get_validation_tol, param_validation_tol),
        "weightCol" => ("getWeightCol", get_weight_col, param_weight_col),
    ];
    setters: [
        "setFeaturesCol" => (set_features_col, "featuresCol"),
        "setLeafCol" => (set_leaf_col, "leafCol"),
        "setPredictionCol" => (set_prediction_col, "predictionCol"),
        "setProbabilityCol" => (set_probability_col, "probabilityCol"),
        "setRawPredictionCol" => (set_raw_prediction_col, "rawPredictionCol"),
        "setThresholds" => (set_thresholds, "thresholds"),
    ];
    properties: [
        "featureImportances" => (feature_importances, "featureImportances"),
        "getNumTrees" => (get_num_trees, "getNumTrees"),
        "numClasses" => (num_classes, "numClasses"),
        "numFeatures" => (num_features, "numFeatures"),
        "toDebugString" => (to_debug_string, "toDebugString"),
        "totalNumNodes" => (total_num_nodes, "totalNumNodes"),
        "treeWeights" => (tree_weights, "treeWeights"),
    ];
    methods: [
        "evaluateEachIteration" => (evaluate_each_iteration, "evaluateEachIteration", (dataset)),
        "predict" => (predict, "predict", (value)),
        "predictLeaf" => (predict_leaf, "predictLeaf", (value)),
        "predictProbability" => (predict_probability, "predictProbability", (value)),
        "predictRaw" => (predict_raw, "predictRaw", (value)),
    ];
    relations: [];
    relation_methods: [];
    summary: None;
    cached: [ "trees" => (trees, gbt_trees) ];

    /// The supportedFeatureSubsetStrategies of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedFeatureSubsetStrategies() -> Vec<&'static str> {
        vec!["auto", "all", "onethird", "sqrt", "log2"]
    }

    /// The supportedImpurities of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedImpurities() -> Vec<&'static str> {
        vec!["variance"]
    }

    /// The supportedLossTypes of the class, as PySpark's class attribute.
    #[classattr]
    #[allow(non_snake_case)]
    fn supportedLossTypes() -> Vec<&'static str> {
        vec!["logistic"]
    }
}

native_summary! {
    PyRandomForestClassificationSummary = "RandomForestClassificationSummary"
        in "pyspark.ml.connect.classification";
    properties: [
        "accuracy" => (accuracy, "accuracy"),
        "falsePositiveRateByLabel" => (false_positive_rate_by_label, "falsePositiveRateByLabel"),
        "labelCol" => (label_col, "labelCol"),
        "labels" => (labels, "labels"),
        "precisionByLabel" => (precision_by_label, "precisionByLabel"),
        "predictionCol" => (prediction_col, "predictionCol"),
        "recallByLabel" => (recall_by_label, "recallByLabel"),
        "truePositiveRateByLabel" => (true_positive_rate_by_label, "truePositiveRateByLabel"),
        "weightCol" => (weight_col, "weightCol"),
        "weightedFalsePositiveRate" => (weighted_false_positive_rate, "weightedFalsePositiveRate"),
        "weightedPrecision" => (weighted_precision, "weightedPrecision"),
        "weightedRecall" => (weighted_recall, "weightedRecall"),
        "weightedTruePositiveRate" => (weighted_true_positive_rate, "weightedTruePositiveRate"),
    ];
    methods: [
        "fMeasureByLabel" => (
            f_measure_by_label, "fMeasureByLabel", (beta = 1.0), "($self, beta=1.0)"
        ),
        "weightedFMeasure" => (
            weighted_f_measure, "weightedFMeasure", (beta = 1.0), "($self, beta=1.0)"
        ),
    ];
    relations: [
        "predictions" => (predictions, "predictions"),
    ];
    relation_methods: [];
}

native_summary! {
    PyRandomForestClassificationTrainingSummary =
        "RandomForestClassificationTrainingSummary" in "pyspark.ml.connect.classification"
        extends PyRandomForestClassificationSummary;
    properties: [
        "objectiveHistory" => (objective_history, "objectiveHistory"),
        "totalIterations" => (total_iterations, "totalIterations"),
    ];
    methods: [];
    relations: [];
    relation_methods: [];
}

native_summary! {
    PyBinaryRandomForestClassificationSummary =
        "BinaryRandomForestClassificationSummary" in "pyspark.ml.connect.classification"
        extends PyRandomForestClassificationSummary;
    properties: [
        "areaUnderROC" => (area_under_roc, "areaUnderROC"),
        "scoreCol" => (score_col, "scoreCol"),
    ];
    methods: [];
    relations: [
        "fMeasureByThreshold" => (f_measure_by_threshold, "fMeasureByThreshold"),
        "pr" => (pr, "pr"),
        "precisionByThreshold" => (precision_by_threshold, "precisionByThreshold"),
        "recallByThreshold" => (recall_by_threshold, "recallByThreshold"),
        "roc" => (roc, "roc"),
    ];
    relation_methods: [];
}

native_summary! {
    PyBinaryRandomForestClassificationTrainingSummary =
        "BinaryRandomForestClassificationTrainingSummary" in "pyspark.ml.connect.classification"
        extends PyBinaryRandomForestClassificationSummary;
    properties: [
        "objectiveHistory" => (objective_history, "objectiveHistory"),
        "totalIterations" => (total_iterations, "totalIterations"),
    ];
    methods: [];
    relations: [];
    relation_methods: [];
}

/// Register the typed classes of the family.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyDecisionTreeClassifier>(m)?;
    object::register_class::<PyRandomForestClassifier>(m)?;
    object::register_class::<PyGBTClassifier>(m)?;
    crate::ml::object::register_class::<PyDecisionTreeClassificationModel>(m)?;
    crate::ml::object::register_class::<PyRandomForestClassificationModel>(m)?;
    crate::ml::object::register_class::<PyGBTClassificationModel>(m)?;
    crate::ml::object::register_class::<PyRandomForestClassificationSummary>(m)?;
    crate::ml::object::register_class::<PyRandomForestClassificationTrainingSummary>(m)?;
    crate::ml::object::register_class::<PyBinaryRandomForestClassificationSummary>(m)?;
    crate::ml::object::register_class::<PyBinaryRandomForestClassificationTrainingSummary>(m)?;
    Ok(())
}
