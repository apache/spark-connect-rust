# SPDX-License-Identifier: Apache-2.0
"""The standard import delegates operations while preserving Python ML semantics."""

import copy
import os
import pickle
import subprocess
import sys

import pytest
from _evaluation_api_cases import EVALUATORS
from pyspark import _pyspark
from pyspark.ml import Estimator
from pyspark.ml.classification import (
    DecisionTreeClassificationModel,
    DecisionTreeClassifier,
    FMClassificationModel,
    FMClassifier,
    GBTClassificationModel,
    GBTClassifier,
    LinearSVC,
    LinearSVCModel,
    LogisticRegression,
    LogisticRegressionModel,
    MultilayerPerceptronClassificationModel,
    MultilayerPerceptronClassifier,
    NaiveBayes,
    NaiveBayesModel,
    RandomForestClassificationModel,
    RandomForestClassifier,
)
from pyspark.ml.clustering import (
    LDA,
    BisectingKMeans,
    BisectingKMeansModel,
    DistributedLDAModel,
    GaussianMixture,
    GaussianMixtureModel,
    KMeans,
    KMeansModel,
    LDAModel,
    LocalLDAModel,
    PowerIterationClustering,
)
from pyspark.ml.fpm import FPGrowth, FPGrowthModel, PrefixSpan
from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.ml.regression import (
    AFTSurvivalRegression,
    AFTSurvivalRegressionModel,
    DecisionTreeRegressionModel,
    DecisionTreeRegressor,
    FMRegressionModel,
    FMRegressor,
    GBTRegressionModel,
    GBTRegressor,
    GeneralizedLinearRegression,
    GeneralizedLinearRegressionModel,
    IsotonicRegression,
    IsotonicRegressionModel,
    LinearRegression,
    LinearRegressionModel,
    RandomForestRegressionModel,
    RandomForestRegressor,
)

_TREE_ESTIMATORS = (
    DecisionTreeClassifier, DecisionTreeRegressor, RandomForestClassifier, RandomForestRegressor,
    GBTClassifier, GBTRegressor,
)


def _model_name(estimator_cls):
    name = estimator_cls.__name__.replace("Classifier", "Classification").replace("Regressor", "Regression")
    return name + "Model"


@pytest.fixture(
    params=[
        LogisticRegression, LinearSVC, MultilayerPerceptronClassifier, LinearRegression,
        GeneralizedLinearRegression, AFTSurvivalRegression, FMRegressor, FMClassifier,
        KMeans, BisectingKMeans, GaussianMixture, LDA,
    ],
    ids=lambda cls: cls.__name__,
)
def estimator_cls(request):
    return request.param


@pytest.mark.parametrize(
    "first", ["standard", "compatibility"],
)
@pytest.mark.parametrize("persistence_first", ["read", "write"])
def test_public_classes_are_identical_in_either_import_order(first, persistence_first, estimator_cls):
    module = estimator_cls.__module__
    first_module = module if first == "standard" else module.replace("pyspark.ml.", "pyspark.ml.connect.")
    code = """
import importlib
import pickle
import sys
from pyspark import _pyspark
first, module, operation, name, model_name = sys.argv[1:]
importlib.import_module(first)
public = importlib.import_module(module)
estimator_cls = getattr(public, name)
estimator = estimator_cls(maxIter=3)
# Exercise persistence before importing the compatibility module explicitly.
getattr(estimator, operation)()
writer = estimator.write()
assert writer.overwrite() is writer and writer.shouldOverwrite
assert writer.option("example", "value") is writer
assert estimator_cls.read()._clazz is estimator_cls
legacy = importlib.import_module(module.replace("pyspark.ml.", "pyspark.ml.connect."))
reference = importlib.import_module(module.replace("pyspark.ml.", "pyspark.ml._upstream."))
model_cls = getattr(reference, model_name)
stem = model_name.removesuffix("Model")
summaries = {p + stem + s for p in ("", "Binary") for s in ("Summary", "TrainingSummary")}
for member in reference.__all__:
    ref = getattr(reference, member)
    if member == name or member in summaries or issubclass(ref, model_cls):
        cls = getattr(public, member)
        assert cls.__doc__ == ref.__doc__
        assert cls is getattr(legacy, member)
        assert cls.__module__ == module
        assert issubclass(cls, getattr(_pyspark, member))
        assert pickle.loads(pickle.dumps(cls)) is cls
"""
    subprocess.run(
        [sys.executable, "-c", code, first_module, module, persistence_first,
         estimator_cls.__name__, _model_name(estimator_cls)],
        env=dict(os.environ), check=True, capture_output=True, text=True,
    )


def test_params_copy_and_pickle_keep_the_standard_api(estimator_cls):
    estimator = estimator_cls(maxIter=3)
    assert isinstance(estimator, getattr(_pyspark, estimator_cls.__name__))
    assert estimator.fit.__func__ is Estimator.fit
    assert estimator.isSet(estimator.maxIter) and not estimator.isSet(estimator.featuresCol)
    assert estimator.getFeaturesCol() == "features"
    assert estimator.setParams(maxIter=5, featuresCol="input") is estimator
    assert estimator.getMaxIter() == 5 and estimator.getFeaturesCol() == "input"
    copied = estimator.copy({estimator.maxIter: 2})
    assert type(copied) is estimator_cls and copied.uid == estimator.uid
    assert copied.getMaxIter() == 2 and estimator.getMaxIter() == 5
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(estimator, protocol=protocol))
        assert type(restored) is estimator_cls
        assert restored.uid == estimator.uid and restored.getMaxIter() == 5
    assert type(copy.deepcopy(estimator)) is estimator_cls
    model_cls = getattr(sys.modules[estimator_cls.__module__], _model_name(estimator_cls))
    assert type(model_cls().copy()) is model_cls


def test_fit_dispatches_to_python_subclass_with_parameter_overrides(estimator_cls):
    calls = []
    dataset = object()

    class RecordingEstimator(estimator_cls):
        def _fit(self, frame):
            assert frame is dataset
            calls.append((type(self), self.uid, self.getMaxIter()))
            return self.getMaxIter()

    estimator = RecordingEstimator(maxIter=5)
    assert estimator.fit(dataset, {estimator.maxIter: 2}) == 2
    assert calls == [(RecordingEstimator, estimator.uid, 2)]
    assert estimator.getMaxIter() == 5
    assert estimator.fit(dataset, [{estimator.maxIter: 1}, {estimator.maxIter: 3}]) == [1, 3]
    assert type(estimator.copy()) is RecordingEstimator


@pytest.mark.parametrize("kind", ["read", "write"])
@pytest.mark.parametrize("standard_import_first", [False, True])
def test_pickled_readers_and_writers_initialize_in_a_fresh_process(
    kind, standard_import_first, estimator_cls,
):
    import base64
    import json

    estimator = estimator_cls(maxIter=5)
    value = getattr(estimator, kind)()
    payloads = [
        base64.b64encode(pickle.dumps(value, protocol)).decode("ascii")
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
    ]
    code = r"""
import base64
import json
import pickle
import sys
if STANDARD_IMPORT_FIRST:
    from pyspark.ml.classification import LogisticRegression
assert "pyspark.ml.connect" not in sys.modules
for payload in json.loads(sys.argv[1]):
    restored = pickle.loads(base64.b64decode(payload))
    assert restored.session(None) is restored
    if KIND == "write":
        assert restored.overwrite() is restored
        assert restored.option("test", "value") is restored
        assert restored._instance.getMaxIter() == 5
    else:
        from pyspark.ml.classification import LogisticRegression
        assert restored._clazz is LogisticRegression
"""
    code = code.replace("LogisticRegression", estimator_cls.__name__)
    code = code.replace("classification", estimator_cls.__module__.rsplit(".", 1)[1])
    code = code.replace("STANDARD_IMPORT_FIRST", repr(standard_import_first)).replace(
        "KIND", repr(kind)
    )
    subprocess.run([sys.executable, "-c", code, json.dumps(payloads)], check=True)


def test_standard_estimator_needs_no_optional_python_dependencies(estimator_cls):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies("""
import copy
import pickle
from pyspark import _pyspark
from pyspark.ml.classification import LogisticRegression
estimator = LogisticRegression(maxIter=3)
assert isinstance(estimator, _pyspark.LogisticRegression)
estimator.setFeaturesCol("input")
assert copy.deepcopy(estimator).getFeaturesCol() == "input"
assert pickle.loads(pickle.dumps(estimator)).getMaxIter() == 3
assert estimator.write().overwrite().shouldOverwrite
assert LogisticRegression.read()._clazz is LogisticRegression
""".replace("LogisticRegression", estimator_cls.__name__).replace(
        "classification", estimator_cls.__module__.rsplit(".", 1)[1],
    ))


def _assert_native_params_match(instance):
    # Read the native state directly; Python getters would hide a stale Rust snapshot.
    values, defaults = _pyspark._ml_params(instance)
    assert values == {p.name: v for p, v in instance._paramMap.items()}
    assert defaults == {p.name: v for p, v in instance._defaultParamMap.items()}
    assert _pyspark._ml_uid(instance) == instance.uid


def test_constructor_and_parameter_mutations_update_native_estimator_immediately(estimator_cls):
    estimator = estimator_cls(maxIter=3, featuresCol="input")
    _assert_native_params_match(estimator)
    assert estimator.setMaxIter(20) is estimator
    _assert_native_params_match(estimator)
    assert estimator.setParams(maxIter=21, featuresCol="new_input") is estimator
    _assert_native_params_match(estimator)
    assert estimator.set(estimator.maxIter, 22) is None
    _assert_native_params_match(estimator)
    assert estimator._setDefault(maxIter=23) is estimator
    _assert_native_params_match(estimator)
    assert estimator.clear(estimator.maxIter) is None
    _assert_native_params_match(estimator)
    assert estimator._resetUid("eager_classifier") is estimator
    _assert_native_params_match(estimator)


@pytest.mark.parametrize(
    "cls", [LogisticRegression, LogisticRegressionModel, LinearSVC, LinearSVCModel],
)
def test_model_and_estimator_threshold_setters_update_native_params(cls):
    instance = cls()
    _assert_native_params_match(instance)
    assert instance.setPredictionCol("predicted") is instance
    _assert_native_params_match(instance)
    assert instance.setThreshold(0.3) is instance
    _assert_native_params_match(instance)
    if cls in (LogisticRegression, LogisticRegressionModel):
        assert instance.setThresholds([0.7, 0.3]) is instance
    else:
        assert instance.setThreshold(-0.3) is instance
    _assert_native_params_match(instance)
    # Python Params accepts None; synchronization must retain its deferred validation.
    assert instance.setFeaturesCol(None) is instance
    _assert_native_params_match(instance)


def test_partial_mutation_keeps_native_state_and_original_conversion_error(estimator_cls):
    estimator = estimator_cls(maxIter=3, featuresCol="input")
    with pytest.raises(TypeError, match='Invalid param value given for param "featuresCol"'):
        estimator._set(maxIter=9, featuresCol=object())
    assert estimator.getMaxIter() == 9 and estimator.getFeaturesCol() == "input"
    _assert_native_params_match(estimator)
    with pytest.raises(TypeError, match='Invalid default param value given for param "featuresCol"'):
        estimator._setDefault(maxIter=8, featuresCol=object())
    _assert_native_params_match(estimator)


@pytest.mark.parametrize(
    "cls", [
        LogisticRegression, LogisticRegressionModel, LinearSVC, LinearSVCModel,
        MultilayerPerceptronClassifier, MultilayerPerceptronClassificationModel,
        NaiveBayes, NaiveBayesModel, LinearRegression, LinearRegressionModel,
        GeneralizedLinearRegression, GeneralizedLinearRegressionModel,
        AFTSurvivalRegression, AFTSurvivalRegressionModel,
        FMRegressor, FMRegressionModel, FMClassifier, FMClassificationModel,
        IsotonicRegression, IsotonicRegressionModel, FPGrowth, FPGrowthModel, ALS, ALSModel,
        KMeans, KMeansModel,
        BisectingKMeans, BisectingKMeansModel, GaussianMixture, GaussianMixtureModel,
        DecisionTreeRegressor, DecisionTreeRegressionModel,
        DecisionTreeClassifier, DecisionTreeClassificationModel,
        RandomForestClassifier, RandomForestClassificationModel,
        RandomForestRegressor, RandomForestRegressionModel,
        GBTClassifier, GBTClassificationModel, GBTRegressor, GBTRegressionModel,
    ],
)
def test_copies_and_restored_state_have_current_native_params(cls):
    instance = cls().setPredictionCol("predicted")
    instance._setDefault(predictionCol="default_prediction")
    if cls in (
        RandomForestClassificationModel, RandomForestRegressionModel, GBTClassificationModel, GBTRegressionModel,
    ):
        # PySpark's Params.copy reads the cached trees while enumerating params, which
        # raises for a model with no server object. Fitted ensemble copies are covered live.
        with pytest.raises(AssertionError):
            instance.copy({instance.predictionCol: "copied_prediction"})
    else:
        overridden = instance.copy({instance.predictionCol: "copied_prediction"})
        assert overridden.getPredictionCol() == "copied_prediction"
        _assert_native_params_match(overridden)
    assert instance.getPredictionCol() == "predicted"
    for copied in (copy.copy(instance), copy.deepcopy(instance)):
        assert copied is not instance and copied.uid == instance.uid
        _assert_native_params_match(copied)
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        _assert_native_params_match(pickle.loads(pickle.dumps(instance, protocol=protocol)))
    _assert_native_params_match(instance)


def test_default_only_copy_values_updates_native_target(estimator_cls):
    source = estimator_cls()._setDefault(maxIter=41)
    assert not source._paramMap
    model_cls = getattr(sys.modules[estimator_cls.__module__], _model_name(estimator_cls))
    for target in (estimator_cls(), model_cls()):
        assert source._copyValues(target) is target
        assert target.getMaxIter() == 41
        _assert_native_params_match(target)
    _assert_native_params_match(source.copy())


def test_subclass_setters_and_fit_overrides_observe_current_native_params(estimator_cls):
    class RecordingEstimator(estimator_cls):
        def _set(self, **kwargs):
            result = super()._set(**kwargs)
            # During _copyValues, defaults are still being copied one by one.
            assert _pyspark._ml_params(self)[0] == {
                p.name: v for p, v in self._paramMap.items()
            }
            return result

        def _fit(self, dataset):
            _assert_native_params_match(self)
            return self.getMaxIter()

    estimator = RecordingEstimator(maxIter=3)
    assert estimator.fit(object(), {estimator.maxIter: 7}) == 7
    assert estimator.fit(object(), [{estimator.maxIter: 2}, {estimator.maxIter: 4}]) == [2, 4]
    assert estimator.getMaxIter() == 3
    _assert_native_params_match(estimator)


@pytest.mark.parametrize("first", ["pyspark.ml.evaluation", "pyspark.ml.connect.evaluation", "pyspark.ml.tuning"])
def test_evaluator_imports_without_optional_dependencies(first):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies(f"""
import importlib
import pickle
from pyspark import _pyspark
importlib.import_module({first!r})
from pyspark.ml import evaluation
from pyspark.ml.connect import evaluation as compat
for name in evaluation.__all__:
    cls = getattr(evaluation, name)
    assert cls is getattr(compat, name)
    if name != "Evaluator":
        assert issubclass(cls, getattr(_pyspark, name))
        assert cls.__module__ == evaluation.__name__
        assert pickle.loads(pickle.dumps(cls.read()))._clazz is cls
""")


@pytest.mark.parametrize("name", EVALUATORS)
def test_standard_evaluator_syncs_custom_defaults_copies_and_pickles(name):
    from pyspark.ml import evaluation

    cls = getattr(evaluation, name)
    evaluator = cls()
    evaluator._setDefault(metricName="custom_default")
    metric = EVALUATORS[name]["alt_metric"]
    copied = evaluator.copy({evaluator.metricName: metric})
    for obj in (evaluator, copied, pickle.loads(pickle.dumps(copied))):
        _assert_native_params_match(obj)
        assert obj._defaultParamMap[obj.metricName] == "custom_default" and obj.uid == evaluator.uid
    assert evaluator.getMetricName() == "custom_default" and not evaluator.isSet(evaluator.metricName)
    assert copied.getMetricName() == metric


def test_standard_evaluator_subclass_dispatches_on_the_parameter_copy():
    from pyspark.ml.evaluation import RegressionEvaluator

    class RecordingEvaluator(RegressionEvaluator):
        def _evaluate(self, dataset):
            assert _pyspark._ml_params(self)[0]["metricName"] == self.getMetricName()
            return self.getMetricName(), dataset

    evaluator = RecordingEvaluator(metricName="mae")
    result = evaluator.evaluate("input", {evaluator.metricName: "r2"})
    assert result == ("r2", "input") and evaluator.getMetricName() == "mae"


def test_direct_dictionary_mutations_still_sync_before_native_operations(estimator_cls):
    estimator = estimator_cls(maxIter=3)
    estimator._paramMap[estimator.maxIter] = 17
    assert _pyspark._ml_params(estimator)[0]["maxIter"] == 3
    estimator.write()
    _assert_native_params_match(estimator)


def test_eager_native_defaults_do_not_leak_reference_cycles(estimator_cls):
    import gc
    import weakref

    estimator = estimator_cls()
    estimator.maxIter.typeConverter = lambda value: value
    estimator._setDefault(maxIter=estimator)
    reference = weakref.ref(estimator)
    del estimator
    gc.collect()
    assert reference() is None


def test_generalized_regression_setters_update_native_family_link_and_columns():
    estimator = GeneralizedLinearRegression(
        family="poisson", link="log", weightCol="weight", offsetCol="offset",
    )
    _assert_native_params_match(estimator)
    estimator.setFamily("tweedie").setVariancePower(1.5).setLinkPower(0.0)
    _assert_native_params_match(estimator)
    estimator.setParams(family="gamma", link="inverse", linkPredictionCol="eta")
    _assert_native_params_match(estimator)
    estimator.setParams(link=None)
    _assert_native_params_match(estimator)
    model = GeneralizedLinearRegressionModel().setLinkPredictionCol("eta")
    _assert_native_params_match(model)


@pytest.mark.parametrize("cls", [AFTSurvivalRegression, AFTSurvivalRegressionModel])
def test_survival_setters_update_native_quantiles_and_columns(cls):
    instance = cls()
    _assert_native_params_match(instance)
    instance.setQuantileProbabilities([0.25, 0.5, 0.75]).setQuantilesCol("quantiles")
    _assert_native_params_match(instance)
    instance.clear(instance.quantileProbabilities)
    _assert_native_params_match(instance)
    instance.setQuantilesCol(None)
    _assert_native_params_match(instance)
    if cls is AFTSurvivalRegression:
        instance.setParams(censorCol="observed", quantileProbabilities=[0.1, 0.9])
        _assert_native_params_match(instance)
        instance.setCensorCol("censor").setMaxBlockSizeInMB(1.0)
        _assert_native_params_match(instance)


def test_kmeans_setters_update_native_params():
    estimator = KMeans(k=3, seed=7)
    estimator.setInitMode("random").setInitSteps(3).setDistanceMeasure("cosine")
    _assert_native_params_match(estimator)
    estimator.setParams(k=4, solver="block", maxBlockSizeInMB=2.0, weightCol="w")
    estimator.setIntermediateStorageLevel("DISK_ONLY")
    assert estimator.getIntermediateStorageLevel() == "DISK_ONLY"
    _assert_native_params_match(estimator)
    # Spark exposes intermediateStorageLevel only through its dedicated setter.
    for constructor_or_set_params in (KMeans, estimator.setParams):
        with pytest.raises(TypeError, match="intermediateStorageLevel"):
            constructor_or_set_params(intermediateStorageLevel="DISK_ONLY")


def test_bisecting_kmeans_setters_update_native_params():
    estimator = BisectingKMeans(k=3, seed=7)
    estimator.setMinDivisibleClusterSize(0.75).setDistanceMeasure("cosine")
    _assert_native_params_match(estimator)
    copied = estimator.copy({estimator.minDivisibleClusterSize: 4.0})
    assert estimator.getMinDivisibleClusterSize() == 0.75
    assert copied.getMinDivisibleClusterSize() == 4.0
    _assert_native_params_match(copied)


def test_gaussian_mixture_probability_params_sync_on_estimator_and_model():
    estimator = GaussianMixture(k=3, seed=7).setAggregationDepth(3).setWeightCol("weight")
    for instance in (estimator, GaussianMixtureModel()):
        instance.setProbabilityCol("posterior")
        _assert_native_params_match(instance)
        copied = instance.copy({instance.probabilityCol: "copied"})
        assert copied.getProbabilityCol() == "copied" and instance.getProbabilityCol() == "posterior"
        _assert_native_params_match(copied)


@pytest.mark.parametrize("cls", [LDA, LDAModel, LocalLDAModel, DistributedLDAModel])
def test_lda_params_sync_across_estimator_and_model_hierarchy(cls):
    instance = cls().setSeed(17).setTopicDistributionCol("posterior")
    if cls is LDA:
        instance.setParams(docConcentration=[1.2, 1.3], topicConcentration=1.1, optimizer="em")
    _assert_native_params_match(instance)
    copied = instance.copy({instance.topicDistributionCol: "copied"})
    assert type(copied) is cls and copied.getTopicDistributionCol() == "copied"
    assert instance.getTopicDistributionCol() == "posterior"
    for other in (copied, pickle.loads(pickle.dumps(instance)), copy.deepcopy(instance)):
        _assert_native_params_match(other)


@pytest.mark.parametrize("first", ["pyspark.ml.clustering", "pyspark.ml.connect.clustering"])
def test_power_iteration_clustering_imports_without_optional_dependencies(first):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies(f"""
import importlib
import pickle
from pyspark import _pyspark
cls = importlib.import_module({first!r}).PowerIterationClustering
from pyspark.ml.clustering import PowerIterationClustering
from pyspark.ml.connect.clustering import PowerIterationClustering as compatibility
assert cls is compatibility is PowerIterationClustering
assert issubclass(cls, _pyspark.PowerIterationClustering)
assert cls.__module__ == "pyspark.ml.clustering"
assert pickle.loads(pickle.dumps(cls)) is cls
assert cls.read()._clazz is cls and cls().write().overwrite().shouldOverwrite
""")


def test_power_iteration_clustering_syncs_parameters_and_copies():
    pic = PowerIterationClustering(k=3).setSrcCol("source").setDstCol("destination")
    pic.setParams(maxIter=7, initMode="degree")
    pic._setDefault(weightCol="affinity")
    assert pic.getWeightCol() == "affinity" and not pic.isSet(pic.weightCol)
    _assert_native_params_match(pic)
    copied = pic.copy({pic.weightCol: "other"})
    assert copied.getWeightCol() == "other" and pic.getWeightCol() == "affinity"
    for other in (copied, copy.deepcopy(pic), pickle.loads(pickle.dumps(pic))):
        _assert_native_params_match(other)


@pytest.mark.parametrize("first", ["pyspark.ml.fpm", "pyspark.ml.connect.fpm"])
def test_fpm_imports_without_optional_dependencies(first):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies(f"""
import importlib
import pickle
from pyspark import _pyspark
importlib.import_module({first!r})
from pyspark.ml import fpm
from pyspark.ml.connect import fpm as compat
for cls in (fpm.FPGrowth, fpm.FPGrowthModel, fpm.PrefixSpan):
    assert cls is getattr(compat, cls.__name__)
    assert issubclass(cls, getattr(_pyspark, cls.__name__))
    assert cls.__module__ == fpm.__name__
    assert pickle.loads(pickle.dumps(cls)) is cls
for cls in (fpm.FPGrowth, fpm.FPGrowthModel):
    assert pickle.loads(pickle.dumps(cls.read()))._clazz is cls
assert not any(hasattr(fpm.PrefixSpan, name) for name in ("fit", "transform", "read", "write"))
writer = pickle.loads(pickle.dumps(fpm.FPGrowth(itemsCol="basket").write()))
assert writer.overwrite().shouldOverwrite and writer._instance.getItemsCol() == "basket"
""")


@pytest.mark.parametrize("first", ["pyspark.ml.recommendation", "pyspark.ml.connect.recommendation"])
def test_als_imports_without_optional_dependencies(first):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies(f"""
import importlib
import pickle
from pyspark import _pyspark
importlib.import_module({first!r})
from pyspark.ml import recommendation
from pyspark.ml.connect import recommendation as compat
for cls in (recommendation.ALS, recommendation.ALSModel):
    assert cls is getattr(compat, cls.__name__)
    assert issubclass(cls, getattr(_pyspark, cls.__name__))
    assert cls.__module__ == recommendation.__name__
    assert pickle.loads(pickle.dumps(cls)) is cls
    assert pickle.loads(pickle.dumps(cls.read()))._clazz is cls
""")


def test_als_block_counts_seed_and_parameter_overrides_sync_eagerly():
    class RecordingALS(ALS):
        def _fit(self, dataset):
            _assert_native_params_match(self)
            return self.getNumUserBlocks(), self.getNumItemBlocks()

    als = RecordingALS(rank=2)
    assert als.getSeed() == hash("RecordingALS") and not als.isSet(als.seed)
    als._setDefault(seed=11)
    assert als.setNumBlocks(3) is als
    _assert_native_params_match(als)
    assert als.fit(object(), {als.numItemBlocks: 4}) == (3, 4)
    assert als.getNumItemBlocks() == 3 and als.getSeed() == 11
    model = ALSModel().setUserCol("u").setItemCol("i").setColdStartStrategy("drop")
    _assert_native_params_match(model)


def test_prefixspan_syncs_explicit_and_default_parameters_on_copies():
    miner = PrefixSpan(minSupport=0.4).setSequenceCol("events")
    miner.setParams(maxPatternLength=2)
    miner._setDefault(maxLocalProjDBSize=9)
    assert miner.getMaxLocalProjDBSize() == 9 and not miner.isSet(miner.maxLocalProjDBSize)
    _assert_native_params_match(miner)
    copied = miner.copy({miner.sequenceCol: "other"})
    assert copied.getSequenceCol() == "other" and miner.getSequenceCol() == "events"
    for other in (copied, copy.deepcopy(miner), pickle.loads(pickle.dumps(miner))):
        assert other.uid == miner.uid
        _assert_native_params_match(other)


def test_prefixspan_checks_java_object_before_reading_getters():
    class Uninitialized(PrefixSpan):
        def getMinSupport(self):
            pytest.fail("PrefixSpan read a parameter after its Java object was cleared")

    miner = Uninitialized()
    miner._java_obj = None
    with pytest.raises(AssertionError):
        miner.findFrequentSequentialPatterns(None)


def test_fpgrowth_setters_sync_and_subclass_fit_uses_copied_params():
    class RecordingFPGrowth(FPGrowth):
        def _fit(self, dataset):
            _assert_native_params_match(self)
            return self.getMinSupport()

    estimator = RecordingFPGrowth(minSupport=0.25)
    estimator.setParams(itemsCol="basket", predictionCol="suggested", minConfidence=0.8)
    estimator._setDefault(numPartitions=2)
    assert estimator.getNumPartitions() == 2 and not estimator.isSet(estimator.numPartitions)
    _assert_native_params_match(estimator)
    assert estimator.fit(object(), {estimator.minSupport: 0.6}) == 0.6
    assert estimator.getMinSupport() == 0.25
    model = FPGrowthModel().setMinConfidence(0.5).setItemsCol("items")
    _assert_native_params_match(model)


def test_factorization_regression_setters_and_seed_update_native_params():
    estimator = FMRegressor(factorSize=2, seed=7)
    _assert_native_params_match(estimator)
    estimator.setFactorSize(3).setFitLinear(False).setFitIntercept(False)
    _assert_native_params_match(estimator)
    estimator.setParams(stepSize=0.1, initStd=0.03, regParam=0.01, solver="gd")
    _assert_native_params_match(estimator)
    estimator.setMiniBatchFraction(0.5).setSeed(13)
    _assert_native_params_match(estimator)
    estimator._setDefault(seed=17)
    # JavaParams.clear is intercepted as a no-op by official PySpark Connect.
    assert estimator.clear(estimator.seed) is None
    assert estimator.getSeed() == 13 and estimator.isSet(estimator.seed)
    _assert_native_params_match(estimator)
    default_only = FMRegressor()._setDefault(seed=17)
    assert default_only.getSeed() == 17 and not default_only.isSet(default_only.seed)
    _assert_native_params_match(default_only)
    _assert_native_params_match(default_only.copy())
    estimator.set(estimator.weightCol, "weight")
    _assert_native_params_match(estimator)
    _assert_native_params_match(estimator.copy())


@pytest.mark.parametrize("first", ["pyspark.ml.regression", "pyspark.ml.connect.regression"])
def test_isotonic_imports_and_pickled_persistence_without_optional_dependencies(first):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies(f"""
import copy
import importlib
import pickle
from pyspark import _pyspark
importlib.import_module({first!r})
from pyspark.ml.regression import IsotonicRegression, IsotonicRegressionModel
from pyspark.ml.connect import regression as legacy
from pyspark.ml._upstream import regression as reference

for cls in (IsotonicRegression, IsotonicRegressionModel):
    assert cls is getattr(legacy, cls.__name__)
    assert cls.__module__ == "pyspark.ml.regression"
    assert cls.__doc__ == getattr(reference, cls.__name__).__doc__
    assert issubclass(cls, getattr(_pyspark, cls.__name__))
    assert pickle.loads(pickle.dumps(cls)) is cls
estimator = IsotonicRegression(isotonic=False, featureIndex=1)
for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
    restored = pickle.loads(pickle.dumps(estimator, protocol))
    assert restored.uid == estimator.uid and restored.getFeatureIndex() == 1
    writer = pickle.loads(pickle.dumps(estimator.write(), protocol))
    assert writer.overwrite().shouldOverwrite
    assert writer.option("example", "value") is writer
    assert not writer._instance.getIsotonic()
    reader = pickle.loads(pickle.dumps(IsotonicRegression.read(), protocol))
    assert reader._clazz is IsotonicRegression
assert copy.deepcopy(estimator).getFeatureIndex() == 1
""")


def test_isotonic_parameter_mutations_and_defaults_update_native_state():
    estimator = IsotonicRegression(featureIndex=1, isotonic=False, weightCol="w")
    _assert_native_params_match(estimator)
    assert estimator.setFeatureIndex(0).setIsotonic(True).setWeightCol("weight") is estimator
    _assert_native_params_match(estimator)
    assert estimator.setParams(featureIndex=1, predictionCol="result") is estimator
    _assert_native_params_match(estimator)
    assert estimator.set(estimator.isotonic, False) is None
    _assert_native_params_match(estimator)
    estimator._setDefault(featureIndex=2)
    _assert_native_params_match(estimator)
    # Official PySpark Connect intercepts JavaParams.clear as a no-op.
    assert estimator.clear(estimator.featureIndex) is None
    assert estimator.getFeatureIndex() == 1
    _assert_native_params_match(estimator)
    estimator._resetUid("eager_isotonic")
    _assert_native_params_match(estimator)
    with pytest.raises(TypeError, match='Invalid param value given for param "isotonic"'):
        estimator._set(featureIndex=3, isotonic=object())
    assert estimator.getFeatureIndex() == 3 and not estimator.getIsotonic()
    _assert_native_params_match(estimator)
    with pytest.raises(TypeError, match='Invalid default param value given for param "isotonic"'):
        estimator._setDefault(featureIndex=4, isotonic=object())
    _assert_native_params_match(estimator)
    source = IsotonicRegression()._setDefault(featureIndex=2)
    for target in (IsotonicRegression(), IsotonicRegressionModel()):
        assert source._copyValues(target) is target
        assert target.getFeatureIndex() == 2 and not target.isSet(target.featureIndex)
        _assert_native_params_match(target)
    model = IsotonicRegressionModel().setFeatureIndex(1).setPredictionCol("predicted")
    _assert_native_params_match(model)
    model.setFeaturesCol(None)
    _assert_native_params_match(model)
    estimator._paramMap[estimator.featureIndex] = 0
    assert _pyspark._ml_params(estimator)[0]["featureIndex"] == 3
    estimator.write()
    _assert_native_params_match(estimator)


def test_isotonic_subclass_fit_dispatch_and_native_default_cycles():
    import gc
    import weakref

    calls = []
    dataset = object()

    class RecordingEstimator(IsotonicRegression):
        def _fit(self, frame):
            assert frame is dataset
            _assert_native_params_match(self)
            calls.append((type(self), self.uid, self.getFeatureIndex()))
            return self.getFeatureIndex()

    estimator = RecordingEstimator(featureIndex=0)
    assert estimator.fit.__func__ is Estimator.fit
    assert estimator.fit(dataset, {estimator.featureIndex: 1}) == 1
    assert estimator.fit(dataset, [{estimator.featureIndex: 2}, {estimator.featureIndex: 3}]) == [2, 3]
    assert [index for _, _, index in calls] == [1, 2, 3]
    assert all(cls is RecordingEstimator and uid == estimator.uid for cls, uid, _ in calls)
    assert estimator.getFeatureIndex() == 0
    _assert_native_params_match(estimator)
    cyclic = IsotonicRegression()
    cyclic.featureIndex.typeConverter = lambda value: value
    cyclic._setDefault(featureIndex=cyclic)
    reference = weakref.ref(cyclic)
    del cyclic
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("first", ["standard", "compatibility"])
@pytest.mark.parametrize("tree_cls", _TREE_ESTIMATORS)
def test_tree_imports_and_persistence_without_optional_dependencies(first, tree_cls):
    from _standard_ml_cases import without_optional_dependencies

    module = tree_cls.__module__
    legacy = module.replace("pyspark.ml.", "pyspark.ml.connect.")
    reference = module.replace("pyspark.ml.", "pyspark.ml._upstream.")
    without_optional_dependencies(f"""
import copy
import importlib
import pickle
from pyspark import _pyspark
importlib.import_module({(module if first == "standard" else legacy)!r})
from {module} import {tree_cls.__name__} as Estimator, {_model_name(tree_cls)} as Model
legacy = importlib.import_module({legacy!r})
reference = importlib.import_module({reference!r})
standard = importlib.import_module({module!r})
classes = [Estimator, Model]
if Estimator.__name__ == "RandomForestClassifier":
    classes.extend([
        standard.RandomForestClassificationSummary, standard.RandomForestClassificationTrainingSummary,
        standard.BinaryRandomForestClassificationSummary, standard.BinaryRandomForestClassificationTrainingSummary,
    ])
for cls in classes:
    assert cls is getattr(legacy, cls.__name__)
    assert cls.__module__ == {module!r}
    assert cls.__doc__ == getattr(reference, cls.__name__).__doc__
    assert issubclass(cls, getattr(_pyspark, cls.__name__))
    assert pickle.loads(pickle.dumps(cls)) is cls
estimator = Estimator(maxDepth=2, seed=7, leafCol="leaf")
for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
    restored = pickle.loads(pickle.dumps(estimator, protocol))
    assert restored.uid == estimator.uid and restored.getMaxDepth() == 2
    assert restored.getSeed() == 7 and restored.getLeafCol() == "leaf"
    writer = pickle.loads(pickle.dumps(estimator.write(), protocol))
    assert writer.overwrite().shouldOverwrite
    assert writer.option("example", "value") is writer
    assert writer._instance.getLeafCol() == "leaf"
    reader = pickle.loads(pickle.dumps(Estimator.read(), protocol))
    assert reader._clazz is Estimator
assert copy.deepcopy(estimator).getMaxDepth() == 2
""")


@pytest.mark.parametrize("tree_cls", _TREE_ESTIMATORS)
def test_tree_parameter_mutations_and_defaults_update_native_state(tree_cls):
    model_cls = getattr(sys.modules[tree_cls.__module__], _model_name(tree_cls))
    estimator = tree_cls(maxDepth=2, seed=7, weightCol="weight")
    _assert_native_params_match(estimator)
    assert estimator.setMaxDepth(3).setMaxBins(16).setMinInstancesPerNode(2) is estimator
    _assert_native_params_match(estimator)
    estimator.setParams(minInfoGain=0.1, minWeightFractionPerNode=0.2, leafCol="leaves")
    _assert_native_params_match(estimator)
    estimator.setCacheNodeIds(True).setCheckpointInterval(2)
    if tree_cls is DecisionTreeRegressor:
        estimator.setVarianceCol("variance")
    _assert_native_params_match(estimator)
    assert estimator.set(estimator.seed, 11) is None
    estimator._setDefault(seed=13)
    _assert_native_params_match(estimator)
    # Official PySpark Connect intercepts JavaParams.clear as a no-op.
    assert estimator.clear(estimator.seed) is None and estimator.getSeed() == 11
    _assert_native_params_match(estimator)
    estimator._resetUid("eager_tree")
    _assert_native_params_match(estimator)
    with pytest.raises(TypeError, match='Invalid param value given for param "minInfoGain"'):
        estimator._set(maxDepth=4, minInfoGain=object())
    assert estimator.getMaxDepth() == 4 and estimator.getMinInfoGain() == 0.1
    _assert_native_params_match(estimator)
    with pytest.raises(TypeError, match='Invalid default param value given for param "minInfoGain"'):
        estimator._setDefault(maxDepth=5, minInfoGain=object())
    _assert_native_params_match(estimator)
    source = tree_cls()._setDefault(maxDepth=2, seed=17)
    for target in (tree_cls(), model_cls()):
        assert source._copyValues(target) is target
        assert target.getMaxDepth() == 2 and target.getSeed() == 17
        assert not target.isSet(target.maxDepth)
        _assert_native_params_match(target)
    model = model_cls().setLeafCol("leaf").setPredictionCol("predicted")
    if tree_cls is DecisionTreeRegressor:
        model.setVarianceCol("variance")
    _assert_native_params_match(model)
    model.setFeaturesCol(None)
    _assert_native_params_match(model)
    estimator._paramMap[estimator.maxDepth] = 1
    assert _pyspark._ml_params(estimator)[0]["maxDepth"] == 4
    estimator.write()
    _assert_native_params_match(estimator)


@pytest.mark.parametrize("tree_cls", _TREE_ESTIMATORS)
def test_tree_subclass_fit_dispatch_and_native_default_cycles(tree_cls):
    import gc
    import weakref

    calls = []
    dataset = object()

    class RecordingEstimator(tree_cls):
        def _fit(self, frame):
            assert frame is dataset
            _assert_native_params_match(self)
            calls.append((type(self), self.uid, self.getMaxDepth()))
            return self.getMaxDepth()

    estimator = RecordingEstimator(maxDepth=1)
    assert estimator.fit.__func__ is Estimator.fit
    assert estimator.fit(dataset, {estimator.maxDepth: 2}) == 2
    assert estimator.fit(dataset, [{estimator.maxDepth: 3}, {estimator.maxDepth: 4}]) == [3, 4]
    assert [depth for _, _, depth in calls] == [2, 3, 4]
    assert all(cls is RecordingEstimator and uid == estimator.uid for cls, uid, _ in calls)
    assert estimator.getMaxDepth() == 1
    _assert_native_params_match(estimator)
    cyclic = tree_cls()
    cyclic.maxDepth.typeConverter = lambda value: value
    cyclic._setDefault(maxDepth=cyclic)
    reference = weakref.ref(cyclic)
    del cyclic
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("forest_cls", [RandomForestClassifier, RandomForestRegressor])
def test_random_forest_parameter_mutations_update_native_state(forest_cls):
    estimator = forest_cls(numTrees=3, seed=7, bootstrap=False)
    _assert_native_params_match(estimator)
    assert estimator.setNumTrees(4).setFeatureSubsetStrategy("all").setSubsamplingRate(0.8) is estimator
    _assert_native_params_match(estimator)
    assert estimator.setBootstrap(True) is estimator
    _assert_native_params_match(estimator)
    estimator.setParams(numTrees=2, bootstrap=False, featureSubsetStrategy="sqrt")
    _assert_native_params_match(estimator)
    with pytest.raises(TypeError, match='Invalid param value given for param "bootstrap"'):
        estimator._set(numTrees=5, bootstrap="false")
    assert estimator.getNumTrees() == 5 and estimator.getBootstrap() is False
    _assert_native_params_match(estimator)
    estimator._setDefault(numTrees=7, bootstrap=False, featureSubsetStrategy="onethird")
    _assert_native_params_match(estimator)
    assert estimator.supportedFeatureSubsetStrategies == ["auto", "all", "onethird", "sqrt", "log2"]


@pytest.mark.parametrize(("gbt_cls", "loss", "updated_loss"), [
    (GBTRegressor, "absolute", "squared"), (GBTClassifier, "logistic", "logistic"),
])
def test_gbt_mutations_sync_boosting_and_validation_params(gbt_cls, loss, updated_loss):
    estimator = gbt_cls(maxIter=3, stepSize=0.25, lossType=loss)
    _assert_native_params_match(estimator)
    assert estimator.setStepSize(0.5).setLossType(updated_loss).setMaxIter(4) is estimator
    _assert_native_params_match(estimator)
    estimator.setValidationIndicatorCol("validation").setParams(validationTol=0.05)
    _assert_native_params_match(estimator)
    with pytest.raises(TypeError, match='Invalid param value given for param "stepSize"'):
        estimator._set(maxIter=2, stepSize=object())
    assert estimator.getMaxIter() == 2 and estimator.getStepSize() == 0.5
    _assert_native_params_match(estimator)


def test_decision_tree_classifier_updates_thresholds_and_pruning_in_native_params():
    estimator = DecisionTreeClassifier().setPruneTree(False).setImpurity("entropy")
    _assert_native_params_match(estimator)
    for instance in (estimator, DecisionTreeClassificationModel()):
        assert instance.setThresholds([1, 0.25, 1]) is instance
        instance.setProbabilityCol("prob").setRawPredictionCol("raw")
        _assert_native_params_match(instance)
        copied = instance.copy({instance.thresholds: [0.5, 1.0, 1.0]})
        assert copied.getThresholds() == [0.5, 1.0, 1.0]
        assert instance.getThresholds() == [1.0, 0.25, 1.0]
        _assert_native_params_match(copied)


@pytest.mark.parametrize("first", ["pyspark.ml.classification", "pyspark.ml.connect.classification"])
def test_naive_bayes_imports_without_optional_dependencies(first):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies(f"""
import importlib
import pickle
from pyspark import _pyspark
importlib.import_module({first!r})
from pyspark.ml import classification as standard
from pyspark.ml.connect import classification as legacy
from pyspark.ml._upstream import classification as reference

for cls in (standard.NaiveBayes, standard.NaiveBayesModel):
    assert cls is getattr(legacy, cls.__name__)
    assert issubclass(cls, getattr(_pyspark, cls.__name__))
    assert cls.__module__ == standard.__name__
    assert cls.__doc__ == getattr(reference, cls.__name__).__doc__
    assert pickle.loads(pickle.dumps(cls)) is cls
estimator = standard.NaiveBayes(modelType="bernoulli", smoothing=0.5)
writer = pickle.loads(pickle.dumps(estimator.write()))
assert writer.overwrite().shouldOverwrite and writer._instance.getSmoothing() == 0.5
assert pickle.loads(pickle.dumps(estimator.read()))._clazz is standard.NaiveBayes
""")


def test_naive_bayes_native_params_and_subclass_fit():
    class RecordingBayes(NaiveBayes):
        def _fit(self, dataset):
            _assert_native_params_match(self)
            return self.getSmoothing()

    estimator = RecordingBayes(modelType="multinomial", smoothing=0.5)
    _assert_native_params_match(estimator)
    estimator.setModelType("gaussian").setWeightCol("weight").setSmoothing(2)
    _assert_native_params_match(estimator)
    with pytest.raises(TypeError, match='Invalid param value given for param "thresholds"'):
        estimator._set(smoothing=1.5, thresholds=object())
    assert estimator.getSmoothing() == 1.5
    _assert_native_params_match(estimator)
    assert estimator.fit(object(), {estimator.smoothing: 3.5}) == 3.5
    assert estimator.getSmoothing() == 1.5
    for instance in (estimator, NaiveBayesModel()):
        instance.setThresholds([1, 0.25]).setProbabilityCol("prob").setRawPredictionCol("raw")
        instance._setDefault(smoothing=0.25)
        _assert_native_params_match(instance)
        _assert_native_params_match(instance.copy())


def test_naive_bayes_collects_cycles_in_native_defaults():
    import gc
    import weakref

    estimator = NaiveBayes()
    estimator.smoothing.typeConverter = lambda value: value
    estimator._setDefault(smoothing=estimator)
    reference = weakref.ref(estimator)
    del estimator
    gc.collect()
    assert reference() is None


def test_perceptron_parameter_changes_update_native_layers_and_weights():
    from pyspark.ml.linalg import Vectors

    initial = Vectors.sparse(9, {0: 0.5, 8: -0.5})
    estimator = MultilayerPerceptronClassifier(layers=[2, 3], initialWeights=initial)
    _assert_native_params_match(estimator)
    assert isinstance(_pyspark._ml_params(estimator)[0]["initialWeights"], type(initial))
    estimator.setLayers([2, 2]).setInitialWeights(Vectors.dense([0.0] * 6))
    estimator.setSolver("gd").setStepSize(0.2).setBlockSize(4)
    estimator.setThresholds([0.5, 1.0])
    _assert_native_params_match(estimator)
    copied = estimator.copy({estimator.initialWeights: initial, estimator.layers: [2, 3]})
    _assert_native_params_match(copied)
    assert copied.getInitialWeights() == initial and estimator.getLayers() == [2, 2]
    for instance in (estimator, MultilayerPerceptronClassificationModel()):
        instance._setDefault(initialWeights=initial)
        _assert_native_params_match(instance)
        _assert_native_params_match(pickle.loads(pickle.dumps(instance)))


def test_fm_classifier_synchronizes_factorization_params_and_custom_defaults():
    estimator = FMClassifier(factorSize=3, thresholds=[1, 2]).setFitLinear(False)
    estimator.setInitStd(0.2).setMiniBatchFraction(0.5).setSolver("gd")
    estimator.set(estimator.weightCol, "weight")
    _assert_native_params_match(estimator)
    for instance in (estimator, FMClassificationModel()):
        instance._setDefault(thresholds=[0.5, 0.5])
        instance.setThresholds([1, 3])
        _assert_native_params_match(instance)
        copied = instance.copy({instance.thresholds: [2, 1]})
        assert copied.getThresholds() == [2.0, 1.0]
        assert copied._defaultParamMap[copied.thresholds] == [0.5, 0.5]
        assert instance.getThresholds() == [1.0, 3.0]
        _assert_native_params_match(copied)


def test_one_vs_rest_eager_params_preserve_nested_classifier_and_model_state():
    import gc
    import weakref

    from pyspark.ml.classification import OneVsRest, OneVsRestModel
    from pyspark.ml.connect import classification as compat

    assert OneVsRest is compat.OneVsRest and OneVsRestModel is compat.OneVsRestModel
    base = LinearSVC(maxIter=3)
    est = OneVsRest().setClassifier(base).setParallelism(2)
    assert _pyspark._ml_params(est)[0]["classifier"] is base
    est._setDefault(weightCol="weight")
    copied = est.copy({est.parallelism: 4, base.maxIter: 5})
    assert copied.getWeightCol() == "weight" and copied.getParallelism() == 4
    assert copied.getClassifier().getMaxIter() == 5 and base.getMaxIter() == 3
    for instance in (est, copied, pickle.loads(pickle.dumps(est))):
        _assert_native_params_match(instance)

    model = OneVsRestModel([LinearSVCModel()]).setPredictionCol("pred")
    other = model.copy({model.predictionCol: "result"})
    assert other.models[0] is not model.models[0]
    assert other.models[0].uid == model.models[0].uid
    for instance in (model, other, pickle.loads(pickle.dumps(other))):
        _assert_native_params_match(instance)

    # The classifier param uses the identity converter. Spark accepts arbitrary objects at set time.
    cyclic = []
    cyclic.append(cyclic)
    est.setClassifier(cyclic)
    assert _pyspark._ml_params(est)[0]["classifier"] is cyclic
    est._setDefault(classifier=est)
    ref = weakref.ref(est)
    del est
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("first", ["pyspark.ml.feature", "pyspark.ml.connect.feature"])
def test_standard_feature_imports_without_optional_dependencies(first):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies(f"""
import importlib
import pickle
importlib.import_module({first!r})
from pyspark import _pyspark
from pyspark.ml import feature
from pyspark.ml import connect
assert pickle.loads(pickle.dumps(feature.invoke_helper_attr)) is feature.invoke_helper_attr
for name in _pyspark._ml_feature_names:
    cls = getattr(feature, name)
    assert cls is getattr(connect, name) is getattr(connect.feature, name)
    assert cls.__module__ == "pyspark.ml.feature"
    assert issubclass(cls, getattr(_pyspark, name))
    assert pickle.loads(pickle.dumps(cls)) is cls
""")


@pytest.mark.parametrize("name,param,first,second", [
    ("Binarizer", "thresholds", [0.5], [-1.0, 1.0]),
    ("Bucketizer", "splitsArray", [[0, 1, 2]], [[-1, 0, 1], [0, 2, 4]]),
    ("BucketedRandomProjectionLSH", "bucketLength", 1.5, 3.0),
    ("MinHashLSH", "seed", (1 << 40) + 1, -19),
    ("ChiSqSelector", "numTopFeatures", 2, 1),
    ("UnivariateFeatureSelector", "selectionMode", "percentile", "fpr"),
    ("VarianceThresholdSelector", "varianceThreshold", 1.0, 0.5),
    ("QuantileDiscretizer", "numBucketsArray", [2], [2, 3]),
    ("DCT", "inverse", True, False),
    ("Interaction", "inputCols", ["x", "y"], ["v", "category"]),
    ("PolynomialExpansion", "degree", 3, 2),
    ("CountVectorizer", "vocabSize", 8, 4),
    ("HashingTF", "binary", False, True),
    ("IDF", "minDocFreq", 1, 2),
    ("Imputer", "strategy", "mean", "median"),
    ("PCA", "k", 1, 2),
    ("RFormula", "formula", "y ~ x", "y ~ x:z - 1"),
    ("IndexToString", "labels", ["first"], ["second", "third"]),
    ("MaxAbsScaler", "inputCol", "features", "other"),
    ("MinMaxScaler", "min", -1.0, -2.0),
    ("Normalizer", "p", 1.0, float("inf")),
    ("OneHotEncoder", "dropLast", False, True),
    ("RobustScaler", "withCentering", True, False),
    ("StandardScaler", "withMean", True, False),
    ("StringIndexer", "stringOrderType", "alphabetAsc", "frequencyDesc"),
    ("TargetEncoder", "smoothing", 2.0, 3.5),
    ("VectorIndexer", "maxCategories", 2, 4),
    ("FeatureHasher", "categoricalCols", ["a"], ["a", "b"]),
    ("SQLTransformer", "statement", "SELECT * FROM __THIS__", "SELECT 1 FROM __THIS__"),
    ("Tokenizer", "inputCol", "text", "other_text"),
    ("RegexTokenizer", "gaps", False, True),
    ("NGram", "n", 2, 3),
    ("VectorAssembler", "inputCols", ["a"], ["b", "c"]),
    ("VectorSizeHint", "size", 2, 3),
    ("VectorSlicer", "indices", [1], [2, 0]),
    ("Word2Vec", "seed", (1 << 40) + 1, -19),
])
def test_standard_feature_eager_params_and_copy(name, param, first, second):
    from pyspark.ml import feature

    cls = getattr(feature, name)
    stage = cls(**{param: first})
    _assert_native_params_match(stage)
    assert getattr(stage, "set" + param[0].upper() + param[1:])(second) is stage
    _assert_native_params_match(stage)
    copied = stage.copy({stage.getParam(param): first})
    restored = pickle.loads(pickle.dumps(copied))
    for obj in (copied, restored):
        assert type(obj) is cls and obj.uid == stage.uid
        assert obj.getOrDefault(param) == first
        _assert_native_params_match(obj)
    assert stage.getOrDefault(param) == second


def test_standard_rformula_model_parameter_copy():
    from pyspark.ml.feature import RFormulaModel

    model = RFormulaModel()
    model.set(model.labelCol, "response")
    copied = model.copy({model.labelCol: "target"})
    assert model.getLabelCol() == "response" and copied.getLabelCol() == "target"
    for item in (model, copied, pickle.loads(pickle.dumps(copied))):
        _assert_native_params_match(item)


def test_standard_elementwise_product_eager_vector_parameter():
    from pyspark.ml.feature import ElementwiseProduct
    from pyspark.ml.linalg import DenseVector, SparseVector, Vectors

    stage = ElementwiseProduct(scalingVec=[1.0, 0.0, -1.0])
    assert isinstance(stage.getScalingVec(), DenseVector)
    _assert_native_params_match(stage)

    weights = Vectors.sparse(3, {1: 2.0})
    assert stage.setScalingVec(weights) is stage
    native_weights = _pyspark._ml_params(stage)[0]["scalingVec"]
    assert isinstance(native_weights, SparseVector) and native_weights == weights
    copied = stage.copy({stage.scalingVec: [2.0, 3.0, 4.0]})
    for obj in (copied, pickle.loads(pickle.dumps(copied))):
        assert obj.uid == stage.uid and isinstance(obj.getScalingVec(), DenseVector)
        assert list(obj.getScalingVec()) == [2.0, 3.0, 4.0]
        _assert_native_params_match(obj)
    assert stage.getScalingVec() == weights


def test_vector_transformer_dispatches_to_subclass_on_parameter_copy():
    from pyspark.ml.feature import VectorSlicer

    class RecordingSlicer(VectorSlicer):
        def _transform(self, dataset):
            _assert_native_params_match(self)
            return dataset, self.getIndices()

    stage = RecordingSlicer(indices=[0])
    assert stage.transform("input", {stage.indices: [1]}) == ("input", [1])
    assert stage.getIndices() == [0]


@pytest.mark.parametrize("name", [
    "BucketedRandomProjectionLSHModel", "ChiSqSelectorModel", "CountVectorizerModel", "IDFModel", "ImputerModel",
    "MaxAbsScalerModel", "MinHashLSHModel", "MinMaxScalerModel",
    "OneHotEncoderModel", "PCAModel", "RobustScalerModel", "StandardScalerModel", "StringIndexerModel",
    "TargetEncoderModel", "UnivariateFeatureSelectorModel", "VarianceThresholdSelectorModel", "VectorIndexerModel",
    "Word2VecModel",
])
def test_feature_model_parameters_sync_without_fitting(name):
    from pyspark.ml import feature

    cls = getattr(feature, name)
    model = cls().setOutputCol("result")
    if model.hasParam("featuresCol"):
        model.setFeaturesCol("input")
    else:
        model.setInputCol("input")
    copied = model.copy({model.outputCol: "alternate"})
    assert copied.getOutputCol() == "alternate" and model.getOutputCol() == "result"
    for stage in (model, copied, pickle.loads(pickle.dumps(copied))):
        _assert_native_params_match(stage)


def test_standard_cross_validator_params_and_model_state():
    from pyspark.ml import tuning
    from pyspark.ml.connect import tuning as compat
    from pyspark.ml.feature import Binarizer

    assert tuning.CrossValidator is compat.CrossValidator
    assert tuning.CrossValidatorModel is compat.CrossValidatorModel
    cv = tuning.CrossValidator(numFolds=2)
    assert cv.setFoldCol("fold").setParallelism(2) is cv
    assert _pyspark._ml_params(cv)[0] == {"numFolds": 2, "foldCol": "fold", "parallelism": 2}
    cv.clear(cv.foldCol)
    assert "foldCol" not in _pyspark._ml_params(cv)[0]

    stage = Binarizer(inputCol="score", outputCol="bucket")
    model = tuning.CrossValidatorModel(stage, [0.25], [[stage]], [0.1])
    assert vars(model)["bestModel"] is stage
    copied = model.copy()
    assert copied.uid != model.uid and copied.bestModel.uid == stage.uid
    assert copied.avgMetrics == [0.25] and copied.avgMetrics is not model.avgMetrics
    del model.avgMetrics
    restored = pickle.loads(pickle.dumps(model))
    assert not hasattr(restored, "avgMetrics")
    assert restored.bestModel.uid == stage.uid and restored.stdMetrics == [0.1]
    del model.bestModel
    with pytest.raises(AttributeError, match="bestModel"):
        model.transform(None)
    model.bestModel = stage
    assert model.bestModel is stage


def test_standard_train_validation_split_params_and_model_state():
    from pyspark.ml import tuning
    from pyspark.ml.connect import tuning as compat
    from pyspark.ml.feature import Binarizer

    assert tuning.TrainValidationSplit is compat.TrainValidationSplit
    assert tuning.TrainValidationSplitModel is compat.TrainValidationSplitModel
    validator = tuning.TrainValidationSplit(trainRatio=0.65)
    validator._setDefault(trainRatio=0.7)
    assert validator.setParallelism(2) is validator
    _assert_native_params_match(validator)
    validator.clear(validator.trainRatio)
    assert validator.getTrainRatio() == 0.7
    _assert_native_params_match(validator)

    stage = Binarizer(inputCol="score", outputCol="bucket")
    model = tuning.TrainValidationSplitModel(stage, [0.25], [stage])
    assert vars(model)["bestModel"] is stage
    copied = model.copy({stage.outputCol: "other"})
    assert copied.uid != model.uid and copied.bestModel.uid == stage.uid
    assert copied.bestModel.getOutputCol() == "other"
    assert copied.subModels[0] is not stage and copied.subModels[0].getOutputCol() == "bucket"
    assert copied.validationMetrics == [0.25]
    assert copied.validationMetrics is not model.validationMetrics
    del model.validationMetrics
    restored = pickle.loads(pickle.dumps(model))
    assert not hasattr(restored, "validationMetrics")
    assert restored.bestModel.uid == stage.uid and restored.subModels[0] is restored.bestModel
    del model.bestModel
    with pytest.raises(AttributeError, match="bestModel"):
        model.transform(None)
    model.bestModel = copied.bestModel
    assert model.bestModel.getOutputCol() == "other"
    without_submodels = tuning.TrainValidationSplitModel(stage)
    assert without_submodels.validationMetrics == [] and without_submodels.subModels is None
    with pytest.raises(AssertionError):
        without_submodels.copy()
