# SPDX-License-Identifier: Apache-2.0
"""Migrated standard estimators must execute the Rust ML implementation."""

import gc
import json
import os
import sys

import pytest
from pyspark.ml.classification import LinearSVC, LogisticRegression
from pyspark.ml.linalg import Vectors
from pyspark.ml.regression import GeneralizedLinearRegression, LinearRegression
from pyspark.sql import SparkSession

_REGRESSORS = (LinearRegression, GeneralizedLinearRegression)


@pytest.fixture(
    params=[LogisticRegression, LinearSVC, LinearRegression, GeneralizedLinearRegression],
    ids=lambda cls: cls.__name__,
)
def estimator_cls(request):
    return request.param


@pytest.fixture(scope="module")
def session():
    remote = os.environ.get("SPARK_REMOTE")
    if not remote:
        pytest.skip("SPARK_REMOTE is required for standard ML delegation tests")
    spark = SparkSession.builder.remote(remote).getOrCreate()
    yield spark
    spark.stop()


@pytest.fixture
def frame(session, estimator_cls):
    if estimator_cls in _REGRESSORS:
        return session.createDataFrame(
            [(2.0 * i + 1.0, Vectors.dense([float(i)])) for i in range(8)],
            ["label", "features"],
        )
    return session.createDataFrame(
        [(float(i >= 2), Vectors.dense([float(i)])) for i in range(4)],
        ["label", "features"],
    )


@pytest.fixture
def native_operations_only(monkeypatch):
    # Block Python ML commands and relations so these tests exercise native request construction.
    import pyspark.ml.connect.proto as proto
    import pyspark.ml.connect.serialize as serialize
    from pyspark.sql.connect.client import SparkConnectClient

    def python_ml_request(*args, **kwargs):
        pytest.fail("Standard ML stage used a Python ML request builder")

    execute_command = SparkConnectClient.execute_command

    def guard_command(client, command, *args, **kwargs):
        # Custom Python stages can save their metadata with a SQL DataFrameWriter.
        if command.HasField("ml_command"):
            python_ml_request()
        return execute_command(client, command, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(serialize, "serialize_ml_params", python_ml_request)
        guard.setattr(proto.TransformerRelation, "plan", python_ml_request)
        guard.setattr(proto.AttributeRelation, "plan", python_ml_request)
        guard.setattr(SparkConnectClient, "execute_command", guard_command)
        yield guard


def test_fit_transform_fetch_and_persistence(frame, tmp_path, native_operations_only, estimator_cls):
    estimator = estimator_cls(maxIter=20, regParam=0.0 if estimator_cls in _REGRESSORS else 0.1)
    model = estimator.fit(frame)
    assert type(model) is getattr(sys.modules[estimator_cls.__module__], estimator_cls.__name__ + "Model")
    assert model.uid == estimator.uid and model.getMaxIter() == 20
    assert model.numFeatures == 1
    if estimator_cls not in _REGRESSORS:
        assert model.numClasses == 2
    from pyspark import _pyspark

    assert model.setPredictionCol("eager_prediction") is model
    assert _pyspark._ml_params(model)[0]["predictionCol"] == "eager_prediction"
    assert len(model.transform(frame).select("eager_prediction").collect()) == frame.count()
    model.setPredictionCol("prediction")
    assert model.coefficients[0] > 0
    summary = model.summary() if estimator_cls is LinearSVC else model.summary
    prefix = "BinaryLogisticRegression" if estimator_cls is LogisticRegression else estimator_cls.__name__
    public = sys.modules[estimator_cls.__module__]
    assert type(summary) is getattr(public, prefix + "TrainingSummary")
    evaluation = model.evaluate(frame)
    assert type(evaluation) is getattr(public, prefix + "Summary")
    if estimator_cls in _REGRESSORS:
        assert list(model.coefficients) == pytest.approx([2.0])
        assert model.intercept == pytest.approx(1.0)
        if estimator_cls is GeneralizedLinearRegression:
            assert summary.deviance == pytest.approx(0.0, abs=1e-10)
            assert evaluation.deviance == pytest.approx(0.0, abs=1e-10)
            assert summary.nullDeviance > 0
            assert summary.solver == "irls" and summary.numIterations >= 0
            residuals = summary.residuals("response")
        else:
            assert summary.rootMeanSquaredError == pytest.approx(0.0, abs=1e-10)
            assert evaluation.r2 == pytest.approx(1.0)
            residuals = summary.residuals
        assert summary.predictions.count() == frame.count()
        assert residuals.count() == frame.count()
        assert len(summary.coefficientStandardErrors) == len(summary.tValues) == len(summary.pValues) == 2
        assert model.predict(Vectors.dense([3.0])) == pytest.approx(7.0)
    else:
        assert summary.accuracy == pytest.approx(1.0)
        assert evaluation.accuracy == pytest.approx(1.0)
        assert model.predict(Vectors.dense([3.0])) == 1.0

    rows = model.transform(frame).orderBy("label").select("prediction").collect()
    expected = [2.0 * i + 1.0 for i in range(8)] if estimator_cls in _REGRESSORS else [0.0, 0.0, 1.0, 1.0]
    assert [row.prediction for row in rows] == pytest.approx(expected)

    # A call-local override fits a copy, preserving the estimator and its Python parameter map.
    assert estimator.fit(frame, {estimator.maxIter: 2}).getMaxIter() == 2
    assert estimator.getMaxIter() == 20

    model_path = str(tmp_path / "model")
    model.write().overwrite().save(model_path)
    loaded = type(model).load(model_path)
    assert type(loaded) is type(model) and loaded.uid == model.uid
    assert list(loaded.coefficients) == pytest.approx(list(model.coefficients))
    assert loaded.transform(frame).select("prediction").collect() == (
        model.transform(frame).select("prediction").collect()
    )

    # The writer reads Python params at save time, even if created before a setter call.
    estimator_path = str(tmp_path / "estimator")
    writer = estimator.write()
    estimator.setMaxIter(7)
    writer.save(estimator_path)
    restored = estimator_cls.load(estimator_path)
    assert type(restored) is estimator_cls and restored.getMaxIter() == 7


def test_lazy_transform_retains_model_after_python_reference_is_dropped(
    frame, native_operations_only, estimator_cls,
):
    model = estimator_cls(maxIter=20, regParam=0.0 if estimator_cls in _REGRESSORS else 0.1).fit(frame)
    predictions = model.transform(frame).select("prediction")
    del model
    gc.collect()
    expected = [2.0 * i + 1.0 for i in range(8)] if estimator_cls in _REGRESSORS else [0.0, 0.0, 1.0, 1.0]
    assert sorted(row.prediction for row in predictions.collect()) == pytest.approx(expected)


@pytest.mark.parametrize("holder", ["copy", "shallow", "summary"])
def test_deleting_native_model_wrappers_updates_counts_and_cache(frame, estimator_cls, holder):
    model = estimator_cls(maxIter=3, regParam=0.1).fit(frame)
    reference = model._java_obj
    assert reference._ref_count == 2
    if holder == "copy":
        kept = model.copy()
        assert kept._java_obj is reference and reference._ref_count == 3
        remaining = 2
    elif holder == "shallow":
        import copy

        kept = copy.copy(model)
        assert kept._java_obj is reference and reference._ref_count == 2
        remaining = 2
    else:
        kept = model.summary() if estimator_cls is LinearSVC else model.summary
        remaining = 1
    del model
    assert reference._ref_count == remaining
    client = frame.sparkSession.client
    assert reference.ref_id in {json.loads(item)["id"] for item in client._get_ml_cache_info()}
    del kept
    assert reference._ref_count == 0
    # No polling or forced collection: the next query must observe the finalizer's deletion.
    assert reference.ref_id not in {json.loads(item)["id"] for item in client._get_ml_cache_info()}


def test_python_fit_override_can_delegate_to_rust(frame, native_operations_only, estimator_cls):
    calls = []

    class RecordingEstimator(estimator_cls):
        def _fit(self, dataset):
            calls.append(self.getMaxIter())
            return super()._fit(dataset)

    estimator = RecordingEstimator(maxIter=20, regParam=0.1)
    assert type(estimator.fit(frame, {estimator.maxIter: 2})) is getattr(
        sys.modules[estimator_cls.__module__], estimator_cls.__name__ + "Model",
    )
    assert calls == [2] and estimator.getMaxIter() == 20


def test_standard_pipeline_persists_nested_native_and_python_stages(session, tmp_path, native_operations_only):
    from pyspark.ml import Pipeline, PipelineModel
    from pyspark.ml.feature import Binarizer
    from pyspark.testing.mlutils import DummyLogisticRegression, DummyLogisticRegressionModel

    inner = Pipeline(stages=[DummyLogisticRegression(rawPredictionCol="")])
    last = Binarizer(inputCol="prediction", outputCol="flag", threshold=0.5)
    estimator = Pipeline(stages=[inner, last])
    frame = session.range(2)

    path = str(tmp_path / "estimator")
    estimator.save(path)
    loaded = Pipeline.load(path)
    nested, tail = loaded.getStages()
    assert loaded.uid == estimator.uid and nested.uid == inner.uid and tail.uid == last.uid
    assert type(nested) is Pipeline and type(nested.getStages()[0]) is DummyLogisticRegression
    model = loaded.fit(frame)
    model_path = str(tmp_path / "model")
    model.save(model_path)
    restored = PipelineModel.load(model_path)
    assert type(restored) is PipelineModel and restored.uid == model.uid
    nested_model, tail = restored.stages
    assert type(nested_model) is PipelineModel and nested_model.uid == model.stages[0].uid
    assert type(nested_model.stages[0]) is DummyLogisticRegressionModel
    assert type(tail) is Binarizer and tail.uid == last.uid
    assert [row.flag for row in restored.transform(frame).select("flag").collect()] == [1.0, 1.0]


def test_standard_cross_validator_folds_metrics_and_submodels(
    session, tmp_path, native_operations_only,
):
    from pyspark import _pyspark
    from pyspark.ml._native_classes import _NativeMember
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.tuning import CrossValidator, CrossValidatorModel, ParamGridBuilder

    events = []
    call = _NativeMember.__call__

    def record(member, *args, **kwargs):
        if member.native in (_pyspark.CrossValidator, _pyspark.CrossValidatorModel):
            events.append(member.name)
        return call(member, *args, **kwargs)

    native_operations_only.setattr(_NativeMember, "__call__", record)

    class ReverseFolds(CrossValidator):
        def _kFold(self, dataset):
            return super()._kFold(dataset)[::-1]

        def _copyValues(self, to, extra=None):
            to.copied_from = self.uid
            return super()._copyValues(to, extra)

    frame = session.createDataFrame(
        [(i % 2, Vectors.dense([float(i)]), 3.0 * i + (i % 2)) for i in range(12)],
        ["fold", "features", "label"],
    )
    lr = LinearRegression()
    grid = ParamGridBuilder().addGrid(lr.regParam, [10.0, 0.0]).build()
    evaluator = RegressionEvaluator(metricName="rmse")
    cv = ReverseFolds(
        estimator=lr, estimatorParamMaps=grid, evaluator=evaluator,
        numFolds=2, foldCol="fold", collectSubModels=True, parallelism=2,
    )
    model = cv.fit(frame)
    assert type(model) is CrossValidatorModel and model.copied_from == cv.uid
    assert model.getEstimator() is lr and model.getEstimatorParamMaps() == grid
    assert model.bestModel.getRegParam() == 0.0
    assert [len(fold) for fold in model.subModels] == [2, 2]
    for j, reg in enumerate([10.0, 0.0]):
        metrics = []
        for i, validation_fold in enumerate([1, 0]):
            stage = model.subModels[i][j]
            assert stage.getRegParam() == reg
            validation = frame.filter(frame.fold == validation_fold)
            metrics.append(evaluator.evaluate(stage.transform(validation)))
        assert model.avgMetrics[j] == pytest.approx(sum(metrics) / 2)
        assert model.stdMetrics[j] == pytest.approx(abs(metrics[0] - metrics[1]) / 2)

    path = str(tmp_path / "cv")
    model.write().option("persistSubModels", "true").save(path)
    loaded = CrossValidatorModel.load(path)
    assert type(loaded) is CrossValidatorModel and loaded.uid == model.uid
    assert loaded.avgMetrics == model.avgMetrics and loaded.stdMetrics == model.stdMetrics
    assert [len(fold) for fold in loaded.subModels] == [2, 2]
    def predictions(fitted):
        return fitted.transform(frame).orderBy("label").select("prediction").collect()

    assert predictions(loaded) == predictions(model)
    assert {"fit", "_kFold", "transform"} <= set(events)


def test_standard_train_validation_split_selection_and_refit(
    session, tmp_path, native_operations_only,
):
    from pyspark import _pyspark
    from pyspark.ml._native_classes import _NativeMember
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit, TrainValidationSplitModel
    from pyspark.sql import functions as F

    calls = []
    call = _NativeMember.__call__

    def record(member, *args, **kwargs):
        if member.native in (_pyspark.TrainValidationSplit, _pyspark.TrainValidationSplitModel):
            calls.append(member.name)
        return call(member, *args, **kwargs)

    native_operations_only.setattr(_NativeMember, "__call__", record)

    class RecordingSplit(TrainValidationSplit):
        def _copyValues(self, to, extra=None):
            to.copied_from = self.uid
            return super()._copyValues(to, extra)

    frame = session.createDataFrame(
        [(Vectors.dense([float(i)]), 3.0 * i + (i % 5)) for i in range(30)],
        ["features", "label"],
    ).coalesce(1)
    lr = LinearRegression()
    grid = ParamGridBuilder().addGrid(lr.regParam, [10.0, 0.0]).build()
    evaluator = RegressionEvaluator(metricName="rmse")
    validator = RecordingSplit(
        estimator=lr, estimatorParamMaps=grid, evaluator=evaluator, seed=17,
        trainRatio=0.65, collectSubModels=True, parallelism=2,
    )
    model = validator.fit(frame)
    assert type(model) is TrainValidationSplitModel and model.copied_from == validator.uid
    assert model.getEstimator() is lr and model.getEstimatorParamMaps() == grid
    split = frame.withColumn("draw", F.rand(17))
    validation = split.filter(split.draw >= 0.65)
    assert [m.getRegParam() for m in model.subModels] == [10.0, 0.0]
    assert model.validationMetrics == pytest.approx([
        evaluator.evaluate(m.transform(validation)) for m in model.subModels
    ])
    assert model.validationMetrics[1] < model.validationMetrics[0]
    assert model.bestModel.getRegParam() == 0.0
    assert model.bestModel.intercept == pytest.approx(lr.fit(frame, grid[1]).intercept)
    assert model.bestModel.intercept != pytest.approx(model.subModels[1].intercept)

    predictions = model.transform(frame).select("prediction").collect()
    for persist in (True, False):
        path = str(tmp_path / str(persist))
        model.write().option("persistSubModels", str(persist).lower()).save(path)
        loaded = TrainValidationSplitModel.load(path)
        assert type(loaded) is TrainValidationSplitModel and loaded.uid == model.uid
        assert loaded.validationMetrics == model.validationMetrics
        assert loaded.getEstimatorParamMaps() == grid
        if persist:
            assert [m.uid for m in loaded.subModels] == [m.uid for m in model.subModels]
        else:
            assert loaded.subModels is None
        assert loaded.transform(frame).select("prediction").collect() == predictions
    assert {"fit", "transform"} <= set(calls)


def test_standard_pipeline_and_tuning_use_native_estimator(session, tmp_path, estimator_cls):
    from pyspark import _pyspark
    from pyspark.ml import Pipeline, PipelineModel
    from pyspark.ml.evaluation import BinaryClassificationEvaluator, RegressionEvaluator
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

    data = session.createDataFrame(
        [(float(i % 2), float(i % 2), (i // 2) % 2) for i in range(40)],
        ["label", "x", "fold"],
    )
    estimator = estimator_cls(maxIter=3)
    pipeline = Pipeline(stages=[VectorAssembler(inputCols=["x"], outputCol="features"), estimator])
    validator = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=ParamGridBuilder().addGrid(
            estimator.regParam, [0.0, 0.1] if estimator_cls in _REGRESSORS else [0.1, 0.2],
        ).build(),
        evaluator=RegressionEvaluator() if estimator_cls in _REGRESSORS else BinaryClassificationEvaluator(),
        numFolds=2,
        foldCol="fold",
        parallelism=1,
    )
    model = validator.fit(data)
    assert isinstance(model.bestModel.stages[-1], getattr(_pyspark, estimator_cls.__name__ + "Model"))
    predictions = model.transform(data).select("prediction").collect()
    assert sorted(row.prediction for row in predictions) == pytest.approx([0.0] * 20 + [1.0] * 20)
    path = str(tmp_path / "pipeline")
    model.bestModel.write().overwrite().save(path)
    restored = PipelineModel.load(path)
    assert isinstance(restored.stages[-1], getattr(_pyspark, estimator_cls.__name__ + "Model"))
    restored_predictions = restored.transform(data).select("prediction").collect()
    assert sorted(row.prediction for row in restored_predictions) == pytest.approx([0.0] * 20 + [1.0] * 20)


def test_live_standard_estimator_without_optional_python_dependencies(session, tmp_path, estimator_cls):
    from _standard_ml_cases import without_optional_dependencies

    regression = estimator_cls in _REGRESSORS
    generalized = estimator_cls is GeneralizedLinearRegression
    name = estimator_cls.__name__
    without_optional_dependencies(f"""
import gc
import os
from pyspark import _pyspark
from pyspark.sql import SparkSession
from {estimator_cls.__module__} import {name}, {name}Model
from pyspark.ml.linalg import Vectors

spark = SparkSession.builder.remote(os.environ["SPARK_REMOTE"]).getOrCreate()
try:
    regression = {regression!r}
    data = spark.createDataFrame(
        [(2.0 * i + 1.0 if regression else float(i >= 2), Vectors.dense([float(i)])) for i in range(4)],
        ["label", "features"],
    )
    estimator = {name}(maxIter=10, regParam=0.0 if regression else 0.1)
    model = estimator.fit(data)
    assert isinstance(model, _pyspark.{name}Model)
    summary = model.summary
    summary = summary() if callable(summary) else summary
    evaluation = model.evaluate(data)
    if {generalized!r}:
        assert summary.deviance < 1e-10
        assert evaluation.deviance < 1e-10
    elif regression:
        assert summary.rootMeanSquaredError < 1e-10
        assert evaluation.rootMeanSquaredError < 1e-10
    else:
        assert summary.accuracy > 0.9
        assert evaluation.accuracy > 0.9
    path = {str(tmp_path / "dependency-free-model")!r}
    model.write().overwrite().save(path)
    restored = {name}Model.load(path)
    predictions = restored.transform(data).select("prediction")
    del restored
    gc.collect()
    expected = [1.0, 3.0, 5.0, 7.0] if regression else [0.0, 0.0, 1.0, 1.0]
    actual = sorted(row.prediction for row in predictions.collect())
    assert len(actual) == len(expected)
    assert all(abs(a - e) < 1e-10 for a, e in zip(actual, expected))
finally:
    spark.stop()
""")


@pytest.fixture
def survival_frame(session):
    from _regression_api_cases import _regression_frame

    # Positive durations with both observed events and right-censored rows.
    return _regression_frame(session)


def test_survival_fit_quantiles_and_persistence(
    survival_frame, tmp_path, native_operations_only,
):
    import math

    from pyspark import _pyspark
    from pyspark.ml.regression import AFTSurvivalRegression, AFTSurvivalRegressionModel

    frame = survival_frame.withColumnRenamed("censor", "observed")
    probabilities = [0.25, 0.5, 0.75]
    estimator = AFTSurvivalRegression(
        maxIter=10, censorCol="observed", quantileProbabilities=probabilities,
        quantilesCol="quantiles",
    )
    model = estimator.fit(frame)
    assert type(model) is AFTSurvivalRegressionModel
    assert isinstance(model, _pyspark.AFTSurvivalRegressionModel)
    assert model.uid == estimator.uid and model.numFeatures == 2
    assert math.isfinite(model.intercept) and model.scale > 0
    assert len(model.coefficients) == 2
    assert not hasattr(model, "summary") and not hasattr(model, "evaluate")
    feature = Vectors.dense([3.0, 1.0])
    prediction = math.exp(model.intercept + sum(a * b for a, b in zip(model.coefficients, feature)))
    assert model.predict(feature) == pytest.approx(prediction)
    expected = [prediction * (-math.log1p(-p)) ** model.scale for p in probabilities]
    assert list(model.predictQuantiles(feature)) == pytest.approx(expected)

    model.setQuantileProbabilities([0.1, 0.9]).setQuantilesCol("bounds")
    assert _pyspark._ml_params(model)[0]["quantileProbabilities"] == [0.1, 0.9]
    # Like official PySpark Connect, fetches read the fitted remote model; transform
    # and persistence apply the current client parameters to a copy of that model.
    assert list(model.predictQuantiles(feature)) == pytest.approx(expected)
    current_expected = [prediction * (-math.log1p(-p)) ** model.scale for p in [0.1, 0.9]]
    rows = model.transform(frame).select("features", "prediction", "bounds").collect()
    assert len(rows) == 40
    for row in rows:
        assert row.prediction > 0
        assert list(row.bounds) == pytest.approx([
            row.prediction * (-math.log1p(-p)) ** model.scale for p in [0.1, 0.9]
        ])
    overridden = model.transform(frame, {model.quantileProbabilities: [0.5]})
    assert len(overridden.select("bounds").first().bounds) == 1
    assert model.getQuantileProbabilities() == [0.1, 0.9]
    assert estimator.fit(frame, {estimator.maxIter: 2}).getMaxIter() == 2
    assert estimator.getMaxIter() == 10

    path = str(tmp_path / "survival-model")
    model.write().overwrite().save(path)
    restored = AFTSurvivalRegressionModel.load(path)
    assert type(restored) is AFTSurvivalRegressionModel and restored.uid == model.uid
    assert restored.scale == pytest.approx(model.scale)
    assert list(restored.predictQuantiles(feature)) == pytest.approx(current_expected)
    predictions = restored.transform(frame).select("prediction")
    del restored
    gc.collect()
    assert [row.prediction for row in predictions.collect()] == pytest.approx([
        row.prediction for row in rows
    ])
    path = str(tmp_path / "survival-estimator")
    writer = estimator.write()
    estimator.setMaxIter(7)
    writer.save(path)
    loaded = AFTSurvivalRegression.load(path)
    assert loaded.getMaxIter() == 7 and loaded.getCensorCol() == "observed"
    assert loaded.getQuantileProbabilities() == probabilities


@pytest.mark.parametrize("shallow", [False, True])
def test_survival_model_copy_releases_native_cache(survival_frame, shallow):
    import copy

    from pyspark.ml.regression import AFTSurvivalRegression

    model = AFTSurvivalRegression(maxIter=2).fit(survival_frame)
    reference = model._java_obj
    assert reference._ref_count == 1
    kept = copy.copy(model) if shallow else model.copy()
    assert kept._java_obj is reference
    del model
    assert reference._ref_count == 1
    client = survival_frame.sparkSession.client
    assert reference.ref_id in {json.loads(item)["id"] for item in client._get_ml_cache_info()}
    del kept
    assert reference._ref_count == 0
    assert reference.ref_id not in {json.loads(item)["id"] for item in client._get_ml_cache_info()}


def test_survival_pipeline_tuning_and_subclass(survival_frame, tmp_path):
    from pyspark import _pyspark
    from pyspark.ml import Pipeline, PipelineModel
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.regression import AFTSurvivalRegression
    from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

    calls = []

    class RecordingEstimator(AFTSurvivalRegression):
        def _fit(self, dataset):
            calls.append(self.getMaxIter())
            return super()._fit(dataset)

    estimator = RecordingEstimator(maxIter=10)
    model = estimator.fit(survival_frame, {estimator.maxIter: 2})
    assert calls == [2] and estimator.getMaxIter() == 10
    assert isinstance(model, _pyspark.AFTSurvivalRegressionModel)
    estimator = AFTSurvivalRegression(maxIter=2)
    validator = CrossValidator(
        estimator=Pipeline(stages=[estimator]),
        estimatorParamMaps=ParamGridBuilder().addGrid(estimator.maxIter, [2, 3]).build(),
        evaluator=RegressionEvaluator(), numFolds=2, seed=1, parallelism=1,
    )
    model = validator.fit(survival_frame)
    assert isinstance(model.bestModel.stages[-1], _pyspark.AFTSurvivalRegressionModel)
    predictions = model.transform(survival_frame).select("prediction").collect()
    assert len(predictions) == 40 and all(row.prediction > 0 for row in predictions)
    path = str(tmp_path / "survival-pipeline")
    model.bestModel.save(path)
    restored = PipelineModel.load(path)
    assert isinstance(restored.stages[-1], _pyspark.AFTSurvivalRegressionModel)
    assert restored.transform(survival_frame).select("prediction").collect() == predictions


def test_live_survival_without_optional_python_dependencies(session, tmp_path):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies(f"""
import os
from pyspark import _pyspark
from pyspark.sql import SparkSession
from pyspark.ml.regression import AFTSurvivalRegression, AFTSurvivalRegressionModel
from pyspark.ml.linalg import Vectors

spark = SparkSession.builder.remote(os.environ["SPARK_REMOTE"]).getOrCreate()
try:
    data = spark.createDataFrame([
        (1.0, Vectors.dense([1.0]), 1.0),
        (1e-40, Vectors.sparse(1, [], []), 0.0),
    ], ["label", "features", "censor"])
    model = AFTSurvivalRegression(maxIter=10, quantilesCol="quantiles").fit(data)
    assert isinstance(model, _pyspark.AFTSurvivalRegressionModel)
    assert abs(model.predict(Vectors.dense([6.3])) - 1.0) < 1e-10
    assert len(model.predictQuantiles(Vectors.dense([6.3]))) == 9
    path = {str(tmp_path / "dependency-free-survival")!r}
    model.save(path)
    restored = AFTSurvivalRegressionModel.load(path)
    rows = restored.transform(data).select("prediction", "quantiles").collect()
    assert len(rows) == 2
    assert all(abs(row.prediction - 1.0) < 1e-10 and len(row.quantiles) == 9 for row in rows)
finally:
    spark.stop()
""")


@pytest.fixture
def factorization_frame(session):
    return session.createDataFrame([
        (1.0 + 2.0 * x - 0.5 * y + 3.0 * x * y, Vectors.dense([x, y]), 1.0 + i % 2)
        for i in range(25)
        for x, y in [(float(i % 5) / 4.0, float(i // 5) / 4.0)]
    ], ["label", "features", "weight"]).coalesce(1)


def test_factorization_fit_predict_and_persistence(
    factorization_frame, tmp_path, native_operations_only,
):
    import math

    from pyspark import _pyspark
    from pyspark.ml.regression import FMRegressionModel, FMRegressor

    frame = factorization_frame
    estimator = FMRegressor(factorSize=3, maxIter=10, stepSize=0.1, seed=7)
    estimator.set(estimator.weightCol, "weight")
    model = estimator.fit(frame)
    assert type(model) is FMRegressionModel and isinstance(model, _pyspark.FMRegressionModel)
    assert model.uid == estimator.uid and model.getSeed() == 7 and model.numFeatures == 2
    assert not hasattr(model, "summary") and not hasattr(model, "evaluate")
    intercept, linear, factors = model.intercept, model.linear, model.factors
    assert math.isfinite(intercept) and len(linear) == 2
    assert factors.numRows == 2 and factors.numCols == 3
    assert all(math.isfinite(value) for value in factors.values)

    def expected(features):
        interaction = sum(factors[0, j] * factors[1, j] for j in range(3))
        return intercept + sum(a * b for a, b in zip(linear, features)) + (
            interaction * features[0] * features[1]
        )

    for features in (Vectors.dense([0.25, 0.75]), Vectors.sparse(2, [1], [0.75])):
        assert model.predict(features) == pytest.approx(expected(features))
    model.setPredictionCol("fm_prediction")
    assert _pyspark._ml_params(model)[0]["predictionCol"] == "fm_prediction"
    rows = model.transform(frame).select("features", "fm_prediction").collect()
    assert len(rows) == 25
    for row in rows:
        assert row.fm_prediction == pytest.approx(expected(row.features))
    assert model.transform(frame, {model.predictionCol: "override"}).select("override").count() == 25
    assert model.getPredictionCol() == "fm_prediction"
    fitted_copy = estimator.fit(frame, {estimator.factorSize: 4, estimator.maxIter: 2})
    assert fitted_copy.getFactorSize() == 4 and fitted_copy.factors.numCols == 4
    assert estimator.getFactorSize() == 3 and estimator.getMaxIter() == 10

    path = str(tmp_path / "factorization-model")
    model.write().overwrite().save(path)
    restored = FMRegressionModel.load(path)
    assert type(restored) is FMRegressionModel and restored.uid == model.uid
    assert list(restored.linear) == pytest.approx(list(linear))
    assert list(restored.factors.values) == pytest.approx(list(factors.values))
    predictions = restored.transform(frame).select("fm_prediction")
    del restored
    gc.collect()
    assert [row.fm_prediction for row in predictions.collect()] == pytest.approx([
        row.fm_prediction for row in rows
    ])
    path = str(tmp_path / "factorization-estimator")
    writer = estimator.write()
    estimator.setSeed(11)
    writer.save(path)
    loaded = FMRegressor.load(path)
    assert loaded.getSeed() == 11 and loaded.getFactorSize() == 3 and loaded.getWeightCol() == "weight"


@pytest.mark.parametrize("shallow", [False, True])
def test_factorization_model_copy_releases_native_cache(factorization_frame, shallow):
    import copy

    from pyspark.ml.regression import FMRegressor

    model = FMRegressor(factorSize=2, maxIter=2, stepSize=0.1, seed=7).fit(factorization_frame)
    reference = model._java_obj
    assert reference._ref_count == 1
    kept = copy.copy(model) if shallow else model.copy()
    assert kept._java_obj is reference
    del model
    assert reference._ref_count == 1
    client = factorization_frame.sparkSession.client
    assert reference.ref_id in {json.loads(item)["id"] for item in client._get_ml_cache_info()}
    del kept
    assert reference._ref_count == 0
    assert reference.ref_id not in {json.loads(item)["id"] for item in client._get_ml_cache_info()}


def test_factorization_pipeline_tuning_and_subclass(factorization_frame, tmp_path):
    import math

    from pyspark import _pyspark
    from pyspark.ml import Pipeline, PipelineModel
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.regression import FMRegressor
    from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

    calls = []

    class RecordingEstimator(FMRegressor):
        def _fit(self, dataset):
            calls.append(self.getFactorSize())
            return super()._fit(dataset)

    estimator = RecordingEstimator(factorSize=2, maxIter=2, stepSize=0.1, seed=7)
    model = estimator.fit(factorization_frame, {estimator.factorSize: 3})
    assert calls == [3] and estimator.getFactorSize() == 2
    assert isinstance(model, _pyspark.FMRegressionModel)
    estimator = FMRegressor(maxIter=2, stepSize=0.1, seed=7)
    validator = CrossValidator(
        estimator=Pipeline(stages=[estimator]),
        estimatorParamMaps=ParamGridBuilder().addGrid(estimator.factorSize, [2, 3]).build(),
        evaluator=RegressionEvaluator(), numFolds=2, seed=1, parallelism=1,
    )
    model = validator.fit(factorization_frame)
    assert isinstance(model.bestModel.stages[-1], _pyspark.FMRegressionModel)
    assert len(model.avgMetrics) == 2 and all(math.isfinite(value) for value in model.avgMetrics)
    predictions = model.transform(factorization_frame).select("prediction").collect()
    assert len(predictions) == 25 and all(math.isfinite(row.prediction) for row in predictions)
    path = str(tmp_path / "factorization-pipeline")
    model.bestModel.save(path)
    restored = PipelineModel.load(path)
    assert isinstance(restored.stages[-1], _pyspark.FMRegressionModel)
    assert restored.transform(factorization_frame).select("prediction").collect() == predictions


def test_live_factorization_without_optional_python_dependencies(session, tmp_path):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies(f"""
import math
import os
from pyspark import _pyspark
from pyspark.sql import SparkSession
from pyspark.ml.regression import FMRegressor, FMRegressionModel
from pyspark.ml.linalg import Vectors

spark = SparkSession.builder.remote(os.environ["SPARK_REMOTE"]).getOrCreate()
try:
    data = spark.createDataFrame([
        (1.0 + x + x * y, Vectors.dense([x, y]))
        for x in [0.0, 0.5, 1.0] for y in [0.0, 1.0]
    ], ["label", "features"])
    model = FMRegressor(factorSize=2, maxIter=3, stepSize=0.1, seed=7).fit(data)
    assert isinstance(model, _pyspark.FMRegressionModel)
    assert model.factors.numRows == 2 and model.factors.numCols == 2
    assert len(model.linear) == 2 and math.isfinite(model.predict(Vectors.dense([0.5, 1.0])))
    expected = model.transform(data).select("prediction").collect()
    path = {str(tmp_path / "dependency-free-factorization")!r}
    model.save(path)
    restored = FMRegressionModel.load(path)
    assert restored.transform(data).select("prediction").collect() == expected
finally:
    spark.stop()
""")


@pytest.mark.parametrize("increasing", [True, False])
def test_isotonic_weighted_fit_interpolation_and_persistence(
    session, tmp_path, native_operations_only, increasing,
):
    from pyspark import _pyspark
    from pyspark.ml.regression import IsotonicRegression, IsotonicRegressionModel

    sign = 1.0 if increasing else -1.0
    # The adjacent labels 3 and 1 pool to (3 * 1 + 1 * 3) / 4 = 1.5.
    frame = session.createDataFrame([
        (sign * y, Vectors.dense([99.0, x]), weight)
        for x, y, weight in [(0.0, 0.0, 1.0), (1.0, 3.0, 1.0),
                             (2.0, 1.0, 3.0), (3.0, 4.0, 1.0)]
    ], ["label", "features", "weight"])
    estimator = IsotonicRegression(featureIndex=1, isotonic=increasing, weightCol="weight")
    model = estimator.fit(frame)
    assert type(model) is IsotonicRegressionModel
    assert isinstance(model, _pyspark.IsotonicRegressionModel) and model.uid == estimator.uid
    # Isotonic regression reports the single selected feature, as official PySpark does.
    assert model.numFeatures == 1 and model.getFeatureIndex() == 1
    assert list(model.boundaries) == pytest.approx([0.0, 1.0, 2.0, 3.0])
    assert list(model.predictions) == pytest.approx([sign * y for y in [0.0, 1.5, 1.5, 4.0]])
    for value, expected in [(-1.0, 0.0), (0.5, 0.75), (1.5, 1.5), (2.5, 2.75), (5.0, 4.0)]:
        assert model.predict(value) == pytest.approx(sign * expected)
    model.setPredictionCol("fitted")
    assert _pyspark._ml_params(model)[0]["predictionCol"] == "fitted"
    expected = [sign * y for y in [0.0, 1.5, 1.5, 4.0]]
    assert [row.fitted for row in model.transform(frame).select("fitted").collect()] == pytest.approx(expected)

    probes = session.createDataFrame([
        (Vectors.dense([0.5, 99.0]),), (Vectors.sparse(2, [0, 1], [2.5, 99.0]),),
    ], ["features"])
    model.setFeatureIndex(0)
    assert _pyspark._ml_params(model)[0]["featureIndex"] == 0
    assert [row.fitted for row in model.transform(probes).select("fitted").collect()] == pytest.approx([
        sign * 0.75, sign * 2.75,
    ])
    override = model.transform(frame, {model.featureIndex: 1, model.predictionCol: "override"})
    assert [row.override for row in override.select("override").collect()] == pytest.approx(expected)
    assert model.getFeatureIndex() == 0 and model.getPredictionCol() == "fitted"
    other = estimator.fit(frame, {estimator.isotonic: not increasing})
    assert other.getIsotonic() is not increasing and estimator.getIsotonic() is increasing

    path = str(tmp_path / "isotonic-model")
    model.write().overwrite().save(path)
    restored = IsotonicRegressionModel.load(path)
    assert type(restored) is IsotonicRegressionModel and restored.uid == model.uid
    assert restored.getFeatureIndex() == 0
    assert list(restored.boundaries) == pytest.approx(list(model.boundaries))
    assert list(restored.predictions) == pytest.approx(list(model.predictions))
    predictions = restored.transform(probes).select("fitted")
    del restored
    gc.collect()
    assert [row.fitted for row in predictions.collect()] == pytest.approx([sign * 0.75, sign * 2.75])
    path = str(tmp_path / "isotonic-estimator")
    writer = estimator.write()
    estimator.setPredictionCol("saved_prediction")
    writer.save(path)
    loaded = IsotonicRegression.load(path)
    assert loaded.getPredictionCol() == "saved_prediction" and loaded.getIsotonic() is increasing
    assert loaded.getFeatureIndex() == 1 and loaded.getWeightCol() == "weight"


@pytest.mark.parametrize("shallow", [False, True])
def test_isotonic_scalar_fit_and_model_cache_lifetime(session, shallow):
    import copy

    from pyspark.ml.regression import IsotonicRegression

    frame = session.createDataFrame([(0.0, 0.0), (2.0, 1.0), (4.0, 2.0)], ["label", "features"])
    model = IsotonicRegression().fit(frame)
    assert model.predict(0.5) == pytest.approx(1.0)
    assert [row.prediction for row in model.transform(frame).select("prediction").collect()] == [0.0, 2.0, 4.0]
    reference = model._java_obj
    assert reference._ref_count == 1
    kept = copy.copy(model) if shallow else model.copy()
    assert kept._java_obj is reference
    del model
    assert reference._ref_count == 1
    client = session.client
    assert reference.ref_id in {json.loads(item)["id"] for item in client._get_ml_cache_info()}
    del kept
    assert reference._ref_count == 0
    assert reference.ref_id not in {json.loads(item)["id"] for item in client._get_ml_cache_info()}


def test_isotonic_pipeline_tuning_and_subclass(session, tmp_path):
    from pyspark import _pyspark
    from pyspark.ml import Pipeline, PipelineModel
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.regression import IsotonicRegression, IsotonicRegressionModel
    from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

    frame = session.createDataFrame([
        (2.0 * x, x, fold) for fold in [0, 1] for x in [0.0, 1.0, 2.0, 3.0]
    ], ["label", "x", "fold"])
    assembler = VectorAssembler(inputCols=["x"], outputCol="features")
    calls = []

    class RecordingEstimator(IsotonicRegression):
        def _fit(self, dataset):
            calls.append(self.getIsotonic())
            return super()._fit(dataset)

    estimator = RecordingEstimator(isotonic=False)
    fitted = estimator.fit(assembler.transform(frame), {estimator.isotonic: True})
    assert type(fitted) is IsotonicRegressionModel and calls == [True]
    assert not estimator.getIsotonic()
    estimator = IsotonicRegression()
    validator = CrossValidator(
        estimator=Pipeline(stages=[assembler, estimator]),
        estimatorParamMaps=ParamGridBuilder().addGrid(estimator.isotonic, [False, True]).build(),
        evaluator=RegressionEvaluator(metricName="rmse"),
        numFolds=2, foldCol="fold", parallelism=1,
    )
    model = validator.fit(frame)
    assert isinstance(model.bestModel.stages[-1], _pyspark.IsotonicRegressionModel)
    assert model.bestModel.stages[-1].getIsotonic()
    assert model.avgMetrics[0] > 0 and model.avgMetrics[1] == pytest.approx(0.0)
    expected = [0.0, 2.0, 4.0, 6.0] * 2
    assert [row.prediction for row in model.transform(frame).select("prediction").collect()] == expected
    path = str(tmp_path / "isotonic-pipeline")
    model.bestModel.save(path)
    restored = PipelineModel.load(path)
    assert isinstance(restored.stages[-1], _pyspark.IsotonicRegressionModel)
    assert [row.prediction for row in restored.transform(frame).select("prediction").collect()] == expected


def test_live_isotonic_without_optional_python_dependencies(session, tmp_path):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies(f"""
import os
from pyspark import _pyspark
from pyspark.sql import SparkSession
from pyspark.ml.regression import IsotonicRegression, IsotonicRegressionModel

spark = SparkSession.builder.remote(os.environ["SPARK_REMOTE"]).getOrCreate()
try:
    data = spark.createDataFrame([(0.0, 0.0), (2.0, 1.0), (4.0, 2.0)], ["label", "features"])
    model = IsotonicRegression().fit(data)
    assert isinstance(model, _pyspark.IsotonicRegressionModel)
    assert list(model.boundaries) == [0.0, 1.0, 2.0]
    assert list(model.predictions) == [0.0, 2.0, 4.0]
    assert model.predict(0.5) == 1.0
    path = {str(tmp_path / "dependency-free-isotonic")!r}
    model.save(path)
    restored = IsotonicRegressionModel.load(path)
    assert [row.prediction for row in restored.transform(data).select("prediction").collect()] == [0.0, 2.0, 4.0]
finally:
    spark.stop()
""")


@pytest.fixture
def decision_tree_frame(session):
    return session.createDataFrame([
        (y, Vectors.dense([x, 5.0]), weight)
        for x, y, weight in [(0.0, 0.0, 1.0), (0.0, 2.0, 3.0),
                             (1.0, 8.0, 3.0), (1.0, 10.0, 1.0)]
    ], ["label", "features", "weight"]).coalesce(1)


def test_decision_tree_weighted_predictions_leaves_and_persistence(
    decision_tree_frame, tmp_path, native_operations_only,
):
    from pyspark import _pyspark
    from pyspark.ml.regression import DecisionTreeRegressionModel, DecisionTreeRegressor

    frame = decision_tree_frame
    estimator = DecisionTreeRegressor(maxDepth=1, seed=7, weightCol="weight")
    model = estimator.fit(frame)
    assert type(model) is DecisionTreeRegressionModel
    assert isinstance(model, _pyspark.DecisionTreeRegressionModel) and model.uid == estimator.uid
    assert model.numFeatures == 2 and model.depth == 1 and model.numNodes == 3
    assert list(model.featureImportances) == pytest.approx([1.0, 0.0])
    assert "feature 0" in model.toDebugString and "depth=1" in model.toDebugString
    assert model.supportedImpurities == ["variance"]
    for features, prediction, leaf in [
        (Vectors.sparse(2, [1], [5.0]), 1.5, 0.0),
        (Vectors.dense([1.0, 5.0]), 8.5, 1.0),
    ]:
        assert model.predict(features) == pytest.approx(prediction)
        assert model.predictLeaf(features) == leaf
    model.setPredictionCol("fitted").setLeafCol("leaf").setVarianceCol("variance")
    values = _pyspark._ml_params(model)[0]
    assert {key: values[key] for key in ("predictionCol", "leafCol", "varianceCol")} == {
        "predictionCol": "fitted", "leafCol": "leaf", "varianceCol": "variance",
    }
    rows = model.transform(frame).select("fitted", "variance", "leaf").collect()
    assert [row.fitted for row in rows] == pytest.approx([1.5, 1.5, 8.5, 8.5])
    assert [row.variance for row in rows] == pytest.approx([0.75] * 4)
    assert [row.leaf for row in rows] == [0.0, 0.0, 1.0, 1.0]
    override = model.transform(frame, {model.predictionCol: "override", model.leafCol: "other_leaf"})
    assert override.select("override", "other_leaf").count() == 4
    assert model.getPredictionCol() == "fitted" and model.getLeafCol() == "leaf"
    stump = estimator.fit(frame, {estimator.maxDepth: 0})
    assert stump.depth == 0 and stump.numNodes == 1
    assert stump.predict(Vectors.dense([0.0, 5.0])) == pytest.approx(5.0)
    assert estimator.getMaxDepth() == 1

    path = str(tmp_path / "tree-model")
    model.write().overwrite().save(path)
    restored = DecisionTreeRegressionModel.load(path)
    assert type(restored) is DecisionTreeRegressionModel and restored.uid == model.uid
    assert restored.numNodes == 3 and restored.depth == 1
    assert list(restored.featureImportances) == pytest.approx(list(model.featureImportances))
    assert restored.predictLeaf(Vectors.dense([1.0, 5.0])) == 1.0
    predictions = restored.transform(frame).select("fitted", "variance", "leaf")
    del restored
    gc.collect()
    assert predictions.collect() == rows
    path = str(tmp_path / "tree-estimator")
    writer = estimator.write()
    estimator.setMaxDepth(2).setLeafCol("saved_leaf")
    writer.save(path)
    loaded = DecisionTreeRegressor.load(path)
    assert loaded.getMaxDepth() == 2 and loaded.getLeafCol() == "saved_leaf"
    assert loaded.getWeightCol() == "weight" and loaded.getSeed() == 7


_TREE_ESTIMATORS = [
    ("DecisionTreeRegressor", {}),
    ("RandomForestRegressor", {"numTrees": 2, "bootstrap": False}),
    ("GBTRegressor", {"maxIter": 2}),
]


@pytest.mark.parametrize(("name", "params"), _TREE_ESTIMATORS)
@pytest.mark.parametrize("shallow", [False, True])
def test_tree_model_copy_releases_native_cache(decision_tree_frame, shallow, name, params):
    import copy

    from pyspark.ml import regression

    model = getattr(regression, name)(maxDepth=1, seed=7, **params).fit(decision_tree_frame)
    reference = model._java_obj
    assert reference._ref_count == 1
    kept = copy.copy(model) if shallow else model.copy()
    assert kept._java_obj is reference
    del model
    assert reference._ref_count == 1
    client = decision_tree_frame.sparkSession.client
    assert reference.ref_id in {json.loads(item)["id"] for item in client._get_ml_cache_info()}
    del kept
    assert reference._ref_count == 0
    assert reference.ref_id not in {json.loads(item)["id"] for item in client._get_ml_cache_info()}


@pytest.mark.parametrize(("name", "params"), _TREE_ESTIMATORS)
def test_tree_pipeline_tuning_and_subclass(session, decision_tree_frame, tmp_path, name, params):
    from pyspark import _pyspark
    from pyspark.ml import Pipeline, PipelineModel, regression
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

    calls = []
    estimator_cls = getattr(regression, name)
    model_cls = getattr(regression, name.replace("Regressor", "RegressionModel"))

    class RecordingEstimator(estimator_cls):
        def _fit(self, dataset):
            calls.append(self.getMaxDepth())
            return super()._fit(dataset)

    estimator = RecordingEstimator(maxDepth=2, seed=7, **params)
    fitted = estimator.fit(decision_tree_frame, {estimator.maxDepth: 1})
    assert type(fitted) is model_cls and calls == [1]
    assert estimator.getMaxDepth() == 2
    data = session.createDataFrame([
        (10.0 * x, x, fold) for fold in [0, 1] for x in [0.0, 1.0]
    ], ["label", "x", "fold"])
    estimator = estimator_cls(seed=7, **params)
    pipeline = Pipeline(stages=[VectorAssembler(inputCols=["x"], outputCol="features"), estimator])
    validator = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=ParamGridBuilder().addGrid(estimator.maxDepth, [0, 1]).build(),
        evaluator=RegressionEvaluator(metricName="rmse"),
        numFolds=2, foldCol="fold", parallelism=1,
    )
    model = validator.fit(data)
    assert isinstance(model.bestModel.stages[-1], getattr(_pyspark, model_cls.__name__))
    best = model.bestModel.stages[-1]
    trees = [best] if name == "DecisionTreeRegressor" else best.trees
    # Further boosting iterations can fit a stump once the first tree predicts exactly.
    assert trees[0].depth == 1
    if name == "RandomForestRegressor":
        assert all(tree.depth == 1 for tree in trees)
    assert model.avgMetrics == pytest.approx([5.0, 0.0])
    expected = [0.0, 10.0, 0.0, 10.0]
    assert [row.prediction for row in model.transform(data).select("prediction").collect()] == expected
    path = str(tmp_path / "tree-pipeline")
    model.bestModel.save(path)
    restored = PipelineModel.load(path)
    assert isinstance(restored.stages[-1], getattr(_pyspark, model_cls.__name__))
    assert [row.prediction for row in restored.transform(data).select("prediction").collect()] == expected


@pytest.mark.parametrize("name", ["RandomForestRegressor", "GBTRegressor"])
def test_native_ensemble_trees_use_standard_regression_model(decision_tree_frame, name):
    from pyspark import _pyspark
    from pyspark.ml.connect import regression as native
    from pyspark.ml.regression import DecisionTreeRegressionModel

    kwargs = {"numTrees": 2} if name == "RandomForestRegressor" else {"maxIter": 2}
    parent = getattr(native, name)(maxDepth=1, seed=7, **kwargs).fit(decision_tree_frame)
    tree = parent.trees[0]
    assert type(tree) is DecisionTreeRegressionModel
    assert isinstance(tree, _pyspark.DecisionTreeRegressionModel)
    tree.setPredictionCol("tree_prediction")
    assert _pyspark._ml_params(tree)[0]["predictionCol"] == "tree_prediction"
    expected = [tree.predict(row.features) for row in decision_tree_frame.select("features").collect()]
    predictions = tree.transform(decision_tree_frame).select("tree_prediction")
    del parent, tree
    gc.collect()
    assert [row.tree_prediction for row in predictions.collect()] == pytest.approx(expected)


@pytest.mark.parametrize(("module", "estimator_name", "model_name"), [
    ("regression", "DecisionTreeRegressor", "DecisionTreeRegressionModel"),
    ("classification", "DecisionTreeClassifier", "DecisionTreeClassificationModel"),
])
def test_live_decision_tree_without_optional_python_dependencies(
    session, tmp_path, module, estimator_name, model_name,
):
    from _standard_ml_cases import without_optional_dependencies

    without_optional_dependencies(f"""
import os
from pyspark import _pyspark
from pyspark.sql import SparkSession
from pyspark.ml.linalg import Vectors
from pyspark.ml.{module} import {estimator_name} as Tree, {model_name} as Model

spark = SparkSession.builder.remote(os.environ["SPARK_REMOTE"]).getOrCreate()
try:
    data = spark.createDataFrame([
        (0.0, Vectors.sparse(1, [], [])), (2.0, Vectors.dense([1.0])),
    ], ["label", "features"])
    model = Tree(maxDepth=1, seed=7, leafCol="leaf").fit(data)
    assert isinstance(model, _pyspark.{model_name})
    assert model.depth == 1 and model.numNodes == 3
    assert list(model.featureImportances) == [1.0]
    assert model.predict(Vectors.dense([1.0])) == 2.0
    assert model.predictLeaf(Vectors.dense([1.0])) == 1.0
    path = {str(tmp_path / "dependency-free-tree")!r}
    model.save(path)
    restored = Model.load(path)
    rows = restored.transform(data).select("prediction", "leaf").collect()
    assert [row.prediction for row in rows] == [0.0, 2.0]
    assert [row.leaf for row in rows] == [0.0, 1.0]
finally:
    spark.stop()
""")


def test_random_forest_weighted_predictions_trees_and_persistence(
    decision_tree_frame, tmp_path, native_operations_only,
):
    from pyspark import _pyspark
    from pyspark.ml.regression import (
        DecisionTreeRegressionModel,
        RandomForestRegressionModel,
        RandomForestRegressor,
    )

    frame = decision_tree_frame
    estimator = RandomForestRegressor(
        numTrees=3, maxDepth=1, seed=7, weightCol="weight", bootstrap=False,
        featureSubsetStrategy="all",
    )
    model = estimator.fit(frame)
    assert type(model) is RandomForestRegressionModel
    assert isinstance(model, _pyspark.RandomForestRegressionModel) and model.uid == estimator.uid
    assert model.getNumTrees == 3 and model.totalNumNodes == 9 and model.numFeatures == 2
    assert model.treeWeights == [1.0] * 3
    assert list(model.featureImportances) == pytest.approx([1.0, 0.0])
    assert "numTrees=3" in model.toDebugString
    assert model.trees is model.trees and model.copy().trees is model.trees
    assert len({tree.uid for tree in model.trees}) == 3
    for tree in model.trees:
        assert type(tree) is DecisionTreeRegressionModel and tree.depth == 1
        assert isinstance(tree, _pyspark.DecisionTreeRegressionModel) and tree.numNodes == 3
    del tree
    for features, prediction, leaf in [
        (Vectors.sparse(2, [1], [5.0]), 1.5, 0.0),
        (Vectors.dense([1.0, 5.0]), 8.5, 1.0),
    ]:
        assert model.predict(features) == pytest.approx(prediction)
        assert list(model.predictLeaf(features)) == [leaf] * 3
    model.setPredictionCol("fitted").setLeafCol("leaves")
    values = _pyspark._ml_params(model)[0]
    assert values["predictionCol"] == "fitted" and values["leafCol"] == "leaves"
    rows = model.transform(frame).select("fitted", "leaves").collect()
    expected = [1.5, 1.5, 8.5, 8.5]
    assert [row.fitted for row in rows] == pytest.approx(expected)
    assert [list(row.leaves) for row in rows] == [[0.0] * 3] * 2 + [[1.0] * 3] * 2
    override = model.transform(frame, {model.predictionCol: "override", model.leafCol: "other_leaves"})
    assert override.select("override", "other_leaves").count() == 4
    assert model.getPredictionCol() == "fitted" and model.getLeafCol() == "leaves"
    single = estimator.fit(frame, {estimator.numTrees: 1, estimator.maxDepth: 0})
    assert single.getNumTrees == 1 and single.totalNumNodes == 1
    assert single.predict(Vectors.dense([0.0, 5.0])) == pytest.approx(5.0)
    assert estimator.getNumTrees() == 3 and estimator.getMaxDepth() == 1

    path = str(tmp_path / "forest-model")
    model.write().overwrite().save(path)
    restored = RandomForestRegressionModel.load(path)
    assert type(restored) is RandomForestRegressionModel and restored.uid == model.uid
    assert restored.getNumTrees == 3 and restored.totalNumNodes == 9
    assert all(type(tree) is DecisionTreeRegressionModel for tree in restored.trees)
    predictions = restored.transform(frame).select("fitted", "leaves")
    child_predictions = restored.trees[0].transform(frame).select("prediction")
    del restored
    gc.collect()
    assert predictions.collect() == rows
    assert [row.prediction for row in child_predictions.collect()] == pytest.approx(expected)
    path = str(tmp_path / "forest-estimator")
    writer = estimator.write()
    estimator.setNumTrees(2).setFeatureSubsetStrategy("sqrt").setBootstrap(True)
    writer.save(path)
    loaded = RandomForestRegressor.load(path)
    assert loaded.getNumTrees() == 2 and loaded.getFeatureSubsetStrategy() == "sqrt"
    assert loaded.getBootstrap() is True and loaded.getWeightCol() == "weight"
    assert loaded.getSeed() == 7


@pytest.mark.parametrize(("module", "name", "kwargs", "num_trees"), [
    ("regression", "RandomForestRegressor", {"numTrees": 2, "bootstrap": False}, 2),
    ("regression", "GBTRegressor", {"maxIter": 1}, 1),
    ("classification", "RandomForestClassifier", {"numTrees": 2, "bootstrap": False}, 2),
    ("classification", "GBTClassifier", {"maxIter": 1}, 1),
])
def test_live_ensemble_without_optional_python_dependencies(session, tmp_path, module, name, kwargs, num_trees):
    from _standard_ml_cases import without_optional_dependencies

    model_cls = name.replace("Regressor", "RegressionModel").replace("Classifier", "ClassificationModel")
    # GBT fits regression trees to the gradients even for classification.
    tree_model_cls = (
        "DecisionTreeClassificationModel" if name == "RandomForestClassifier" else "DecisionTreeRegressionModel"
    )
    without_optional_dependencies(f"""
import os
from pyspark import _pyspark
from pyspark.sql import SparkSession
from pyspark.ml.linalg import Vectors
from pyspark.ml.{module} import {name}, {model_cls}

spark = SparkSession.builder.remote(os.environ["SPARK_REMOTE"]).getOrCreate()
try:
    data = spark.createDataFrame([
        (0.0, Vectors.sparse(1, [], [])), (1.0, Vectors.dense([1.0])),
    ], ["label", "features"])
    model = {name}(
        maxDepth=1, seed=7, leafCol="leaves", **{kwargs!r},
    ).fit(data)
    assert isinstance(model, _pyspark.{model_cls})
    assert model.getNumTrees == {num_trees} and model.totalNumNodes == 3 * {num_trees}
    assert all(isinstance(tree, _pyspark.{tree_model_cls}) for tree in model.trees)
    assert list(model.featureImportances) == [1.0]
    assert model.predict(Vectors.dense([1.0])) == 1.0
    assert list(model.predictLeaf(Vectors.dense([1.0]))) == [1.0] * {num_trees}
    path = {str(tmp_path / "dependency-free-ensemble")!r}
    model.save(path)
    restored = {model_cls}.load(path)
    rows = restored.transform(data).select("prediction", "leaves").collect()
    assert [row.prediction for row in rows] == [0.0, 1.0]
    assert [list(row.leaves) for row in rows] == [[0.0] * {num_trees}, [1.0] * {num_trees}]
finally:
    spark.stop()
""")


def test_gbt_weighted_iterations_validation_and_persistence(session, tmp_path, native_operations_only):
    from pyspark.ml.regression import DecisionTreeRegressionModel, GBTRegressionModel, GBTRegressor

    # The held-out labels equal the first tree's predictions. Training more trees improves
    # the training loss, while the validation set selects just the first tree.
    rows = []
    for x, (label, weight, validation_label) in enumerate([
        (0.0, 1.0, 1.5), (2.0, 3.0, 1.5), (6.0, 3.0, 6.5), (8.0, 1.0, 6.5),
    ]):
        features = Vectors.dense([float(x)])
        rows.extend([(label, features, weight, False), (validation_label, features, weight, True)])
    frame = session.createDataFrame(rows, ["label", "features", "weight", "validation"]).coalesce(1)
    train = frame.filter("not validation")
    estimator = GBTRegressor(maxDepth=1, maxIter=3, stepSize=0.25, weightCol="weight", seed=7)
    model = estimator.fit(train)
    assert type(model) is GBTRegressionModel and model.uid == estimator.uid
    assert model.treeWeights == [1.0, 0.25, 0.25]
    assert model.getNumTrees == len(model.trees) == 3 and model.totalNumNodes == 9
    assert all(type(tree) is DecisionTreeRegressionModel for tree in model.trees)
    assert list(model.featureImportances) == [1.0]
    # Spark 4.3.0 reference values, including the effect of weightCol on iteration losses.
    squared = [0.75, 0.5089285714, 0.3010659621]
    assert model.evaluateEachIteration(train, "squared") == pytest.approx(squared)
    absolute = [0.75, 0.6428571429, 0.5433673469]
    assert model.evaluateEachIteration(train, "absolute") == pytest.approx(absolute)
    model.setPredictionCol("estimate").setLeafCol("leaves")
    predictions = model.transform(train).orderBy("label").select("estimate", "leaves").collect()
    expected = [0.6505102041, 1.5076530612, 6.5076530612, 7.3035714286]
    assert [r.estimate for r in predictions] == pytest.approx(expected)
    assert [list(r.leaves) for r in predictions] == [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 1]]
    assert model.predict(Vectors.sparse(1, [], [])) == pytest.approx(predictions[0].estimate)
    assert list(model.predictLeaf(Vectors.dense([3.0]))) == [1.0] * 3

    estimator_path = str(tmp_path / "gbt-estimator")
    estimator.save(estimator_path)
    loaded = GBTRegressor.load(estimator_path)
    assert type(loaded) is GBTRegressor and loaded.uid == estimator.uid
    early = loaded.fit(frame, {loaded.validationIndicatorCol: "validation"})
    assert early.getNumTrees == 1
    assert early.evaluateEachIteration(train, "squared") == pytest.approx(squared[:1])
    assert not loaded.isSet(loaded.validationIndicatorCol)
    path = str(tmp_path / "gbt-model")
    model.save(path)
    restored = GBTRegressionModel.load(path)
    assert type(restored) is GBTRegressionModel and restored.uid == model.uid
    assert restored.evaluateEachIteration(train, "squared") == pytest.approx(squared)
    pending = restored.transform(train).orderBy("label").select("estimate", "leaves")
    del restored
    gc.collect()
    assert pending.collect() == predictions


@pytest.fixture
def weighted_classes(session):
    left = Vectors.sparse(2, [1], [5.0])
    right = Vectors.dense([1.0, 5.0])
    return session.createDataFrame([
        (0, left, 0.0, 3.0), (1, left, 1.0, 1.0),
        (2, right, 1.0, 1.0), (3, right, 2.0, 3.0),
    ], ["id", "features", "label", "weight"]).coalesce(1)


def test_classification_tree_thresholds_and_persistence(
    weighted_classes, tmp_path, native_operations_only,
):
    from pyspark.ml.classification import DecisionTreeClassificationModel, DecisionTreeClassifier

    data = weighted_classes
    estimator = DecisionTreeClassifier(
        maxDepth=1, seed=7, weightCol="weight", impurity="entropy", pruneTree=False, leafCol="leaf",
    )
    model = estimator.fit(data)
    assert type(model) is DecisionTreeClassificationModel and model.uid == estimator.uid
    assert (model.numClasses, model.numFeatures, model.depth, model.numNodes) == (3, 2, 1, 3)
    assert list(model.featureImportances) == [1.0, 0.0]
    for features, raw, probabilities, prediction, leaf in [
        (Vectors.sparse(2, [1], [5.0]), [3, 1, 0], [0.75, 0.25, 0.0], 0.0, 0.0),
        (Vectors.dense([1., 5.]), [0, 1, 3], [0.0, 0.25, 0.75], 2.0, 1.0),
    ]:
        assert list(model.predictRaw(features)) == raw
        assert list(model.predictProbability(features)) == probabilities
        assert model.predict(features) == prediction and model.predictLeaf(features) == leaf

    thresholds = [1.0, 0.1, 1.0]

    def results(frame):
        return [
            (row.prediction, list(row.rawPrediction), list(row.probability), row.leaf)
            for row in frame.orderBy("id").select("prediction", "rawPrediction", "probability", "leaf").collect()
        ]

    plain = results(model.transform(data))
    overridden = results(model.transform(data, {model.thresholds: thresholds}))
    assert [row[0] for row in plain] == [0.0, 0.0, 2.0, 2.0]
    assert overridden == [(1.0, *row[1:]) for row in plain]
    assert not model.isSet(model.thresholds)
    # PySpark's point prediction reads the fitted tree. Transform applies the copy's thresholds.
    assert model.copy({model.thresholds: thresholds}).predict(Vectors.dense([0., 5.])) == 0.0

    path = str(tmp_path / "classifier")
    estimator.setThresholds(thresholds).save(path)
    loaded = DecisionTreeClassifier.load(path)
    assert type(loaded) is DecisionTreeClassifier and loaded.uid == estimator.uid
    assert loaded.getThresholds() == thresholds and loaded.getPruneTree() is False
    assert results(loaded.fit(data).transform(data)) == overridden
    path = str(tmp_path / "tree-model")
    model.setThresholds(thresholds).save(path)
    restored = DecisionTreeClassificationModel.load(path)
    assert type(restored) is DecisionTreeClassificationModel and restored.uid == model.uid
    pending = restored.transform(data)
    del restored
    gc.collect()
    assert results(pending) == overridden


def test_random_forest_classifier_child_uses_standard_tree_model(weighted_classes):
    from pyspark.ml.classification import DecisionTreeClassificationModel, RandomForestClassifier

    parent = RandomForestClassifier(
        numTrees=1, maxDepth=1, seed=7, bootstrap=False, featureSubsetStrategy="all", weightCol="weight",
    ).fit(weighted_classes)
    tree = parent.trees[0]
    assert type(tree) is DecisionTreeClassificationModel
    predictions = tree.setThresholds([1.0, 0.1, 1.0]).transform(weighted_classes)
    del tree, parent
    gc.collect()
    assert [row.prediction for row in predictions.select("prediction").collect()] == [1.0] * 4


@pytest.mark.parametrize("binary", [True, False], ids=["binary", "multiclass"])
def test_random_forest_classifier_summaries_and_persistence(
    weighted_classes, tmp_path, native_operations_only, binary,
):
    from pyspark.ml import classification as ml
    from pyspark.sql.functions import expr

    data = weighted_classes
    if binary:
        data = data.withColumn("label", expr("CAST(id % 2 AS DOUBLE)"))
    estimator = ml.RandomForestClassifier(
        numTrees=2, bootstrap=False, featureSubsetStrategy="all", seed=7,
        maxDepth=1, weightCol="weight", leafCol="leaves",
    )
    model = estimator.fit(data)
    assert type(model) is ml.RandomForestClassificationModel and model.uid == estimator.uid
    assert model.hasSummary and model.numClasses == (2 if binary else 3)
    if binary:
        training_cls = ml.BinaryRandomForestClassificationTrainingSummary
        evaluation_cls = ml.BinaryRandomForestClassificationSummary
    else:
        training_cls = ml.RandomForestClassificationTrainingSummary
        evaluation_cls = ml.RandomForestClassificationSummary
    training = model.summary
    evaluation = model.evaluate(data)
    assert type(training) is training_cls and type(evaluation) is evaluation_cls
    assert isinstance(training, evaluation_cls)
    for summary in (training, evaluation):
        assert summary.accuracy == pytest.approx(0.75) and summary.weightCol == "weight"
        if binary:
            assert summary.areaUnderROC == pytest.approx(0.75)

    right = Vectors.dense([1.0, 5.0])
    assert list(model.predictRaw(right)) == ([0.5, 1.5] if binary else [0.0, 0.5, 1.5])
    assert list(model.predictProbability(right)) == ([0.25, 0.75] if binary else [0.0, 0.25, 0.75])
    assert list(model.predictLeaf(right)) == [1.0, 1.0]
    thresholds = [1.0, 0.1] if binary else [1.0, 0.1, 1.0]
    copied = model.copy({model.thresholds: thresholds})
    assert not model.isSet(model.thresholds)
    path = str(tmp_path / "forest-model")
    copied.save(path)
    restored = ml.RandomForestClassificationModel.load(path)
    assert type(restored) is ml.RandomForestClassificationModel and restored.uid == model.uid
    assert not restored.hasSummary and restored.getThresholds() == thresholds
    assert type(restored.evaluate(data)) is evaluation_cls
    pending = restored.transform(data).select("prediction")
    del restored
    gc.collect()
    assert [row.prediction for row in pending.collect()] == [1.0] * 4


def test_gbt_classifier_weighted_iterations_and_validation(session, tmp_path, native_operations_only):
    from pyspark.ml.classification import GBTClassificationModel, GBTClassifier
    from pyspark.ml.regression import DecisionTreeRegressionModel

    left = Vectors.sparse(2, [1], [5.0])
    right = Vectors.dense([1.0, 5.0])
    data = session.createDataFrame([
        (0.0, left, 3.0, False), (1.0, left, 1.0, False),
        (0.0, right, 1.0, False), (1.0, right, 3.0, False),
        (1.0, left, 1.0, True), (0.0, right, 1.0, True),
    ], ["label", "features", "weight", "validation"]).coalesce(1)
    train = data.filter("not validation")
    estimator = GBTClassifier(maxDepth=1, maxIter=3, stepSize=0.25, weightCol="weight", seed=7)
    model = estimator.fit(train)
    assert type(model) is GBTClassificationModel and model.uid == estimator.uid
    assert model.treeWeights == [1.0, 0.25, 0.25]
    assert all(type(tree) is DecisionTreeRegressionModel for tree in model.trees)
    # Spark 4.3.0 reference values on the weighted training rows and opposite held-out labels.
    losses = [1.1265233750, 1.1253687725, 1.1249371976]
    assert model.evaluateEachIteration(train) == pytest.approx(losses)
    assert model.evaluateEachIteration(data.filter("validation")) == pytest.approx([
        2.6265233750, 2.6821930367, 2.7164375838,
    ])
    assert list(model.predictRaw(left)) == pytest.approx([0.5305001287, -0.5305001287])
    assert list(model.predictProbability(left)) == pytest.approx([0.7428816494, 0.2571183506])
    assert list(model.predictLeaf(right)) == [1.0, 1.0, 1.0]

    estimator_path = str(tmp_path / "gbt-estimator")
    estimator.save(estimator_path)
    loaded = GBTClassifier.load(estimator_path)
    early = loaded.fit(data, {loaded.validationIndicatorCol: "validation"})
    assert early.getNumTrees == 1 and early.evaluateEachIteration(train) == pytest.approx(losses[:1])
    assert not loaded.isSet(loaded.validationIndicatorCol)

    copied = model.copy({model.thresholds: [1.0, 0.1]})
    assert copied.trees is model.trees and not model.isSet(model.thresholds)
    assert copied.predict(left) == 0.0
    path = str(tmp_path / "gbt-model")
    copied.save(path)
    restored = GBTClassificationModel.load(path)
    assert restored.uid == model.uid and restored.getThresholds() == [1.0, 0.1]
    assert restored.evaluateEachIteration(train) == pytest.approx(losses)
    pending = restored.transform(train).select("prediction")
    del restored
    gc.collect()
    assert [row.prediction for row in pending.collect()] == [1.0] * 4


def test_naive_bayes_weighted_gaussian_model_and_persistence(session, tmp_path, native_operations_only):
    from pyspark.ml.classification import NaiveBayes, NaiveBayesModel

    train = session.createDataFrame([
        (0.0, Vectors.sparse(2, [], []), 1.0), (0.0, Vectors.dense([2.0, 4.0]), 3.0),
        (1.0, Vectors.dense([4.0, 1.0]), 1.0), (1.0, Vectors.dense([6.0, 3.0]), 1.0),
    ], ["label", "features", "weight"])
    estimator = NaiveBayes(weightCol="weight")
    path = str(tmp_path / "bayes-estimator")
    estimator.save(path)
    loaded = NaiveBayes.load(path)
    model = loaded.fit(train, {loaded.modelType: "gaussian"})
    assert loaded.getModelType() == "multinomial"
    assert type(model) is NaiveBayesModel and model.uid == estimator.uid
    assert (model.numClasses, model.numFeatures) == (2, 2)
    # Rows index classes and columns index features in both Gaussian parameter matrices.
    assert list(model.pi) == pytest.approx([-0.4054651081, -1.0986122887])
    assert model.theta.toArray().tolist() == [[1.5, 3.0], [5.0, 2.0]]
    assert model.sigma.toArray().ravel().tolist() == pytest.approx([0.75, 3.0, 1.0, 1.0])

    point = Vectors.dense([3.0, 2.5])
    probabilities = [0.7049569389, 0.2950430611]
    assert list(model.predictProbability(point)) == pytest.approx(probabilities)
    assert list(model.predictRaw(point)) == pytest.approx([-2.3525968787, -3.2236122847])
    assert model.predict(point) == 0.0
    copied = model.copy({model.thresholds: [1.0, 0.1]})
    assert not model.isSet(model.thresholds)
    path = str(tmp_path / "bayes-model")
    copied.save(path)
    restored = NaiveBayesModel.load(path)
    assert restored.uid == model.uid and restored.getModelType() == "gaussian"
    assert restored.getThresholds() == [1.0, 0.1]
    test = session.createDataFrame([(point,)], ["features"])
    pending = restored.transform(test).select("prediction", "probability")
    del restored
    gc.collect()
    row = pending.first()
    assert row.prediction == 1.0 and list(row.probability) == pytest.approx(probabilities)


def test_perceptron_weights_summaries_and_persistence(session, tmp_path, native_operations_only):
    from pyspark.ml.classification import (
        MultilayerPerceptronClassificationModel,
        MultilayerPerceptronClassificationSummary,
        MultilayerPerceptronClassificationTrainingSummary,
        MultilayerPerceptronClassifier,
    )
    from pyspark.sql.functions import col

    data = session.createDataFrame([
        (0.0, Vectors.dense([-1.0, -1.0])),
        (1.0, Vectors.sparse(2, {0: 1.0})),
        (2.0, Vectors.sparse(2, {1: 1.0})),
    ], ["label", "features"]).coalesce(1)
    initial = Vectors.sparse(9, {0: -0.5, 1: 0.5, 3: -0.5, 5: 0.5})
    estimator = MultilayerPerceptronClassifier(
        layers=[2, 3], initialWeights=initial, maxIter=2, tol=0.0, seed=7,
        solver="gd", blockSize=3, stepSize=0.2,
    )
    path = str(tmp_path / "mlp-estimator")
    estimator.save(path)
    loaded = MultilayerPerceptronClassifier.load(path)
    assert loaded.uid == estimator.uid and loaded.getInitialWeights() == initial
    model = loaded.fit(data)
    assert type(model) is MultilayerPerceptronClassificationModel and model.uid == estimator.uid
    assert (model.numFeatures, model.numClasses) == (2, 3)
    # Spark 4.3.0 reference values after two gradient descent iterations.
    assert list(model.weights) == pytest.approx([
        -0.5640699451, 0.5846561806, -0.0205862355, -0.5640699451, -0.0205862355,
        0.5846561806, -0.0085936933, 0.0042968466, 0.0042968466,
    ])
    point = Vectors.dense([1.0, 0.0])
    assert model.predict(point) == 1.0
    assert list(model.predictRaw(point)) == pytest.approx([-0.5726636383, 0.5889530272, -0.0162893889])
    assert list(model.predictProbability(point)) == pytest.approx([0.1683662965, 0.5379462284, 0.2936874750])
    assert model.hasSummary
    training = model.summary()
    assert type(training) is MultilayerPerceptronClassificationTrainingSummary
    assert training.totalIterations == 2 and training.accuracy == 1.0
    assert training.objectiveHistory == pytest.approx([0.5765068256, 0.5464731723, 0.5189975859])
    relabeled = data.withColumn("label", (col("label") + 1.0) % 3.0)
    evaluation = model.evaluate(relabeled)
    assert type(evaluation) is MultilayerPerceptronClassificationSummary and evaluation.accuracy == 0.0

    path = str(tmp_path / "mlp-model")
    model.copy({model.thresholds: [1.0, 1.0, 0.1]}).save(path)
    assert not model.isSet(model.thresholds)
    restored = MultilayerPerceptronClassificationModel.load(path)
    assert restored.uid == model.uid and restored.getThresholds() == [1.0, 1.0, 0.1]
    assert not restored.hasSummary
    with pytest.raises(RuntimeError, match="No training summary available"):
        restored.summary()
    assert type(restored.evaluate(data)) is MultilayerPerceptronClassificationSummary
    pending = restored.transform(data).select("prediction")
    del restored
    gc.collect()
    assert [row.prediction for row in pending.collect()] == [2.0] * 3


def test_fm_classifier_interaction_weighted_summaries_and_persistence(
    session, tmp_path, native_operations_only,
):
    from math import exp

    from pyspark.ml.classification import (
        FMClassificationModel,
        FMClassificationSummary,
        FMClassificationTrainingSummary,
        FMClassifier,
    )

    train = session.createDataFrame([
        (Vectors.dense(x, y), float(x * y > 0), 1.0)
        for x in (-1.0, 1.0) for y in (-1.0, 1.0)
    ], ["features", "label", "weight"]).coalesce(1)
    estimator = FMClassifier(factorSize=2, maxIter=3, solver="gd", seed=17)
    estimator.set(estimator.weightCol, "weight")
    path = str(tmp_path / "estimator")
    estimator.save(path)
    loaded = FMClassifier.load(path)
    assert loaded.uid == estimator.uid and loaded.getWeightCol() == "weight"
    model = loaded.fit(train)
    assert type(model) is FMClassificationModel and model.uid == estimator.uid
    assert model.numClasses == model.numFeatures == 2
    factors = model.factors
    assert (factors.numRows, factors.numCols) == (2, 2)
    point = Vectors.sparse(2, {0: 2.0, 1: -1.0})
    interaction = sum(factors[0, j] * factors[1, j] for j in range(2))
    score = model.intercept + model.linear.dot(point) - 2.0 * interaction
    assert list(model.predictRaw(point)) == pytest.approx([-score, score])
    prob = 1.0 / (1.0 + exp(-score))
    assert list(model.predictProbability(point)) == pytest.approx([1.0 - prob, prob])

    training = model.summary()
    assert model.hasSummary and type(training) is FMClassificationTrainingSummary
    assert training.weightCol == "weight" and training.objectiveHistory
    predicted = model.predict(point)
    evaluation_data = session.createDataFrame(
        [(point, predicted, 3.0), (point, 1.0 - predicted, 1.0)], train.schema
    )
    evaluation = model.evaluate(evaluation_data)
    assert type(evaluation) is FMClassificationSummary
    assert evaluation.weightCol == "weight" and evaluation.accuracy == pytest.approx(0.75)

    path = str(tmp_path / "model")
    model.copy({model.thresholds: [1.0, 0.0]}).save(path)
    assert not model.isSet(model.thresholds)
    restored = FMClassificationModel.load(path)
    assert restored.uid == model.uid and restored.getThresholds() == [1.0, 0.0]
    assert not restored.hasSummary
    with pytest.raises(RuntimeError, match="No training summary available"):
        restored.summary()
    assert type(restored.evaluate(train)) is FMClassificationSummary
    pending = restored.transform(evaluation_data).select("prediction")
    del restored
    gc.collect()
    assert [row.prediction for row in pending.collect()] == [1.0, 1.0]


def test_one_vs_rest_native_class_fits_and_model_order(session, tmp_path, monkeypatch):
    import pyspark.ml.classification as classification
    from pyspark.ml.classification import (
        DecisionTreeClassificationModel,
        DecisionTreeClassifier,
        OneVsRest,
        OneVsRestModel,
    )

    def unexpected_python_fit(*args, **kwargs):
        pytest.fail("OneVsRest used the Python fit loop for a built-in classifier")

    monkeypatch.setattr(classification, "_one_vs_rest_fit", unexpected_python_fit)
    rows = [(float(i), Vectors.sparse(3, {i: 1.0})) for i in range(3)]
    data = session.createDataFrame(rows, ["label", "features"])
    base = DecisionTreeClassifier(maxDepth=1, seed=7)
    est = OneVsRest(classifier=base, parallelism=2, predictionCol="pred")
    est_path = str(tmp_path / "ovr")
    est._setDefault(parallelism=5)
    est.save(est_path)
    loaded = OneVsRest.load(est_path)
    assert loaded._defaultParamMap[loaded.parallelism] == 5 and loaded.getParallelism() == 2
    assert loaded.uid == est.uid and loaded.getClassifier().uid == base.uid
    model = loaded.fit(data)
    assert type(model) is OneVsRestModel and model.uid != est.uid
    assert len(model.models) == 3
    assert all(type(m) is DecisionTreeClassificationModel and m.uid == base.uid for m in model.models)

    def predictions(model):
        return [r.pred for r in model.transform(data).orderBy("label").select("pred").collect()]

    assert predictions(model) == [0.0, 1.0, 2.0]
    model_path = str(tmp_path / "model")
    model.save(model_path)
    restored = OneVsRestModel.load(model_path)
    assert restored.uid == model.uid
    assert predictions(restored) == [0.0, 1.0, 2.0]
    restored.models.reverse()
    assert predictions(restored) == [2.0, 1.0, 0.0]

    base._setDefault(impurity="entropy")
    defaults = OneVsRest()._setDefault(
        classifier=base, labelCol="target", featuresCol="input", predictionCol="result",
    )
    renamed = data.toDF("target", "input")
    default_model = defaults.fit(renamed)
    assert default_model.getClassifier() is base and not default_model.isSet("classifier")
    assert default_model.getFeaturesCol() == "input" and not default_model.isSet("featuresCol")
    assert [m.getImpurity() for m in default_model.models] == ["entropy"] * 3
    assert [r.result for r in default_model.transform(renamed).orderBy("target").collect()] == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("instance_hook", [False, True], ids=["subclass", "instance"])
def test_one_vs_rest_calls_custom_classifier_fit_for_each_binary_problem(session, instance_hook):
    from pyspark.ml.classification import DecisionTreeClassifier, OneVsRest, OneVsRestModel

    calls = []

    def record(estimator, dataset):
        label = estimator.getLabelCol()
        calls.append([r[0] for r in dataset.orderBy("label").select(label).collect()])

    class RecordingTree(DecisionTreeClassifier):
        def _fit(self, dataset):
            record(self, dataset)
            return super()._fit(dataset)

    rows = [(float(i), Vectors.sparse(3, {i: 1.0})) for i in range(3)]
    data = session.createDataFrame(rows, ["label", "features"])
    if instance_hook:
        classifier = DecisionTreeClassifier(maxDepth=1, seed=7)
        original_fit = classifier.fit

        def fit(dataset, params):
            record(classifier.copy(params), dataset)
            return original_fit(dataset, params)

        classifier.fit = fit
    else:
        classifier = RecordingTree(maxDepth=1, seed=7)
    model = OneVsRest(classifier=classifier, parallelism=1).fit(data)
    assert calls == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert type(model) is OneVsRestModel and model.getClassifier() is classifier
    assert [r.prediction for r in model.transform(data).orderBy("label").collect()] == [0.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "name, options, cluster_sizes",
    [
        ("KMeans", {"k": 2}, [2, 2]),
        # The divisibility threshold leaves two of the four requested clusters empty.
        ("BisectingKMeans", {"k": 4, "minDivisibleClusterSize": 0.75}, [2, 2, 0, 0]),
    ],
    ids=["KMeans", "BisectingKMeans"],
)
def test_weighted_clusters_summary_and_persistence(
    session, tmp_path, native_operations_only, name, options, cluster_sizes,
):
    import numpy as np
    import pyspark.ml.clustering as ml

    estimator_cls = getattr(ml, name)
    model_cls = getattr(ml, name + "Model")

    points = [(0.0, 1.0), (2.0, 3.0), (10.0, 3.0), (14.0, 1.0)]
    data = session.createDataFrame(
        [(i, Vectors.dense([x]), w) for i, (x, w) in enumerate(points)],
        ["id", "features", "weight"],
    )
    estimator = estimator_cls(**options, seed=42, weightCol="weight", predictionCol="group")
    model = estimator.fit(data)
    assert type(model) is model_cls and model.uid == estimator.uid and model.numFeatures == 1
    centers = model.clusterCenters()
    assert len(centers) == 2
    assert all(isinstance(c, np.ndarray) and c.shape == (1,) for c in centers)
    left = model.predict(Vectors.sparse(1, {}))
    right = model.predict(Vectors.dense([14.0]))
    assert (centers[left][0], centers[right][0]) == pytest.approx((1.5, 11.0))

    assert model.hasSummary
    summary = model.summary
    assert type(summary) is getattr(ml, name + "Summary") and summary.k == estimator.getK()
    assert summary.featuresCol == "features" and summary.predictionCol == "group"
    assert summary.clusterSizes == cluster_sizes and 0 < summary.numIter <= estimator.getMaxIter()
    assert summary.trainingCost == pytest.approx(15.0)
    if name == "BisectingKMeans":
        with pytest.warns(FutureWarning, match="Deprecated in 3.0.0"):
            assert model.computeCost(data) == pytest.approx(12.5)
    assert summary.cluster.columns == ["group"]
    expected = [left, left, right, right]
    assert [r.group for r in summary.predictions.orderBy("id").select("group").collect()] == expected

    estimator_path = str(tmp_path / "estimator")
    estimator.save(estimator_path)
    restored_estimator = estimator_cls.load(estimator_path)
    assert restored_estimator.uid == estimator.uid and restored_estimator.getWeightCol() == "weight"
    model_path = str(tmp_path / "model")
    model.save(model_path)
    restored = model_cls.load(model_path)
    assert restored.uid == model.uid and not restored.hasSummary
    with pytest.raises(RuntimeError, match=f"No training summary available for this {name}Model"):
        _ = restored.summary
    pending = restored.transform(data).orderBy("id").select("group")
    del restored
    gc.collect()
    assert [r.group for r in pending.collect()] == expected


def test_gaussian_mixture_weighted_components_and_persistence(session, tmp_path, native_operations_only):
    import numpy as np
    from pyspark.ml.clustering import GaussianMixture, GaussianMixtureModel, GaussianMixtureSummary
    from pyspark.ml.stat import MultivariateGaussian

    points = [(-6.0, 1.0), (-5.0, 2.0), (-4.0, 1.0), (4.0, 1.0), (5.0, 2.0), (6.0, 5.0)]
    data = session.createDataFrame(
        [(i, Vectors.dense([x]), w) for i, (x, w) in enumerate(points)], ["id", "features", "weight"],
    ).coalesce(1)
    estimator = GaussianMixture(
        k=2, seed=42, tol=1e-8, weightCol="weight", predictionCol="group", probabilityCol="posterior",
    )
    model = estimator.fit(data)
    assert type(model) is GaussianMixtureModel and model.uid == estimator.uid and model.numFeatures == 1
    components = model.gaussians
    assert len(components) == 2 and all(isinstance(c, MultivariateGaussian) for c in components)
    left, right = sorted(range(2), key=lambda i: components[i].mean[0])
    weights = model.weights
    for i, weight, mean in [(left, 1 / 3, -5.0), (right, 2 / 3, 5.5)]:
        assert weights[i] == pytest.approx(weight)
        assert components[i].mean[0] == pytest.approx(mean)
        assert components[i].cov[0, 0] == pytest.approx(0.5)
    assert model.gaussiansDF.columns == ["mean", "cov"]

    for point, expected in [(Vectors.dense([-5.0]), left), (Vectors.sparse(1, {0: 5.0}), right)]:
        probabilities = model.predictProbability(point)
        assert sum(probabilities) == pytest.approx(1.0) and probabilities[expected] > 0.999
        assert model.predict(point) == expected

    summary = model.summary
    assert model.hasSummary and type(summary) is GaussianMixtureSummary
    assert summary.clusterSizes == [3, 3] and summary.logLikelihood == pytest.approx(-20.50654933)
    assert summary.probabilityCol == "posterior" and summary.probability.columns == ["posterior"]
    expected_labels = [left] * 3 + [right] * 3
    assert [r.group for r in summary.predictions.orderBy("id").select("group").collect()] == expected_labels

    estimator_path, model_path = str(tmp_path / "estimator"), str(tmp_path / "model")
    estimator.save(estimator_path)
    restored_estimator = GaussianMixture.load(estimator_path)
    assert restored_estimator.uid == estimator.uid and restored_estimator.getWeightCol() == "weight"
    model.save(model_path)
    restored = GaussianMixtureModel.load(model_path)
    assert restored.uid == model.uid and not restored.hasSummary
    with pytest.raises(RuntimeError, match="No training summary available for this GaussianMixtureModel"):
        _ = restored.summary
    pending = restored.transform(data).orderBy("id").select("group", "posterior")
    del restored
    gc.collect()
    rows = pending.collect()
    assert [r.group for r in rows] == expected_labels
    assert [np.argmax(r.posterior) for r in rows] == expected_labels


@pytest.mark.parametrize("optimizer", ["online", "em"])
def test_lda_topics_model_type_and_persistence(session, tmp_path, native_operations_only, optimizer):
    import numpy as np
    from pyspark.ml.clustering import LDA, DistributedLDAModel, LDAModel, LocalLDAModel

    docs = session.createDataFrame(
        [
            (0, Vectors.sparse(4, {0: 6.0, 1: 3.0})),
            (1, Vectors.dense([4.0, 5.0, 0.0, 0.0])),
            (2, Vectors.sparse(4, {2: 5.0, 3: 3.0})),
            (3, Vectors.dense([0.0, 0.0, 2.0, 7.0])),
            (4, Vectors.sparse(4, {})),
        ],
        ["id", "terms"],
    ).coalesce(1)
    est = LDA(
        k=2,
        seed=19,
        maxIter=4,
        optimizer=optimizer,
        subsamplingRate=1.0,
        featuresCol="terms",
        topicDistributionCol="posterior",
    )
    model = est.fit(docs)
    distributed = optimizer == "em"
    model_cls = DistributedLDAModel if distributed else LocalLDAModel
    assert type(model) is model_cls and isinstance(model, LDAModel) and model.uid == est.uid
    assert model.isDistributed() == distributed and model.vocabSize() == 4
    matrix = model.topicsMatrix().toArray()
    assert matrix.shape == (4, 2) and np.isfinite(matrix).all() and (matrix >= 0).all()
    topics = model.describeTopics(2).orderBy("topic").collect()
    assert [r.topic for r in topics] == [0, 1]
    assert all(len(r.termIndices) == len(r.termWeights) == 2 for r in topics)
    assert np.isfinite(model.logLikelihood(docs)) and np.isfinite(model.logPerplexity(docs))
    if distributed:
        local = model.toLocal()
        assert local is model.toLocal()
        assert type(local) is LocalLDAModel
        assert not local.isDistributed()
        np.testing.assert_allclose(local.topicsMatrix().toArray(), matrix)
        assert np.isfinite(model.trainingLogLikelihood()) and np.isfinite(model.logPrior())

    est_path, model_path = str(tmp_path / "est"), str(tmp_path / "model")
    est.save(est_path)
    loaded_est = LDA.load(est_path)
    assert loaded_est.uid == est.uid and loaded_est.getOptimizer() == optimizer
    model.save(model_path)
    restored = model_cls.load(model_path)
    assert type(restored) is model_cls and restored.uid == model.uid
    np.testing.assert_allclose(restored.topicsMatrix().toArray(), matrix)
    original = [r.posterior.toArray() for r in model.transform(docs).orderBy("id").collect()]
    pending = restored.transform(docs).orderBy("id").select("posterior")
    del restored
    gc.collect()
    posterior = np.array([r.posterior.toArray() for r in pending.collect()])
    # A reloaded EM model creates a local inference model with a fresh random seed.
    np.testing.assert_allclose(posterior, original, atol=1e-4 if distributed else 0.0)
    np.testing.assert_allclose(posterior.sum(axis=1), [1, 1, 1, 1, 0])


def test_power_iteration_clustering_assignments_and_persistence(
    session, tmp_path, native_operations_only, monkeypatch,
):
    from pyspark.ml import clustering

    def python_helper(*args):
        pytest.fail("assignClusters used the Python helper relation")

    monkeypatch.setattr(clustering, "invoke_helper_relation", python_helper)
    edges = [
        (src, dst, 4.0 if (src < 2) == (dst < 2) else 0.01)
        for src in range(1, 6) for dst in range(src)
    ]
    graph = session.createDataFrame(edges, ["source", "destination", "affinity"]).coalesce(1)
    pic = clustering.PowerIterationClustering(
        k=2, maxIter=40, initMode="degree", srcCol="source", dstCol="destination",
    )
    unweighted = pic.assignClusters(graph)
    pic.setWeightCol("affinity")
    weighted = pic.assignClusters(graph)
    path = str(tmp_path / "pic")
    pic.save(path)
    restored = clustering.PowerIterationClustering.load(path)
    assert type(restored) is type(pic) and restored.uid == pic.uid
    assert restored.getWeightCol() == "affinity"

    def groups(assignments):
        assert assignments.schema.simpleString() == "struct<id:bigint,cluster:int>"
        by_cluster = {}
        for row in assignments.collect():
            by_cluster.setdefault(row.cluster, []).append(row.id)
        return sorted(sorted(vertices) for vertices in by_cluster.values())

    # Compare vertex groups independently of the cluster labels that Spark assigns.
    assert groups(unweighted) == [[0, 1, 2, 3, 4, 5]]
    assert groups(weighted) == groups(restored.assignClusters(graph)) == [[0, 1], [2, 3, 4, 5]]


def test_fpgrowth_lazy_model_tables_and_persistence(
    session, tmp_path, native_operations_only, monkeypatch,
):
    from _frequent_patterns import GOLDEN, assert_values, normalized
    from pyspark.ml.connect.proto import AttributeRelation
    from pyspark.ml.fpm import FPGrowth, FPGrowthModel
    from pyspark.sql.types import StructType

    def python_attribute_plan(*args):
        pytest.fail("FPGrowth used the Python model attribute request builder")

    monkeypatch.setattr(AttributeRelation, "plan", python_attribute_plan)
    case = next(case for case in GOLDEN["fpgrowth"] if case["id"] == "strings")
    estimator = FPGrowth(**case["values"])
    model = estimator.fit(session.sql(case["sql"]))
    assert type(model) is FPGrowthModel and model.uid == estimator.uid
    est_path, model_path = str(tmp_path / "estimator"), str(tmp_path / "model")
    estimator.save(est_path)
    model.save(model_path)
    restored_est = FPGrowth.load(est_path)
    assert restored_est.uid == estimator.uid and restored_est.getItemsCol() == "basket"
    restored = FPGrowthModel.load(model_path)
    assert type(restored) is FPGrowthModel and restored.uid == model.uid
    tables = {
        "itemsets": restored.freqItemsets,
        "rules": restored.associationRules,
        "predictions": restored.transform(session.sql(case["held"])),
    }
    del restored, model
    gc.collect()
    for name, table in tables.items():
        # Spark reads persisted itemsets from Parquet with nullable fields.
        assert table.schema.simpleString() == StructType.fromJson(case[name]["schema"]).simpleString()
        assert_values(normalized(table, name), case[name]["rows"])


def test_fpgrowth_subclass_creates_its_model_after_native_fit(session, native_operations_only):
    from pyspark.ml.fpm import FPGrowth, FPGrowthModel

    class BasketModel(FPGrowthModel):
        pass

    class BasketMiner(FPGrowth):
        def _create_model(self, remote_model):
            return BasketModel(remote_model)

        def _copyValues(self, to, extra=None):
            return super()._copyValues(to, extra).setPredictionCol("recommended")

    miner = BasketMiner(itemsCol="basket", minSupport=0.2)
    baskets = session.sql("SELECT array(1, 2) AS basket UNION ALL SELECT array(2, 3) AS basket")
    model = miner.fit(baskets)
    assert type(model) is BasketModel and model.uid == miner.uid
    assert model.getItemsCol() == "basket" and model.getPredictionCol() == "recommended"
    result = model.freqItemsets
    predictions = model.transform(baskets)
    del model
    gc.collect()
    assert result.count() == 5
    assert predictions.select("recommended").count() == 2

    # The last plan releases the custom factory's PySpark RemoteModelRef via the Python client.
    native_operations_only.undo()
    del predictions, result
    gc.collect()


def test_prefixspan_subclass_getters_are_captured_in_lazy_patterns(
    session, monkeypatch, native_operations_only,
):
    from pyspark.ml import fpm

    def python_helper(*args):
        pytest.fail("PrefixSpan used the Python helper relation")

    monkeypatch.setattr(fpm, "invoke_helper_relation", python_helper)

    class LongerPatterns(fpm.PrefixSpan):
        def getMaxPatternLength(self):
            return super().getMaxPatternLength() + 1

    events = session.sql(
        "SELECT array(array('a'), array('b')) AS events "
        "UNION ALL SELECT array(array('a'), array('b'), array('c')) AS events"
    )
    miner = LongerPatterns(minSupport=1.0, maxPatternLength=1, sequenceCol="events")
    patterns = miner.findFrequentSequentialPatterns(events)
    miner.setSequenceCol("changed")
    assert sorted((row.sequence, row.freq) for row in patterns.collect()) == [
        ([["a"]], 2), ([["a"], ["b"]], 2), ([["b"]], 2),
    ]


def test_als_reloaded_model_builds_lazy_recommendations_in_rust(
    session, tmp_path, monkeypatch, native_operations_only,
):
    from _als import GOLDEN, assert_frame, configured
    from pyspark.ml.connect.proto import AttributeRelation
    from pyspark.ml.recommendation import ALS, ALSModel
    from pyspark.sql.types import StructType

    def python_attribute_plan(*args):
        pytest.fail("ALSModel used the Python attribute relation")

    monkeypatch.setattr(AttributeRelation, "plan", python_attribute_plan)
    case = GOLDEN["cases"][0]
    estimator = configured(ALS, case["values"])
    model = estimator.fit(session.sql(GOLDEN["train"]).coalesce(1))
    assert type(model) is ALSModel and model.uid == estimator.uid
    estimator_path, model_path = str(tmp_path / "estimator"), str(tmp_path / "model")
    estimator.save(estimator_path)
    model.save(model_path)
    restored_estimator = ALS.load(estimator_path)
    assert restored_estimator.uid == estimator.uid
    assert restored_estimator.getSeed() == estimator.getSeed()
    restored = ALSModel.load(model_path)
    assert type(restored) is ALSModel and restored.uid == model.uid and restored.rank == case["rank"]
    tables = {
        "predictions": restored.transform(session.sql(GOLDEN["held"])),
        "user_factors": restored.userFactors,
        "item_factors": restored.itemFactors,
        "all_users": restored.recommendForAllUsers(2),
        "all_items": restored.recommendForAllItems(2),
        "user_subset": restored.recommendForUserSubset(session.sql(GOLDEN["users"]), 2),
        "item_subset": restored.recommendForItemSubset(session.sql(GOLDEN["items"]), 2),
    }
    del restored, model
    gc.collect()
    for key, frame in tables.items():
        expected = case[key]
        if key in ("user_factors", "item_factors"):
            # Spark reads saved factor tables from Parquet with nullable fields and array elements.
            schema = StructType.fromJson(expected["schema"]).toNullable()
            expected = {**expected, "schema": schema.jsonValue()}
        assert_frame(frame, expected)


@pytest.mark.parametrize("name", [
    "BinaryClassificationEvaluator", "RegressionEvaluator", "MulticlassClassificationEvaluator",
    "MultilabelClassificationEvaluator", "ClusteringEvaluator", "RankingEvaluator",
])
def test_standard_evaluator_executes_overrides_and_persistence_in_rust(
    session, tmp_path, native_operations_only, name,
):
    from _evaluators import FIXTURE, dataset
    from pyspark.ml import evaluation

    case = next(case for case in FIXTURE["cases"] if case["class"] == name)
    frame = dataset(session, FIXTURE["datasets"][case["dataset"]])
    cls = getattr(evaluation, name)
    evaluator = cls()
    override = {evaluator.getParam(k): v for k, v in case["values"].items()}
    assert evaluator.evaluate(frame, override) == pytest.approx(case["value"])
    assert not evaluator.isSet(evaluator.metricName)
    evaluator.setParams(**case["values"])
    path = str(tmp_path / "evaluator")
    evaluator.save(path)
    restored = cls.load(path)
    assert type(restored) is cls and restored.uid == evaluator.uid
    assert restored.isLargerBetter() is case["larger"]
    assert restored.evaluate(frame) == pytest.approx(case["value"])


def test_standard_vector_stages_transform_and_persist_in_rust(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import VectorAssembler, VectorSizeHint, VectorSlicer

    frame = session.createDataFrame([
        (0, Vectors.dense([2.0, 3.0]), 5.0),
        (1, Vectors.sparse(2, {0: 7.0}), 11.0),
        (2, Vectors.dense([13.0]), 17.0),
    ], ["id", "raw", "extra"])
    stages = [
        VectorSizeHint(inputCol="raw", size=2, handleInvalid="skip"),
        VectorAssembler(inputCols=["raw", "extra"], outputCol="features"),
        VectorSlicer(inputCol="features", outputCol="selected", indices=[1], names=["extra"]),
    ]
    for stage in stages:
        path = str(tmp_path / type(stage).__name__)
        stage.save(path)
        restored = type(stage).load(path)
        assert type(restored) is type(stage) and restored.uid == stage.uid
        frame = restored.transform(frame)

    rows = frame.orderBy("id").select("id", "selected").collect()
    assert [(row.id, list(row.selected)) for row in rows] == [(0, [3.0, 5.0]), (1, [0.0, 11.0])]
    attrs = frame.schema["selected"].metadata["ml_attr"]
    assert attrs["num_attrs"] == 2
    assert [attr["name"] for attr in attrs["attrs"]["numeric"]] == ["raw_1", "extra"]
    slicer = stages[-1]
    alternate = slicer.transform(frame, {slicer.outputCol: "other", slicer.names: ["raw_0"]})
    assert list(alternate.orderBy("id").first().other) == [3.0, 2.0]
    assert slicer.getOutputCol() == "selected" and slicer.getNames() == ["extra"]


def test_vector_transformer_uses_subclass_jvm_class(session, tmp_path, native_operations_only):
    import json

    from pyspark.ml.feature import VectorAssembler

    class CustomAssembler(VectorAssembler):
        pass

    stage = CustomAssembler(inputCols=["id"], outputCol="features")
    frame = session.range(1)
    original = stage.transform(frame)
    writer = stage.write()
    stage._java_obj = "org.apache.spark.ml.feature.FeatureHasher"
    assert original.first().features.size == 1
    assert stage.transform(frame).first().features.size == 1 << 18
    writer.save(str(tmp_path / "stage"))
    metadata = next((tmp_path / "stage" / "metadata").glob("part-*"))
    assert json.loads(metadata.read_text())["class"] == stage._java_obj

    stage._java_obj = None
    with pytest.raises(AssertionError):
        stage.transform(frame)
    with pytest.raises(AssertionError):
        writer.save(str(tmp_path / "invalid"))


def test_standard_text_stages_transform_and_persist_in_rust(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import NGram, RegexTokenizer, StopWordsRemover, Tokenizer

    frame = session.createDataFrame([(0, "The RED fox jumps"), (1, "And"), (2, "x")], ["id", "text"])
    stages = [
        Tokenizer(inputCol="text", outputCol="words"),
        RegexTokenizer(inputCol="text", outputCol="matched", pattern=r"\p{L}+", gaps=False,
                       minTokenLength=2, toLowercase=False),
        StopWordsRemover(inputCols=["words", "matched"], outputCols=["kept", "matchedKept"]),
        NGram(inputCol="matchedKept", outputCol="pairs", n=2),
    ]
    assert "the" in stages[2].getStopWords()
    assert "les" in StopWordsRemover.loadDefaultStopWords("french")
    for stage in stages:
        path = str(tmp_path / type(stage).__name__)
        stage.save(path)
        restored = type(stage).load(path)
        assert type(restored) is type(stage) and restored.uid == stage.uid
        frame = restored.transform(frame)

    rows = frame.orderBy("id").select("kept", "matchedKept", "pairs").collect()
    assert [(r.kept, r.matchedKept, r.pairs) for r in rows] == [
        (["red", "fox", "jumps"], ["RED", "fox", "jumps"], ["RED fox", "fox jumps"]),
        ([], [], []),
        (["x"], [], []),
    ]
    grams = stages[-1]
    alternate = grams.transform(frame, {grams.n: 1, grams.outputCol: "single"})
    assert alternate.orderBy("id").first().single == ["RED", "fox", "jumps"]
    assert grams.getN() == 2 and grams.getOutputCol() == "pairs"


def test_standard_sql_transformer_statement_override_and_persistence(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import SQLTransformer

    frame = session.createDataFrame([
        ("a", 2), ("a", None), ("b", 4),
    ], "category string, `item value` int")
    statement = "SELECT category, SUM(COALESCE(`item value`, 1)) AS total FROM __THIS__ GROUP BY category"
    stage = SQLTransformer(statement=statement)
    path = str(tmp_path / "sql")
    stage.save(path)
    loaded = SQLTransformer.load(path)
    assert type(loaded) is SQLTransformer and loaded.uid == stage.uid

    filtered = loaded.transform(frame, {loaded.statement: "SELECT category FROM __THIS__ WHERE `item value` IS NULL"})
    assert [row.category for row in filtered.collect()] == ["a"]
    assert loaded.getStatement() == statement
    grouped = loaded.transform(frame).orderBy("category")
    assert [(row.category, row.total) for row in grouped.collect()] == [("a", 3), ("b", 4)]


def test_standard_term_features_fit_transform_and_persist(session, tmp_path, native_operations_only):
    from math import log

    from pyspark.ml.feature import IDF, CountVectorizer, CountVectorizerModel, HashingTF, IDFModel

    frame = session.createDataFrame(
        [(0, ["red", "red", "red", "blue"]), (1, ["red", "blue", "green"]), (2, [])],
        ["id", "terms"],
    )

    def roundtrip(stage):
        path = str(tmp_path / stage.uid / type(stage).__name__)
        stage.save(path)
        restored = type(stage).load(path)
        assert type(restored) is type(stage) and restored.uid == stage.uid
        return restored

    hashing = roundtrip(HashingTF(inputCol="terms", outputCol="hashed", numFeatures=64))
    hashed = hashing.transform(frame).orderBy("id").first().hashed
    assert hashed.size == 64 and sorted(hashed.values) == [1, 3]
    binary = hashing.transform(frame, {hashing.binary: True}).orderBy("id").first().hashed
    assert list(binary.indices) == list(hashed.indices) and list(binary.values) == [1, 1]
    assert not hashing.getBinary()

    counter = roundtrip(CountVectorizer(inputCol="terms", outputCol="tf", vocabSize=2))
    vocab = counter.fit(frame, {counter.vocabSize: 3})
    assert type(vocab) is CountVectorizerModel and vocab.uid == counter.uid
    assert counter.getVocabSize() == 2 and vocab.getVocabSize() == 3
    vocab = roundtrip(vocab)
    assert vocab.vocabulary == ["red", "blue", "green"]
    counts = vocab.transform(frame)
    assert [list(r.tf) for r in counts.orderBy("id").collect()] == [[3, 1, 0], [1, 1, 1], [0, 0, 0]]

    idf = roundtrip(IDF(inputCol="tf", outputCol="weighted"))
    weights = idf.fit(counts, {idf.minDocFreq: 2})
    assert type(weights) is IDFModel and weights.uid == idf.uid
    weights = roundtrip(weights)
    assert weights.numDocs == 3 and weights.docFreq == [2, 2, 0]
    assert list(weights.idf) == pytest.approx([log(4 / 3), log(4 / 3), 0])
    weighted = weights.transform(counts)
    assert list(weighted.orderBy("id").first().weighted) == pytest.approx([3 * log(4 / 3), log(4 / 3), 0])

    explicit = CountVectorizerModel.from_vocabulary(
        ("blue", "red"), inputCol="terms", outputCol="fixed", minTF=2.0, binary=True,
    )
    explicit = roundtrip(explicit)
    assert explicit.vocabulary == ["blue", "red"] and explicit.getVocabSize() == 2
    assert [list(r.fixed) for r in explicit.transform(frame).orderBy("id").collect()] == [
        [0, 1], [0, 0], [0, 0],
    ]


def test_term_estimator_uses_subclass_operator_and_model_factory(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import IDF, CountVectorizerModel

    class Vocabulary(CountVectorizerModel):
        pass

    class CustomEstimator(IDF):
        def _create_model(self, remote_model):
            return Vocabulary(remote_model)

        def _copyValues(self, to, extra=None):
            return super()._copyValues(to, extra).setOutputCol("counts")

    stage = CustomEstimator(inputCol="terms", outputCol="unused")
    stage._java_obj = "org.apache.spark.ml.feature.CountVectorizer"
    path = tmp_path / "estimator"
    stage.save(str(path))
    metadata = next((path / "metadata").glob("part-*"))
    assert json.loads(metadata.read_text())["class"] == stage._java_obj

    docs = session.sql("SELECT array('a', 'b', 'a') AS terms")
    vocab = stage.fit(docs)
    assert type(vocab) is Vocabulary and vocab.uid == stage.uid
    assert vocab.vocabulary == ["a", "b"] and vocab.getOutputCol() == "counts"
    result = vocab.transform(docs)
    del vocab
    gc.collect()
    assert list(result.first().counts) == [2, 1]

    native_operations_only.undo()
    del result
    gc.collect()


def test_standard_word2vec_vocabulary_embeddings_and_synonyms(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import Word2Vec, Word2VecModel
    from pyspark.ml.linalg import DenseVector

    training = session.createDataFrame([
        (["red", "blue", "red"],), (["green", "red", "blue"],), (["rare", "green", "blue"],),
    ], ["words"]).coalesce(1)
    estimator = Word2Vec(inputCol="words", outputCol="embedding", vectorSize=3, minCount=1, seed=42)
    path = str(tmp_path / "estimator")
    estimator.save(path)
    loaded = Word2Vec.load(path)
    assert type(loaded) is Word2Vec and loaded.uid == estimator.uid
    model = loaded.fit(training, {loaded.minCount: 2})
    assert type(model) is Word2VecModel and model.uid == estimator.uid
    assert loaded.getMinCount() == 1 and model.getMinCount() == 2

    path = str(tmp_path / "model")
    model.save(path)
    restored = Word2VecModel.load(path)
    assert type(restored) is Word2VecModel and restored.uid == model.uid
    vocabulary = restored.getVectors()
    assert vocabulary.columns == ["word", "vector"]
    vectors = {r.word: r.vector for r in vocabulary.collect()}
    assert set(vectors) == {"red", "blue", "green"}
    assert all(isinstance(v, DenseVector) and len(v) == 3 for v in vectors.values())

    inputs = session.createDataFrame([(0, ["red", "blue", "red"]), (1, ["rare"]), (2, [])], ["id", "words"])
    rows = restored.transform(inputs, {restored.outputCol: "v"}).orderBy("id").collect()
    red, blue = vectors["red"], vectors["blue"]
    assert list(rows[0].v) == pytest.approx([(2 * r + b) / 3 for r, b in zip(red, blue)])
    assert list(rows[1].v) == list(rows[2].v) == [0.0, 0.0, 0.0]
    assert restored.getOutputCol() == "embedding"

    neighbors = restored.findSynonyms("red", 2)
    assert neighbors.columns == ["word", "similarity"]
    results = [(r.word, r.similarity) for r in neighbors.collect()]
    assert {word for word, _ in results} == {"green", "blue"}
    assert restored.findSynonymsArray("red", 2) == results
    for word, similarity in results:
        other = vectors[word]
        assert similarity == pytest.approx(red.dot(other) / (red.norm(2) * other.norm(2)), abs=1e-6)
    (nearest, similarity), = restored.findSynonymsArray(word=red, num=1)
    assert nearest == "red" and similarity == pytest.approx(1.0, abs=1e-6)


def test_standard_categorical_stages_encode_and_decode(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import (
        IndexToString,
        OneHotEncoder,
        OneHotEncoderModel,
        StringIndexer,
        StringIndexerModel,
    )

    def roundtrip(stage):
        path = str(tmp_path / type(stage).__name__)
        stage.save(path)
        restored = type(stage).load(path)
        assert type(restored) is type(stage) and restored.uid == stage.uid
        return restored

    def frame(rows):
        return session.createDataFrame(rows, "id int, color string, size string")

    train = frame([(0, "red", "S"), (1, "blue", "L"), (2, "red", "L")])
    test = frame([(0, "blue", "S"), (1, "new", "L"), (2, None, None)])
    indexer = roundtrip(StringIndexer(
        inputCols=["color", "size"], outputCols=["ci", "si"], handleInvalid="keep",
    ))
    indexed = indexer.fit(train, {indexer.stringOrderType: "alphabetAsc"})
    assert type(indexed) is StringIndexerModel and indexed.uid == indexer.uid
    assert indexer.getStringOrderType() == "frequencyDesc"
    indexed = roundtrip(indexed)
    assert indexed.labelsArray == [["blue", "red"], ["L", "S"]]
    indices = indexed.transform(test)
    assert indices.schema["ci"].metadata["ml_attr"]["vals"] == ["blue", "red", "__unknown"]
    assert [r.id for r in indexed.transform(test, {indexed.handleInvalid: "skip"}).select("id").collect()] == [0]

    encoder = roundtrip(OneHotEncoder(inputCols=["ci", "si"], outputCols=["cv", "sv"]))
    encoded = encoder.fit(indexed.transform(train))
    assert type(encoded) is OneHotEncoderModel and encoded.uid == encoder.uid
    encoded = roundtrip(encoded)
    assert encoded.categorySizes == [3, 3]
    decoder = roundtrip(IndexToString(inputCol="ci", outputCol="decoded"))
    rows = decoder.transform(encoded.transform(indices)).orderBy("id").collect()
    assert [(r.ci, r.si, list(r.cv), list(r.sv), r.decoded) for r in rows] == [
        (0, 1, [1, 0], [0, 1], "blue"),
        (2, 0, [0, 0], [1, 0], "__unknown"),
        (2, 2, [0, 0], [0, 0], "__unknown"),
    ]
    full = encoded.transform(indices, {encoded.dropLast: False})
    assert list(full.orderBy("id").collect()[1].cv) == [0, 0, 1]
    assert encoded.getDropLast()


def test_standard_string_indexer_supplied_labels(session, native_operations_only):
    from pyspark.ml.feature import StringIndexerModel

    frame = session.createDataFrame([("blue", "S"), ("red", "L")], ["color", "size"])
    class IndexerSubclass(StringIndexerModel):
        pass

    # PySpark's factories construct the standard model even when invoked on a subclass.
    single = IndexerSubclass.from_labels(iter(["red", "blue"]), "color", "ci")
    assert type(single) is StringIndexerModel and single.labels == ["red", "blue"]
    assert [r.ci for r in single.transform(frame).orderBy("color").collect()] == [1, 0]

    arrays = (iter(labels) for labels in [[], ["S", "L"]])
    multi = IndexerSubclass.from_arrays_of_labels(
        arrays, ["color", "size"], ["ci", "si"], handleInvalid="keep",
    )
    assert type(multi) is StringIndexerModel and multi.labelsArray == [[], ["S", "L"]]
    assert [(r.ci, r.si) for r in multi.transform(frame).orderBy("color").collect()] == [(0, 0), (0, 1)]

    with pytest.raises(AssertionError):
        StringIndexerModel.from_labels(["red", 3], "color")
    with pytest.raises(AssertionError):
        StringIndexerModel.from_arrays_of_labels([["red"], [3]], ["color", "size"])


@pytest.mark.parametrize("name,options,learned,expected", [
    ("MaxAbsScaler", {}, {"maxAbs": [2, 4, 0]}, [[-1, 1, 0], [0, 1, 0], [1, 1, 0]]),
    ("MinMaxScaler", {"min": -1.0, "max": 3.0},
     {"originalMin": [-2, 4, 0], "originalMax": [2, 4, 0]}, [[-1, 1, 1], [1, 1, 1], [3, 1, 1]]),
    ("RobustScaler", {"withCentering": True, "relativeError": 0.0},
     {"median": [0, 4, 0], "range": [4, 0, 0]}, [[-0.5, 0, 0], [0, 0, 0], [0.5, 0, 0]]),
    ("StandardScaler", {"withMean": True},
     {"mean": [0, 4, 0], "std": [2, 0, 0]}, [[-1, 0, 0], [0, 0, 0], [1, 0, 0]]),
])
def test_standard_scaler_fit_statistics_and_persistence(
    session, tmp_path, native_operations_only, name, options, learned, expected,
):
    from pyspark.ml import feature

    frame = session.createDataFrame([
        (0, Vectors.sparse(3, {0: -2.0, 1: 4.0})),
        (1, Vectors.dense([0.0, 4.0, 0.0])),
        (2, Vectors.dense([2.0, 4.0, 0.0])),
    ], ["id", "v"])

    cls = getattr(feature, name)
    estimator = cls(inputCol="v", outputCol="configured", **options)
    path = str(tmp_path / "estimator")
    estimator.save(path)
    restored = cls.load(path)
    assert type(restored) is cls and restored.uid == estimator.uid
    model = restored.fit(frame, {restored.outputCol: "scaled"})
    assert restored.getOutputCol() == "configured" and model.getOutputCol() == "scaled"
    model_cls = getattr(feature, name + "Model")
    assert type(model) is model_cls and model.uid == estimator.uid
    path = str(tmp_path / "model")
    model.save(path)
    loaded = model_cls.load(path)
    assert type(loaded) is model_cls and loaded.uid == model.uid
    for prop, values in learned.items():
        assert list(getattr(loaded, prop)) == values
    rows = loaded.transform(frame, {loaded.outputCol: "result"}).orderBy("id").collect()
    assert [list(row.result) for row in rows] == expected
    assert loaded.getOutputCol() == "scaled"


def test_standard_normalizer_preserves_sparse_vectors_and_zero_norm(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import Normalizer
    from pyspark.ml.linalg import DenseVector, SparseVector

    frame = session.createDataFrame([
        (0, Vectors.sparse(3, {0: -2.0, 1: 4.0})),
        (1, Vectors.dense([0.0, 4.0, 0.0])),
        (2, Vectors.sparse(3, {})),
    ], ["id", "v"])
    normalizer = Normalizer(inputCol="v", outputCol="scaled", p=float("inf"))
    path = str(tmp_path / "normalizer")
    normalizer.save(path)
    restored = Normalizer.load(path)
    assert type(restored) is Normalizer and restored.uid == normalizer.uid
    l1 = restored.transform(frame, {restored.p: 1.0})
    sparse, dense, zero = [r.scaled for r in l1.orderBy("id").collect()]
    assert isinstance(sparse, SparseVector) and list(sparse) == pytest.approx([-1 / 3, 2 / 3, 0])
    assert isinstance(dense, DenseVector) and list(dense) == [0, 1, 0]
    assert isinstance(zero, SparseVector) and zero.size == 3 and len(zero.indices) == 0
    result = restored.transform(frame).orderBy("id").first().scaled
    assert list(result) == [-0.5, 1, 0] and restored.getP() == float("inf")


def test_standard_discretization_boundaries_and_persistence(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import Binarizer, Bucketizer, QuantileDiscretizer

    inf = float("inf")
    train = session.createDataFrame([(i, float(i), float(7 - i)) for i in range(8)], ["id", "x", "y"])
    test = session.createDataFrame([
        (0, -inf, inf), (1, 0.0, 3.0), (2, 2.0, 6.0), (3, inf, -inf),
        (4, float("nan"), float("nan")),
    ], train.schema)

    def roundtrip(stage, name):
        path = str(tmp_path / name)
        stage.save(path)
        restored = type(stage).load(path)
        assert type(restored) is type(stage) and restored.uid == stage.uid
        return restored

    binary = roundtrip(Binarizer(inputCols=["x", "y"], outputCols=["bx", "by"], thresholds=[0, 3]), "binary")
    fixed = roundtrip(Bucketizer(inputCol="x", outputCol="fixed", splits=[-inf, 0, 2, inf],
                                 handleInvalid="keep"), "fixed")
    quantiles = roundtrip(QuantileDiscretizer(
        inputCols=["x", "y"], outputCols=["qx", "qy"], relativeError=0.0, handleInvalid="keep",
    ), "quantiles")
    learned = quantiles.fit(train, {quantiles.numBucketsArray: [2, 4]})
    assert type(learned) is Bucketizer and learned.uid != quantiles.uid
    assert not quantiles.isSet(quantiles.numBucketsArray)
    learned = roundtrip(learned, "learned")
    assert learned.getSplitsArray() == [[-inf, 3, inf], [-inf, 1, 3, 5, inf]]
    result = learned.transform(fixed.transform(binary.transform(test)))
    assert [tuple(r) for r in result.orderBy("id").select("bx", "by", "fixed", "qx", "qy").collect()] == [
        (0, 1, 0, 0, 3), (0, 0, 1, 0, 2), (1, 1, 2, 0, 3), (1, 0, 2, 1, 0), (0, 0, 3, 2, 4),
    ]
    assert learned.transform(test, {learned.handleInvalid: "skip"}).count() == 4
    assert learned.getHandleInvalid() == "keep"


def test_standard_discretizer_model_factory_and_getters(session, native_operations_only):
    from pyspark.ml.feature import Bucketizer, QuantileDiscretizer, StringIndexerModel

    class WithGetter(QuantileDiscretizer):
        def getOutputCol(self):
            return "fromGetter"

        def _copyValues(self, to, extra=None):
            return (super()._copyValues(to, extra), self.uid)

    train = session.createDataFrame([(float(i),) for i in range(8)], ["x"])
    stage = WithGetter(inputCol="x", numBuckets=3, relativeError=0.0)
    bucket, source = stage.fit(train)
    assert type(bucket) is Bucketizer and source == stage.uid and bucket.uid != source
    assert bucket.getSplits() == [-float("inf"), 2, 5, float("inf")]
    assert bucket.getOutputCol() == "fromGetter" and bucket.transform(train).count() == 8

    class Indexer(QuantileDiscretizer):
        def _create_model(self, reference):
            return StringIndexerModel(reference)

    indexer = Indexer(inputCol="x", outputCol="idx")
    indexer._java_obj = "org.apache.spark.ml.feature.StringIndexer"
    model = indexer.fit(train)
    assert type(model) is StringIndexerModel and model.uid == indexer.uid
    assert model.labels == [str(float(i)) for i in range(8)]
    predictions = model.transform(train)
    del model
    gc.collect()
    assert predictions.select("idx").count() == 8
    native_operations_only.undo()
    del predictions
    gc.collect()


def test_standard_dct_inverse_and_elementwise_weights(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import DCT, ElementwiseProduct
    from pyspark.ml.linalg import DenseVector, SparseVector

    frame = session.createDataFrame([
        (0, Vectors.dense([1.0, 0.0, -1.0])),
        (1, Vectors.sparse(3, {1: 3.0})),
        (2, Vectors.sparse(3, {})),
    ], ["id", "v"])
    dct = DCT(inputCol="v", outputCol="frequency")
    frequencies = dct.transform(frame)
    restored = dct.transform(frequencies, {
        dct.inverse: True, dct.inputCol: "frequency", dct.outputCol: "restored",
    })
    rows = restored.orderBy("id").collect()
    assert list(rows[0].frequency) == pytest.approx([0, 2 ** 0.5, 0])
    for row in rows:
        assert list(row.restored) == pytest.approx(list(row.v))
    assert not dct.getInverse()

    weights = Vectors.sparse(3, {0: 2.0, 1: -2.0})
    product = ElementwiseProduct(inputCol="v", outputCol="scaled", scalingVec=weights)
    path = str(tmp_path / "elementwise")
    product.save(path)
    loaded = ElementwiseProduct.load(path)
    assert type(loaded) is ElementwiseProduct and loaded.uid == product.uid
    scaled = loaded.transform(frame)
    alternate = loaded.transform(scaled, {
        loaded.scalingVec: Vectors.dense([-1, 2, 3]), loaded.outputCol: "alternate",
    })
    dense, sparse, zero = alternate.orderBy("id").collect()
    assert isinstance(dense.scaled, DenseVector) and list(dense.scaled) == [2, 0, 0]
    assert isinstance(sparse.scaled, SparseVector) and sparse.scaled == Vectors.sparse(3, {1: -6})
    assert isinstance(zero.scaled, SparseVector) and len(zero.scaled.indices) == 0
    assert [list(r.alternate) for r in (dense, sparse, zero)] == [[-1, 0, -3], [0, 6, 0], [0, 0, 0]]
    assert isinstance(loaded.getScalingVec(), SparseVector) and loaded.getScalingVec() == weights


def test_standard_interaction_metadata_and_polynomial_expansion(session, native_operations_only):
    from pyspark.ml.feature import Interaction, PolynomialExpansion
    from pyspark.ml.linalg import SparseVector

    frame = session.createDataFrame([
        (0, Vectors.dense([2.0, -1.0]), 0.0),
        (1, Vectors.sparse(2, {1: 3.0}), 1.0),
        (2, Vectors.sparse(2, {}), 0.0),
    ], ["id", "v", "category"])
    frame = frame.withMetadata("v", {"ml_attr": {"num_attrs": 2, "attrs": {
        "numeric": [{"idx": 0, "name": "x"}, {"idx": 1, "name": "y"}],
    }}})
    frame = frame.withMetadata("category", {"ml_attr": {
        "type": "nominal", "name": "category", "vals": ["red", "blue"],
    }})
    interaction = Interaction(inputCols=["category", "v"], outputCol="cross")
    crossed = interaction.transform(frame)
    attrs = crossed.schema["cross"].metadata["ml_attr"]["attrs"]["numeric"]
    assert [attr["name"] for attr in attrs] == [
        "category_red:v_x", "category_red:v_y", "category_blue:v_x", "category_blue:v_y",
    ]

    poly = PolynomialExpansion(degree=2, inputCol="v", outputCol="quadratic")
    expanded = poly.transform(crossed)
    result = poly.transform(expanded, {poly.degree: 1, poly.outputCol: "linear"})
    dense, sparse, zero = result.orderBy("id").collect()
    assert list(dense.cross) == [2, -1, 0, 0] and list(dense.quadratic) == [2, 4, -1, -2, 1]
    for row, cross, quadratic in [
        (sparse, Vectors.sparse(4, {3: 3}), Vectors.sparse(5, {2: 3, 4: 9})),
        (zero, Vectors.sparse(4, {}), Vectors.sparse(5, {})),
    ]:
        assert isinstance(row.cross, SparseVector) and row.cross == cross
        assert isinstance(row.quadratic, SparseVector) and row.quadratic == quadratic
    assert all(r.linear == r.v for r in (dense, sparse, zero))
    assert poly.getDegree() == 2


@pytest.mark.parametrize("name,param,value,indices", [
    ("ChiSqSelector", "numTopFeatures", 2, [0, 3]),
    ("UnivariateFeatureSelector", "selectionThreshold", 0.5, [0, 3]),
    ("VarianceThresholdSelector", "varianceThreshold", 0.5, [2, 3]),
])
def test_standard_feature_selectors_fit_project_and_persist(
    session, tmp_path, native_operations_only, name, param, value, indices,
):
    from pyspark.ml import feature
    from pyspark.ml.linalg import DenseVector, SparseVector

    train = session.createDataFrame([
        (float(i % 2), Vectors.dense([i % 2, 1, 10 * (i // 2), 2 * (i % 2)]))
        for i in range(8)
    ], ["label", "features"])
    cls = getattr(feature, name)
    selector = cls(outputCol="selected")
    if name == "UnivariateFeatureSelector":
        selector.setFeatureType("categorical").setLabelType("categorical").setSelectionMode("percentile")
    path = str(tmp_path / "selector")
    selector.save(path)
    restored = cls.load(path)
    assert type(restored) is cls and restored.uid == selector.uid
    model = restored.fit(train, {restored.getParam(param): value})
    model_cls = getattr(feature, name + "Model")
    assert type(model) is model_cls and model.uid == selector.uid
    assert model.getOrDefault(param) == value and not restored.isSet(param)
    assert model.selectedFeatures == indices

    path = str(tmp_path / "model")
    model.save(path)
    loaded = model_cls.load(path)
    assert type(loaded) is model_cls and loaded.uid == model.uid
    assert loaded.selectedFeatures == indices
    # Model transformation accepts unlabeled data and preserves selected attribute names.
    probe = session.createDataFrame([
        (0, Vectors.dense([7, 5, 2, -1])),
        (1, Vectors.sparse(4, {0: 4, 2: 6})),
        (2, Vectors.sparse(4, {})),
    ], ["id", "features"])
    attrs = [{"idx": i, "name": name} for i, name in enumerate("abcd")]
    probe = probe.withMetadata("features", {"ml_attr": {"num_attrs": 4, "attrs": {"numeric": attrs}}})
    output = loaded.transform(probe, {loaded.outputCol: "picked"})
    assert loaded.getOutputCol() == "selected"
    assert output.schema["picked"].metadata["ml_attr"]["attrs"]["numeric"] == [
        {"idx": i, "name": attrs[source]["name"]} for i, source in enumerate(indices)
    ]
    dense, sparse, zero = output.orderBy("id").collect()
    assert isinstance(dense.picked, DenseVector)
    assert isinstance(sparse.picked, SparseVector) and isinstance(zero.picked, SparseVector)
    for row in (dense, sparse, zero):
        assert list(row.picked) == [row.features[i] for i in indices]


def test_variance_selector_model_factory_with_no_selected_features(session, native_operations_only):
    from pyspark.ml.feature import VarianceThresholdSelector, VarianceThresholdSelectorModel

    class SelectedModel(VarianceThresholdSelectorModel):
        pass

    class Selector(VarianceThresholdSelector):
        def _create_model(self, reference):
            return SelectedModel(reference)

    frame = session.createDataFrame([
        (0, Vectors.sparse(2, {0: 1})), (1, Vectors.dense([1, 0])),
    ], ["id", "features"])
    selector = Selector(outputCol="selected")
    model = selector.fit(frame)
    assert type(model) is SelectedModel and model.uid == selector.uid
    assert model.selectedFeatures == []
    for row in model.transform(frame).orderBy("id").collect():
        assert type(row.selected) is type(row.features) and len(row.selected) == 0

    # The Python model factory owns a remote reference that it releases on destruction.
    native_operations_only.undo()
    del model
    gc.collect()


@pytest.mark.parametrize("name,options,threshold,distances", [
    ("BucketedRandomProjectionLSH", {"bucketLength": 100.0}, 1.5, [0.0, 2 ** 0.5, 1.0]),
    ("MinHashLSH", {}, 0.75, [0.0, 0.0, 0.5]),
])
def test_standard_lsh_hashes_neighbor_queries_and_persistence(
    session, tmp_path, native_operations_only, name, options, threshold, distances,
):
    from pyspark.ml import feature

    data = session.createDataFrame([
        (0, Vectors.dense([1, 1, 0, 0])),
        (1, Vectors.sparse(4, {0: 2, 1: 2})),
        (2, Vectors.sparse(4, {0: 1})),
        (3, Vectors.sparse(4, {2: 1, 3: 1})),
    ], ["id", "features"])
    key = Vectors.sparse(4, {0: 1, 1: 1})
    query = session.createDataFrame([(17, key)], ["qid", "features"])
    cls = getattr(feature, name)
    estimator = cls(inputCol="features", outputCol="hashes", seed=(1 << 40) + 12345, **options)
    path = str(tmp_path / "estimator")
    estimator.save(path)
    restored = cls.load(path)
    assert type(restored) is cls and restored.uid == estimator.uid
    assert restored.getSeed() == estimator.getSeed()
    model = restored.fit(data, {restored.numHashTables: 5})
    model_cls = getattr(feature, name + "Model")
    assert type(model) is model_cls and model.uid == restored.uid
    assert model.getNumHashTables() == 5 and restored.getNumHashTables() == 1

    path = str(tmp_path / "model")
    model.save(path)
    loaded = model_cls.load(path)
    assert type(loaded) is model_cls and loaded.uid == model.uid
    alternate = loaded.transform(data, {loaded.outputCol: "alternate"})
    prehashed = model.transform(data)
    hashes = [r.alternate for r in alternate.orderBy("id").select("alternate").collect()]
    assert hashes == [r.hashes for r in prehashed.orderBy("id").select("hashes").collect()]
    assert all(len(row) == 5 and all(len(bucket) == 1 for bucket in row) for row in hashes)
    assert loaded.getOutputCol() == "hashes"

    neighbors = loaded.approxNearestNeighbors(prehashed, key, 3)
    joined = loaded.approxSimilarityJoin(data, query, threshold, "distance")
    # During interpreter shutdown the model may outlive the module that published it.
    reference = loaded._java_obj
    with native_operations_only.context() as guard:
        guard.setitem(sys.modules, "pyspark.ml._native_classes", None)
        loaded.__del__()
    assert reference._ref_count == 0
    del loaded
    gc.collect()
    rows = neighbors.orderBy("id").select("id", "distCol").collect()
    assert [r.id for r in rows] == [0, 1, 2]
    assert [r.distCol for r in rows] == pytest.approx(distances)
    pairs = joined.select("datasetA.id", "datasetB.qid", "distance").orderBy("id").collect()
    assert [(r.id, r.qid) for r in pairs] == [(0, 17), (1, 17), (2, 17)]
    assert [r.distance for r in pairs] == pytest.approx(distances)


def test_standard_target_encoder_smoothing_and_unseen_categories(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import TargetEncoder, TargetEncoderModel

    training = session.createDataFrame([
        (0, 5, 0.0), (0, 6, 0.0), (1, 5, 1.0), (2, 6, 1.0),
    ], ["category", "other", "label"])
    encoder = TargetEncoder(inputCols=["category", "other"], outputCols=["a", "b"], handleInvalid="keep")
    path = str(tmp_path / "estimator")
    encoder.save(path)
    restored = TargetEncoder.load(path)
    assert type(restored) is TargetEncoder and restored.uid == encoder.uid
    model = restored.fit(training, {restored.smoothing: 2.0})
    assert type(model) is TargetEncoderModel and model.uid == encoder.uid
    assert model.getSmoothing() == 2.0 and restored.getSmoothing() == 0.0

    path = str(tmp_path / "model")
    model.save(path)
    loaded = TargetEncoderModel.load(path)
    assert type(loaded) is TargetEncoderModel and loaded.uid == model.uid
    inputs = session.createDataFrame([(0, 0, 5), (1, 1, 6), (2, 9, 8), (3, None, 6)], ["id", "category", "other"])
    smoothed = loaded.transform(inputs)
    encoded = loaded.transform(smoothed, {loaded.smoothing: 0.0, loaded.outputCols: ["rawA", "rawB"]})
    rows = encoded.orderBy("id").collect()
    assert [r.a for r in rows] == pytest.approx([0.25, 2 / 3, 0.5, 0.5])
    assert [r.rawA for r in rows] == [0.0, 1.0, 0.5, 0.5]
    assert all(r.b == r.rawB == 0.5 for r in rows)
    assert loaded.getSmoothing() == 2.0 and loaded.getOutputCols() == ["a", "b"]


def test_standard_vector_indexer_learned_maps_and_unseen_values(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import VectorIndexer, VectorIndexerModel
    from pyspark.ml.linalg import SparseVector

    train = session.createDataFrame([
        (Vectors.dense([-1, 0]),), (Vectors.sparse(2, {}),), (Vectors.dense([0, 2]),), (Vectors.sparse(2, {1: 3}),),
    ], ["v"])
    estimator = VectorIndexer(inputCol="v", outputCol="indexed", handleInvalid="keep")
    model = estimator.fit(train, {estimator.maxCategories: 2})
    assert type(model) is VectorIndexerModel and model.uid == estimator.uid
    assert estimator.getMaxCategories() == 20 and model.getMaxCategories() == 2
    path = str(tmp_path / "indexer")
    model.save(path)
    restored = VectorIndexerModel.load(path)
    assert type(restored) is VectorIndexerModel and restored.uid == model.uid
    assert restored.numFeatures == 2 and restored.categoryMaps == {0: {0.0: 0, -1.0: 1}}
    inputs = session.createDataFrame([
        (0, Vectors.dense([-1, 0])), (1, Vectors.sparse(2, {0: 7, 1: 4})),
    ], ["id", "v"])
    result = restored.transform(inputs, {restored.outputCol: "picked"})
    assert restored.getOutputCol() == "indexed"
    first, unseen = result.orderBy("id").collect()
    assert list(first.picked) == [1, 0]
    assert isinstance(unseen.picked, SparseVector) and list(unseen.picked) == [2, 4]


def test_standard_feature_hasher_collisions_and_nulls(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import FeatureHasher
    from pyspark.ml.linalg import SparseVector

    frame = session.createDataFrame([
        (0, 2.0, 5, True, "foo"), (1, None, 5, False, None), (2, None, None, None, None),
    ], "id int, value double, category int, flag boolean, word string")
    # One bucket makes every active feature collide, so its value is their sum.
    hasher = FeatureHasher(inputCols=["value", "category", "flag", "word"], outputCol="hashed",
                           categoricalCols=["category"], numFeatures=1)
    path = str(tmp_path / "hasher")
    hasher.save(path)
    restored = FeatureHasher.load(path)
    assert type(restored) is FeatureHasher and restored.uid == hasher.uid
    hashed = restored.transform(frame)
    result = restored.transform(hashed, {restored.categoricalCols: ["word"], restored.outputCol: "numeric"})
    rows = result.orderBy("id").collect()
    assert all(isinstance(r.hashed, SparseVector) and r.hashed.size == 1 for r in rows)
    assert [r.hashed[0] for r in rows] == [5, 2, 0]
    assert [r.numeric[0] for r in rows] == [9, 6, 0]
    assert len(rows[2].hashed.indices) == 0 and restored.getCategoricalCols() == ["category"]


def test_standard_rformula_fit_and_transform(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import RFormula, RFormulaModel

    training = session.createDataFrame([
        (9.0, 2.0, 3.0, "b"), (9.0, 1.0, 5.0, "a"), (4.0, 3.0, 4.0, "a"),
    ], ["y", "x", "z", "cat"])
    formula = "y ~ x + cat + x:z - 1"
    stage = RFormula(formula=formula, featuresCol="encoded", labelCol="target",
                     handleInvalid="skip", stringIndexerOrderType="alphabetAsc")
    path = str(tmp_path / "estimator")
    stage.save(path)
    loaded = RFormula.load(path)
    assert type(loaded) is RFormula and loaded.uid == stage.uid
    assert str(loaded) == f"RFormula({formula}) (uid={stage.uid})"
    model = loaded.fit(training, {loaded.forceIndexLabel: True})
    assert type(model) is RFormulaModel and model.uid == stage.uid
    assert model.getForceIndexLabel() and not loaded.getForceIndexLabel()

    path = str(tmp_path / "model")
    model.save(path)
    restored = RFormulaModel.load(path)
    assert type(restored) is RFormulaModel and restored.uid == model.uid
    assert restored.getFormula() == formula
    resolved = "ResolvedRFormula(label=y, terms=[x,cat,{x,z}], hasIntercept=false)"
    assert str(restored) == f"RFormulaModel({resolved}) (uid={model.uid})"
    inputs = session.createDataFrame([
        (0, 4.0, 2.0, 5.0, "a"), (1, 9.0, 3.0, 4.0, "b"), (2, 9.0, 1.0, 1.0, "unseen"),
    ], ["id", "y", "x", "z", "cat"])
    result = restored.transform(inputs)
    rows = result.orderBy("id").collect()
    assert [(r.id, r.target, list(r.encoded)) for r in rows] == [
        (0, 1.0, [2, 1, 0, 10]), (1, 0.0, [3, 0, 1, 12]),
    ]
    attrs = result.schema["encoded"].metadata["ml_attr"]["attrs"]
    assert [a["name"] for a in attrs["binary"]] == ["cat_a", "cat_b"]


def test_standard_imputer_surrogates_and_missing_values(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import Imputer, ImputerModel

    frame = session.createDataFrame([
        (0, 1.0, None), (1, 3.0, 2.0), (2, 11.0, 8.0), (3, float("nan"), 5.0),
    ], "id int, a double, b double")
    estimator = Imputer(inputCols=["a", "b"], outputCols=["x", "y"])
    model = estimator.fit(frame, {estimator.strategy: "median"})
    assert type(model) is ImputerModel and model.uid == estimator.uid
    assert estimator.getStrategy() == "mean" and model.getStrategy() == "median"

    path = str(tmp_path / "imputer")
    model.save(path)
    loaded = ImputerModel.load(path)
    assert type(loaded) is ImputerModel and loaded.uid == model.uid
    assert loaded.surrogateDF.select("a", "b").first().asDict() == {"a": 3.0, "b": 5.0}
    rows = loaded.transform(frame, {loaded.outputCols: ["i", "j"]}).orderBy("id").select("i", "j").collect()
    assert [(r.i, r.j) for r in rows] == [(1.0, 5.0), (3.0, 2.0), (11.0, 8.0), (3.0, 5.0)]
    assert loaded.getOutputCols() == ["x", "y"]


def test_standard_pca_components_and_projection(session, tmp_path, native_operations_only):
    from pyspark.ml.feature import PCA, PCAModel
    from pyspark.ml.linalg import DenseMatrix, DenseVector

    frame = session.createDataFrame([
        (Vectors.dense(v),) for v in [(4, 4), (-4, -4), (1, -1), (-1, 1)]
    ], ["v"])
    estimator = PCA(k=2, inputCol="v", outputCol="projection")
    path = str(tmp_path / "estimator")
    estimator.save(path)
    restored = PCA.load(path)
    assert type(restored) is PCA and restored.uid == estimator.uid
    model = restored.fit(frame, {restored.k: 1})
    assert type(model) is PCAModel and model.uid == estimator.uid
    assert restored.getK() == 2 and model.getK() == 1

    path = str(tmp_path / "model")
    model.save(path)
    loaded = PCAModel.load(path)
    assert type(loaded) is PCAModel and loaded.uid == model.uid
    pc, variance = loaded.pc, loaded.explainedVariance
    assert isinstance(pc, DenseMatrix) and (pc.numRows, pc.numCols) == (2, 1)
    assert isinstance(variance, DenseVector) and list(variance) == pytest.approx([16 / 17])
    # Either orientation of the first component is valid. The projected score must use its sign.
    assert abs(pc[0, 0]) == pytest.approx(2 ** -0.5)
    assert pc[1, 0] == pytest.approx(pc[0, 0])
    sparse = session.createDataFrame([(Vectors.sparse(2, {1: 3.0}),)], ["v"])
    row = loaded.transform(sparse, {loaded.outputCol: "score"}).select("score").first()
    assert isinstance(row.score, DenseVector) and list(row.score) == pytest.approx([3 * pc[1, 0]])
    assert loaded.getOutputCol() == "projection"
