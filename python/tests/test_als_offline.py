# SPDX-License-Identifier: Apache-2.0
"""Native ALS parameter, model-relation and dataset-contract checks."""

import base64
import inspect

import pytest
from _als import GOLDEN, configured
from _mock_connect_server import mock_connect_session
from pyspark import _pyspark
from pyspark.ml import recommendation
from pyspark.sql import SparkSession
from pyspark.sql.connect import proto as pb2
from test_ml_offline import (
    _commands_but_deletes,
    _ml_result,
    _operator_info,
    _relation,
    _requests_but_deletes,
)

MODEL_PARAMS = {"blockSize", "coldStartStrategy", "itemCol", "predictionCol", "userCol"}


@pytest.fixture(scope="module")
def server():
    with mock_connect_session() as pair:
        yield pair


@pytest.fixture
def session(server):
    _, service = server
    service.reset()
    spark = SparkSession.builder.remote(service.remote).getOrCreate()
    yield spark, service
    service.forget_session(spark.session_id)
    spark.stop()


def fitted(spark, service, values=None):
    service.execute_payload = _operator_info("als-model")
    return configured(recommendation.ALS, values or GOLDEN["cases"][0]["values"]).fit(
        spark.range(1)
    )


def test_native_exports_and_constructor_signature():
    import pyspark.ml.connect as connect

    assert recommendation.ALS is connect.ALS and issubclass(connect.ALS, _pyspark.ALS)
    assert recommendation.ALSModel is connect.ALSModel and issubclass(connect.ALSModel, _pyspark.ALSModel)
    params = inspect.signature(recommendation.ALS).parameters
    assert list(params) == list(GOLDEN["defaults"])
    for key, value in GOLDEN["defaults"].items():
        assert params[key].default == value
        assert params[key].kind == inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError, match="keyword arguments"):
        recommendation.ALS(2)
    with pytest.raises(TypeError, match="unexpected keyword"):
        recommendation.ALS(predictionCol="score")


@pytest.mark.parametrize("case", GOLDEN["params"])
@pytest.mark.parametrize("setters", [False, True])
def test_als_fit_parameters_and_filtered_model_transform_match_reference(session, case, setters):
    spark, service = session
    stage = configured(recommendation.ALS, case["values"], setters)
    service.execute_payload = _operator_info("als-model")
    sent = len(service.execute_requests)
    model = stage.fit(spark.range(1))
    expected = pb2.MlParams.FromString(base64.b64decode(case["params_b64"]))
    fit = _commands_but_deletes(service, sent)[0].ml_command.fit
    assert fit.estimator.name == "org.apache.spark.ml.recommendation.ALS"
    assert fit.params == expected
    assert isinstance(model, recommendation.ALSModel)
    relation = _relation(model.transform(spark.range(1))).ml_relation.transform
    assert relation.obj_ref.id == "als-model"
    assert dict(relation.params.params) == {
        k: v for k, v in expected.params.items() if k in MODEL_PARAMS
    }


def test_num_blocks_sets_both_partition_parameters(session):
    spark, service = session
    stage = recommendation.ALS()
    assert stage.setNumBlocks(3) is stage
    service.execute_payload = _operator_info("blocks-model")
    sent = len(service.execute_requests)
    stage.fit(spark.range(1))
    params = _commands_but_deletes(service, sent)[0].ml_command.fit.params.params
    assert dict(params) == {
        "numUserBlocks": pb2.Expression.Literal(integer=3),
        "numItemBlocks": pb2.Expression.Literal(integer=3),
    }


@pytest.mark.parametrize("case", GOLDEN["fetches"])
def test_recommendation_count_literals_match_reference(session, case):
    spark, service = session
    model = fitted(spark, service)
    sent = _requests_but_deletes(service)
    # Positionally, as the golden's capture calls it: PySpark drops keyword arguments.
    fetch = _relation(model.recommendForAllUsers(case["count"])).ml_relation.fetch
    assert fetch.obj_ref.id == "als-model"
    assert fetch.methods[0].method == case["method"]
    assert fetch.methods[0].args[0].param.SerializeToString() == base64.b64decode(case["arg_b64"])
    assert _requests_but_deletes(service) == sent


def test_rank_is_fetched_on_each_access_as_pyspark_does(session):
    # PySpark's `rank` is `_call_java("rank")`: a fetch of the server on each access.
    spark, service = session
    model = fitted(spark, service)
    for rank in [2, 3]:
        service.execute_payload = _ml_result(param=pb2.Expression.Literal(integer=rank))
        sent = _requests_but_deletes(service)
        assert model.rank == rank
        commands = _commands_but_deletes(service, sent)
        assert len(commands) == 1
        fetch = commands[0].ml_command.fetch
        assert fetch.obj_ref.id == "als-model"
        assert [method.method for method in fetch.methods] == ["rank"]
    service.execute_payload = _operator_info("als-model")


def test_factor_properties_and_recommendation_methods_are_lazy(session):
    spark, service = session
    model = fitted(spark, service)
    frame = spark.range(1)
    sent = _requests_but_deletes(service)
    for attribute in ["userFactors", "itemFactors"]:
        fetch = _relation(getattr(model, attribute)).ml_relation.fetch
        assert fetch.obj_ref.id == "als-model"
        assert fetch.methods[0].method == attribute
        assert not fetch.methods[0].args
    for name, kwarg, subset in [
        ("recommendForAllUsers", "numItems", False),
        ("recommendForAllItems", "numUsers", False),
        ("recommendForUserSubset", "numItems", True),
        ("recommendForItemSubset", "numUsers", True),
    ]:
        args = (frame, 2) if subset else (2,)
        fetch = _relation(getattr(model, name)(*args)).ml_relation.fetch
        assert fetch.methods[0].method == name
        assert fetch.obj_ref.id == "als-model"
        assert fetch.methods[0].args[-1].param == pb2.Expression.Literal(integer=2)
        if subset:
            assert fetch.methods[0].args[0].input == _relation(frame)
        # PySpark's `try_remote_attribute_relation` sends the positional arguments only, so
        # a call of keyword arguments sends none.
        kwargs = {kwarg: 2, **({"dataset": frame} if subset else {})}
        fetch = _relation(getattr(model, name)(**kwargs)).ml_relation.fetch
        assert fetch.methods[0].method == name
        assert not fetch.methods[0].args
    assert _requests_but_deletes(service) == sent


@pytest.mark.parametrize("param", list(GOLDEN["defaults"]) + ["predictionCol"])
def test_als_setters_validate_types(param):
    stage = recommendation.ALS()
    with pytest.raises(TypeError, match="Invalid param value"):
        getattr(stage, "set" + param[0].upper() + param[1:])(object())


@pytest.mark.parametrize("name", ["recommendForUserSubset", "recommendForItemSubset"])
def test_subsets_send_a_non_dataframe_dataset_for_the_server_to_reject(session, name):
    # As PySpark's attribute call, which serializes the dataset as a literal: the server rejects it
    # when the result is analyzed, and nothing is sent before.
    spark, service = session
    model = fitted(spark, service)
    sent = _requests_but_deletes(service)
    fetch = _relation(getattr(model, name)(5, 2)).ml_relation.fetch
    assert fetch.obj_ref.id == "als-model"
    assert fetch.methods[0].method == name
    assert fetch.methods[0].args[0].param == pb2.Expression.Literal(integer=5)
    assert fetch.methods[0].args[1].param == pb2.Expression.Literal(integer=2)
    assert _requests_but_deletes(service) == sent


def test_pandas_is_rejected_before_requests_in_fit_transform_and_subsets(session):
    import pandas as pd
    from pyspark.errors import PySparkTypeError

    spark, service = session
    model = fitted(spark, service)
    operations = [
        recommendation.ALS(rank=2**70).fit,
        model.transform,
    ]
    # The subsets send their dataset as an argument of an attribute call, which pyspark.ml's
    # serialization converts to a literal before the count: a pandas DataFrame raises the
    # UNSUPPORTED_DATA_TYPE of that conversion, as pyspark.ml's does.
    subsets = [
        lambda x: model.recommendForUserSubset(x, object()),
        lambda x: model.recommendForItemSubset(x, object()),
    ]
    for pdf in [pd.DataFrame(), pd.DataFrame({"u": [0]})]:
        for operation in operations:
            sent = _requests_but_deletes(service)
            with pytest.raises(AttributeError, match="object has no attribute 'sparkSession'"):
                operation(pdf)
            assert _requests_but_deletes(service) == sent
        for subset in subsets:
            sent = _requests_but_deletes(service)
            with pytest.raises(PySparkTypeError) as error:
                subset(pdf)
            assert error.value.getCondition() == "UNSUPPORTED_DATA_TYPE"
            assert error.value.getMessageParameters() == {"data_type": "DataFrame"}
            assert _requests_but_deletes(service) == sent


def test_unsendable_recommendation_counts_fail_before_requests(session):
    from pyspark.errors import PySparkTypeError, PySparkValueError

    spark, service = session
    model = fitted(spark, service)
    for value, error in [
        (2**70, PySparkValueError),
        ([], PySparkTypeError),
        (object(), PySparkTypeError),
    ]:
        sent = _requests_but_deletes(service)
        with pytest.raises(error):
            model.recommendForAllUsers(value)
        assert _requests_but_deletes(service) == sent


def test_a_column_count_fails_before_requests_as_pyspark(session):
    # As PySpark's serialization of a recommendation count, LiteralExpression._from_value, which
    # takes no Column, not even a Column of a literal: each recommendation method raises its
    # UNSUPPORTED_DATA_TYPE of `Column` before any request.
    from pyspark.errors import PySparkTypeError
    from pyspark.sql import functions as F

    spark, service = session
    model = fitted(spark, service)
    subset = spark.range(1)
    calls = [
        lambda count: model.recommendForAllUsers(count),
        lambda count: model.recommendForAllItems(count),
        lambda count: model.recommendForUserSubset(subset, count),
        lambda count: model.recommendForItemSubset(subset, count),
    ]
    for call in calls:
        for count in (F.lit(1), F.col("user")):
            sent = _requests_but_deletes(service)
            with pytest.raises(PySparkTypeError) as e:
                call(count)
            assert e.value.getCondition() == "UNSUPPORTED_DATA_TYPE"
            assert e.value.getMessageParameters() == {"data_type": "Column"}
            assert _requests_but_deletes(service) == sent


def test_model_setters_snapshot_transform_parameters(session):
    spark, service = session
    model = fitted(spark, service)
    before = model.transform(spark.range(1))
    for name, value in [
        ("setUserCol", "user"),
        ("setItemCol", "item"),
        ("setPredictionCol", "p"),
        ("setColdStartStrategy", "drop"),
        ("setBlockSize", 16),
    ]:
        assert getattr(model, name)(value) is model
    after = _relation(model.transform(spark.range(1))).ml_relation.transform.params.params
    assert after["userCol"].string == "user" and after["itemCol"].string == "item"
    assert after["predictionCol"].string == "p" and after["coldStartStrategy"].string == "drop"
    assert after["blockSize"].integer == 16
    assert _relation(before).ml_relation.transform.params.params["predictionCol"].string == "score"


def test_custom_model_factory_receives_the_fitted_reference_and_parameters(session):
    from pyspark.ml.recommendation import ALS, ALSModel

    class CustomModel(ALSModel):
        pass

    class CustomALS(ALS):
        def _create_model(self, remote_model):
            assert remote_model.ref_id == "custom-als"
            return CustomModel(remote_model)

        def _copyValues(self, to, extra=None):
            return super()._copyValues(to, extra).setPredictionCol("custom_score")

    spark, service = session
    estimator = CustomALS(userCol="u")
    service.execute_payload_queue = [_operator_info("custom-als")]
    # PySpark's _copyValues reads the model's rank while checking for an estimator Param.
    service.execute_payload = _ml_result(param=pb2.Expression.Literal(integer=estimator.getRank()))
    model = estimator.fit(spark.range(1))
    assert type(model) is CustomModel and model.uid == estimator.uid
    assert model.getUserCol() == "u" and model.getPredictionCol() == "custom_score"
    recommendations = model.recommendForAllUsers(2)
    assert _relation(recommendations).ml_relation.fetch.obj_ref.id == "custom-als"
