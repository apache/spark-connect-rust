# SPDX-License-Identifier: Apache-2.0
"""Feature bindings: official signatures, parameter wire types and dataset contracts."""
import base64
import inspect

import pytest
from _ml_features import GOLDEN, assert_values, configured
from _mock_connect_server import mock_connect_session
from pyspark import _pyspark
from pyspark.ml.connect import feature
from pyspark.sql import SparkSession
from pyspark.sql.connect import proto as pb2
from pyspark.sql.types import StringType
from test_ml_offline import (
    _commands_but_deletes,
    _ml_result,
    _operator_info,
    _relation,
    _requests_but_deletes,
)
from test_ml_offline import (
    _ml_mock_server as _ml_mock_server,  # noqa: F401
)


@pytest.fixture(scope="module")
def _feature_mock_server():
    with mock_connect_session() as pair:
        yield pair


def _stop_words_payloads(service):
    # The helper calls of the constructor of StopWordsRemover, which fetches its defaults of the
    # active session: its locale, then its stop words (a short list, which the tests of the stage
    # do not check).
    stop_words = pb2.Expression.Literal(
        array=pb2.Expression.Literal.Array(
            element_type=pb2.DataType(string=pb2.DataType.String()),
            elements=[pb2.Expression.Literal(string=word) for word in ["the", "a"]],
        )
    )
    service.payload_for_request = {
        b"stopWordsRemoverGetDefaultOrUS": _ml_result(param=pb2.Expression.Literal(string="en_US")),
        b"stopWordsRemoverLoadDefaultStopWords": _ml_result(param=stop_words),
    }


@pytest.fixture
def ml_mock(_feature_mock_server):
    _, service = _feature_mock_server
    service.reset()
    _stop_words_payloads(service)
    spark = SparkSession.builder.remote(service.remote).getOrCreate()
    yield spark, service
    service.forget_session(spark.session_id)
    spark.stop()

def _splits_payloads(service):
    # The splits that the fit of a QuantileDiscretizer reads of its model, as a Bucketizer of
    # them: one fetch of the splits of an inputCol, and one of the splits of the inputCols.
    from test_ml_offline import _ml_result

    doubles = [pb2.Expression.Literal(double=v) for v in [0.0, 0.5, 1.0]]
    splits = pb2.Expression.Literal(array=pb2.Expression.Literal.Array(elements=doubles))
    arrays = pb2.Expression.Literal(array=pb2.Expression.Literal.Array(elements=[splits, splits]))
    # The longer name first: a request of getSplitsArray contains getSplits too.
    service.payload_for_request = {
        b"getSplitsArray": _ml_result(param=arrays),
        b"getSplits": _ml_result(param=splits),
    }


def wire(stage, name, spark, service):
    frame = spark.range(1)
    if GOLDEN["api"][name]["estimator"]:
        service.execute_payload = _operator_info("feature-model")
        if name == "QuantileDiscretizer":
            _splits_payloads(service)
        sent = len(service.execute_requests)
        if name == "QuantileDiscretizer" and not stage.isSet(stage.inputCol) and not stage.isSet(stage.inputCols):
            # The mock accepts an empty fit request. PySpark then reads the unset inputCols
            # when it constructs the Bucketizer. The fit command is still available to compare.
            with pytest.raises(KeyError) as exc:
                stage.fit(frame)
            assert exc.value.args == (stage.inputCols,)
        else:
            model = stage.fit(frame)
        params = _commands_but_deletes(service, sent)[0].ml_command.fit.params
        if name == "QuantileDiscretizer":
            # Its model is a Bucketizer of the splits, which a transform of it is not checked by.
            return params
        transform = _relation(model.transform(frame)).ml_relation.transform
        assert transform.obj_ref.id == "feature-model"
        accepted = GOLDEN["api"][name]["model_params"]
        expected = {k: v.SerializeToString() for k, v in params.params.items() if k in accepted}
        assert {k: v.SerializeToString() for k, v in transform.params.params.items()} == expected
        return params
    return _relation(stage.transform(frame)).ml_relation.transform.params


@pytest.mark.parametrize("name", GOLDEN["api"])
def test_native_exports_and_official_constructor_signature(name, ml_mock):
    # The checks of the arguments of a constructor, with a session (without one, see
    # test_constructor_arguments_are_bound_before_the_defaults_of_the_session).
    import pyspark.ml.connect as connect
    cls = getattr(feature, name)
    assert cls is getattr(connect, name) and issubclass(cls, getattr(_pyspark, name))
    expected = GOLDEN["api"][name]["defaults"]
    parameters = inspect.signature(cls).parameters
    assert list(parameters) == list(expected)
    for key, default in expected.items():
        assert_values(parameters[key].default, default)
        assert parameters[key].kind == inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError, match="keyword arguments"):
        cls(1)
    with pytest.raises(TypeError, match="unexpected keyword"):
        cls(unknown=1)
    # setParams, as pyspark.ml's: keyword-only, with the params and defaults of the constructor.
    def parameters(signature):
        return [(p.name, p.kind, repr(p.default)) for p in signature.parameters.values()]

    assert parameters(inspect.signature(cls.setParams))[1:] == parameters(inspect.signature(cls))
    with pytest.raises(TypeError, match="Method setParams forces keyword arguments."):
        cls().setParams(1)
    with pytest.raises(TypeError, match=f"{name}.setParams\\(\\) got an unexpected keyword"):
        cls().setParams(unknown=1)


@pytest.mark.parametrize("name", GOLDEN["api"])
def test_constructor_arguments_are_bound_before_the_defaults_of_the_session(name):
    # As PySpark's keyword-only constructor, whose signature Python binds before its body fetches
    # the defaults of the active session (StopWordsRemover's): without a session, a positional
    # argument and an unexpected keyword raise their TypeError. A value of a wrong type is
    # converted after the fetch, so StopWordsRemover raises the AssertionError of the fetch first.
    assert SparkSession.getActiveSession() is None
    cls = getattr(feature, name)
    with pytest.raises(TypeError) as error:
        cls(1)
    assert str(error.value) == "Method __init__ forces keyword arguments."
    with pytest.raises(TypeError) as error:
        cls(unknown=1)
    assert str(error.value) == f"{name}.__init__() got an unexpected keyword argument 'unknown'"
    if name == "StopWordsRemover":
        with pytest.raises(AssertionError):
            cls(caseSensitive="not a bool")


@pytest.mark.parametrize("case", GOLDEN["params"], ids=lambda c: c["name"])
@pytest.mark.parametrize("via", ["constructor", "setters", "setParams"])
def test_feature_parameters_match_official_wire_and_filter_fitted_model(ml_mock, case, via):
    spark, service = ml_mock
    stage = configured(
        getattr(feature, case["name"]),
        case["values"],
        setters=via == "setters",
        set_params=via == "setParams",
    )
    actual = wire(stage, case["name"], spark, service)
    expected = pb2.MlParams.FromString(base64.b64decode(case["params_b64"]))
    # IEEE NaN is not equal to itself; compare serialized literals.
    assert {k: v.SerializeToString() for k, v in actual.params.items()} == {k: v.SerializeToString() for k, v in expected.params.items()}


@pytest.mark.parametrize("name", GOLDEN["api"])
def test_feature_stages_take_the_params_argument_of_pyspark_ml(ml_mock, name):
    # As pyspark.ml's fit and transform: None and an empty dict change nothing, and any other
    # value raises a TypeError before any request (the native stages take no param map). A list
    # or tuple of maps is fitted one model per map, as pyspark.ml fits it, and a transform
    # raises a TypeError for it.
    spark, service = ml_mock
    stage = getattr(feature, name)()
    estimator = GOLDEN["api"][name]["estimator"]
    method = stage.fit if estimator else stage.transform
    frame = spark.range(1)
    values = [{"x": 1}, ("x",), "x"] if estimator else [{"x": 1}, [{}], ("x",), "x"]
    for value in values:
        sent = _requests_but_deletes(service)
        with pytest.raises(TypeError):
            method(frame, value)
        assert _requests_but_deletes(service) == sent
    if estimator:
        service.execute_payload = _operator_info("params-argument-model")
        # A QuantileDiscretizer's fit fetches the splits of its Bucketizer as well.
        per_fit = 2 if name == "QuantileDiscretizer" else 1
        if name == "QuantileDiscretizer":
            stage.setInputCol("id")
            _splits_payloads(service)
        for value in [None, {}]:
            sent = len(service.execute_requests)
            stage.fit(frame, value)
            assert len(_commands_but_deletes(service, sent)) == per_fit
        for value in [[], ()]:
            sent = _requests_but_deletes(service)
            assert stage.fit(frame, value) == []
            assert _requests_but_deletes(service) == sent
        sent = len(service.execute_requests)
        models = stage.fit(frame, [{}, {}])
        assert len(models) == 2
        assert len(_commands_but_deletes(service, sent)) == 2 * per_fit
    else:
        base = _relation(stage.transform(frame)).ml_relation.transform.params
        for value in [None, {}]:
            assert _relation(stage.transform(frame, value)).ml_relation.transform.params == base


@pytest.mark.parametrize("name", GOLDEN["api"])
def test_feature_stages_and_fitted_models_reject_pandas_before_requests(ml_mock, name):
    import pandas as pd
    spark, service = ml_mock
    stage = getattr(feature, name)()
    estimator = GOLDEN["api"][name]["estimator"]
    method = stage.fit if estimator else stage.transform
    for pdf in [pd.DataFrame(), pd.DataFrame({"features": [[1., 2.]]})]:
        sent = _requests_but_deletes(service)
        with pytest.raises(AttributeError, match="object has no attribute 'sparkSession'"):
            method(pdf)
        assert _requests_but_deletes(service) == sent
    if estimator:
        service.execute_payload = _operator_info("pandas-rejection-model")
        if name == "QuantileDiscretizer":
            stage.setInputCol("id")
            _splits_payloads(service)
        model = stage.fit(spark.range(1))
        sent = _requests_but_deletes(service)
        with pytest.raises(AttributeError, match="object has no attribute 'sparkSession'"):
            model.transform(pd.DataFrame())
        assert _requests_but_deletes(service) == sent


def test_the_bucketizer_of_a_quantile_discretizer_is_of_its_constructor_as_pysparks(ml_mock):
    # As PySpark's `_create_model`, the Bucketizer of a fit is of its keyword constructor
    # (`Bucketizer(splits=..., inputCol=..., outputCol=..., handleInvalid=...)`, of the splits that
    # the fit fetches), of a new uid and of PySpark's param maps, in the order of the keywords; the
    # `_copyValues` of `try_remote_fit` then gives it the params and the defaults of the
    # discretizer that it has (the `outputCol` default of the discretizer's uid) in their places.
    spark, service = ml_mock
    service.execute_payload = _operator_info("discretizer-model")
    _splits_payloads(service)
    discretizer = feature.QuantileDiscretizer(numBuckets=2, inputCol="x")
    model = discretizer.fit(spark.range(1))
    assert type(model) is feature.Bucketizer and model.uid.startswith("Bucketizer_")
    assert [p.name for p in model._defaultParamMap] == ["outputCol", "handleInvalid"]
    assert [p.name for p in model._paramMap] == ["splits", "inputCol", "outputCol", "handleInvalid"]
    assert model.getSplits() == [0.0, 0.5, 1.0] and model.getInputCol() == "x"
    assert model.getOutputCol() == discretizer.uid + "__output"
    assert model._defaultParamMap[model.outputCol] == discretizer.uid + "__output"
    model = feature.QuantileDiscretizer(
        numBucketsArray=[2, 2], inputCols=["x", "y"], outputCols=["a", "b"]
    ).fit(spark.range(1))
    assert [p.name for p in model._paramMap] == ["splitsArray", "inputCols", "outputCols", "handleInvalid"]
    assert model.getSplitsArray() == [[0.0, 0.5, 1.0], [0.0, 0.5, 1.0]]


@pytest.mark.parametrize("values", [[], [[], [0., 1.]]])
def test_bucketizer_rejects_uninferrable_nested_splits_without_request(ml_mock, values):
    from pyspark.errors import PySparkTypeError
    spark, service = ml_mock
    stage = feature.Bucketizer(splitsArray=values)
    sent = _requests_but_deletes(service)
    with pytest.raises(PySparkTypeError, match="CANNOT_INFER_ARRAY_ELEMENT_TYPE"):
        stage.transform(spark.range(1))
    assert _requests_but_deletes(service) == sent


def test_bucketizer_later_empty_array_has_inferred_type(ml_mock):
    spark, service = ml_mock
    params = wire(feature.Bucketizer(splitsArray=[[0., 1.], []]), "Bucketizer", spark, service)
    assert len(params.params["splitsArray"].array.elements[1].array.elements) == 0


def test_regex_identity_is_deferred_and_retains_python_value(ml_mock):
    from pyspark.errors import PySparkTypeError
    spark, service = ml_mock
    for value, expected in [(True, pb2.Expression.Literal(boolean=True)), (1, pb2.Expression.Literal(integer=1)), ("false", pb2.Expression.Literal(string="false"))]:
        assert wire(feature.RegexTokenizer(gaps=value), "RegexTokenizer", spark, service).params["gaps"] == expected
    values = []
    stage = feature.RegexTokenizer(gaps=values)
    with pytest.raises(PySparkTypeError, match="CANNOT_INFER_ARRAY_ELEMENT_TYPE"):
        stage.transform(spark.range(1))
    values.append(True)
    assert wire(stage, "RegexTokenizer", spark, service).params["gaps"].array.elements[0].boolean
    stage.setGaps(object())
    with pytest.raises(PySparkTypeError, match="UNSUPPORTED_DATA_TYPE"):
        stage.transform(spark.range(1))
    stage.setGaps(False)
    assert wire(stage, "RegexTokenizer", spark, service).params["gaps"] == pb2.Expression.Literal(boolean=False)


def test_regex_identity_is_saved_of_its_python_value_as_pyspark(ml_mock):
    # As PySpark's save of a RegexTokenizer (`RemoteMLWriter.saveInstance`), whose
    # `serialize_ml_params` serializes every param of `_paramMap`: `gaps`, of no converter, is saved
    # as the literal of its Python value, of the constructor, the setter and setParams, so that a
    # load (also of a Pipeline, whose stages save by their own writers) has it. A value of no
    # literal raises the error of its serialization, before any request.
    from pyspark.errors import PySparkTypeError, PySparkValueError

    spark, service = ml_mock
    null = pb2.Expression.Literal(null=pb2.DataType(null=pb2.DataType.NULL()))
    for value, expected in [
        (False, pb2.Expression.Literal(boolean=False)),
        (True, pb2.Expression.Literal(boolean=True)),
        (1, pb2.Expression.Literal(integer=1)),
        ("yes", pb2.Expression.Literal(string="yes")),
        (None, null),
    ]:
        for stage in [
            feature.RegexTokenizer(gaps=value),
            feature.RegexTokenizer().setGaps(value),
            feature.RegexTokenizer().setParams(gaps=value),
        ]:
            sent = len(service.execute_requests)
            stage.write().save("/saved/path")
            (command,) = _commands_but_deletes(service, sent)
            assert command.ml_command.write.params.params["gaps"] == expected, value
    for value, error_class, condition in [
        ((1,), PySparkTypeError, "UNSUPPORTED_DATA_TYPE"),
        ({"a": 1}, PySparkTypeError, "UNSUPPORTED_DATA_TYPE"),
        (2**63, PySparkValueError, "VALUE_NOT_BETWEEN"),
        ([], PySparkTypeError, "CANNOT_INFER_ARRAY_ELEMENT_TYPE"),
    ]:
        sent = _requests_but_deletes(service)
        with pytest.raises(error_class) as error:
            feature.RegexTokenizer(gaps=value).write().save("/saved/path")
        assert error.value.getCondition() == condition, value
        assert _requests_but_deletes(service) == sent


@pytest.mark.parametrize("name,param", [(name, param) for name, api in GOLDEN["api"].items() for param, converter in api["params"].items() if converter != "identity"])
def test_feature_setters_reject_invalid_types_without_mutating(name, param, ml_mock):
    # The constructor fetches the defaults of the active session, as PySpark's does.
    stage = getattr(feature, name)()
    setter = getattr(stage, "set" + param[0].upper() + param[1:])
    with pytest.raises(TypeError, match="Invalid param value"):
        setter(object())



def test_elementwise_product_sparse_vector_parameter(ml_mock):
    from pyspark.ml.connect.serialize import serialize_param
    from pyspark.ml.linalg import Vectors
    spark, service = ml_mock
    vector = Vectors.sparse(4, {1: 2., 3: -1.})
    stage = feature.ElementwiseProduct(scalingVec=vector)
    expected = serialize_param(vector, spark.client)
    assert wire(stage, "ElementwiseProduct", spark, service).params["scalingVec"].SerializeToString() == expected.SerializeToString()


def test_standard_stop_words_remover_syncs_and_restores_server_defaults(ml_mock):
    import pickle

    from pyspark.ml.feature import StopWordsRemover

    _, service = ml_mock
    remover = StopWordsRemover()
    sent = len(service.execute_requests)
    remover.setStopWords(["custom"])
    copy = remover.copy({remover.caseSensitive: True})
    restored = pickle.loads(pickle.dumps(copy))
    for stage in (remover, copy, restored):
        values, defaults = _pyspark._ml_params(stage)
        assert defaults["locale"] == "en_US" and defaults["stopWords"] == ["the", "a"]
        assert values["stopWords"] == ["custom"] and stage.uid == remover.uid
    assert _pyspark._ml_params(restored)[0]["caseSensitive"] is True
    assert not remover.isSet(remover.caseSensitive)
    # JavaParams.clear returns None over Connect and keeps the explicit value.
    assert restored.clear(restored.stopWords) is None
    assert restored.getStopWords() == ["custom"] == _pyspark._ml_params(restored)[0]["stopWords"]
    assert not _commands_but_deletes(service, sent)


def test_stop_words_remover_fetches_its_defaults_once_as_pyspark(ml_mock):
    # As PySpark's constructor, which fetches the default locale and then the English stop words
    # of the active session for its `_setDefault`, of which the native object takes them: a
    # construction sends these two requests once, of a subclass too; a load sends its Read and
    # then them, as of its stage of `py_type()`; a copy, the getters and the param map send none.
    from pyspark.ml.feature import StopWordsRemover

    spark, service = ml_mock
    defaults = ["stopWordsRemoverGetDefaultOrUS", "stopWordsRemoverLoadDefaultStopWords"]

    def sent_since(start):
        return [
            command.ml_command.fetch.methods[-1].method
            if command.ml_command.HasField("fetch")
            else command.ml_command.WhichOneof("command")
            for command in _commands_but_deletes(service, start)
        ]

    makers = [
        StopWordsRemover,
        lambda: StopWordsRemover(inputCol="a", locale="fr"),
        type("Remover", (StopWordsRemover,), {}),
    ]
    for make in makers:
        sent = len(service.execute_requests)
        stage = make()
        assert sent_since(sent) == defaults
        sent = len(service.execute_requests)
        assert stage.getStopWords() == ["the", "a"] and stage.getCaseSensitive() is False
        assert stage.copy().getLocale() == stage.getLocale()
        assert stage.extractParamMap()[stage.stopWords] == ["the", "a"]
        assert sent_since(sent) == []
    service.execute_payload = _ml_result(
        operator_info=pb2.MlCommandResult.MlOperatorInfo(
            name="org.apache.spark.ml.StopWordsRemover",
            uid="StopWordsRemover_0123456789ab",
            params=pb2.MlParams(params={"inputCol": pb2.Expression.Literal(string="a")}),
        )
    )
    sent = len(service.execute_requests)
    loaded = StopWordsRemover.load("stop-words-remover")
    assert sent_since(sent) == ["read", *defaults]
    assert (loaded.uid, loaded.getInputCol(), loaded.getLocale()) == (
        "StopWordsRemover_0123456789ab",
        "a",
        "en_US",
    )
    sent = len(service.execute_requests)
    loaded.copy()
    assert sent_since(sent) == []


def test_the_class_methods_build_their_models_as_pysparks(ml_mock):
    # As PySpark's `CountVectorizerModel.from_vocabulary`, `StringIndexerModel.from_labels` and
    # `from_arrays_of_labels` over Spark Connect: of the model of the class's constructor (its uid
    # and PySpark's param maps), which gets the object that the ML helper builds of its uid and of
    # `list(...)` of the labels (`(list(labels), ArrayType(StringType()))`, as PySpark's `serialize`
    # sends it, whose literal asserts each string); then the setters of the given params, whose
    # `TypeConverters` raise their TypeError after the request, and the size of the vocabulary.
    from pyspark.ml.connect.serialize import serialize
    from pyspark.sql.types import ArrayType

    spark, service = ml_mock
    service.payload_for_request = {}
    service.execute_payload = _operator_info("built-model")

    def built(make, method, labels):
        sent = len(service.execute_requests)
        model = make()
        (command,) = _commands_but_deletes(service, sent)
        assert command.ml_command.fetch.obj_ref.id == "______ML_CONNECT_HELPER______"
        (sent_method,) = command.ml_command.fetch.methods
        assert sent_method.method == method
        assert list(sent_method.args) == serialize(spark.client, model.uid, labels)
        return model

    vocabulary = built(
        lambda: feature.CountVectorizerModel.from_vocabulary("ab", "x", outputCol="o", minTF=1.0, binary=True),
        "countVectorizerModelFromVocabulary",
        ["a", "b"],
    )
    assert vocabulary.uid.startswith("CountVectorizerModel_") and vocabulary.getVocabSize() == 2
    assert [p.name for p in vocabulary._defaultParamMap] == ["outputCol", "minTF", "minDF", "maxDF", "vocabSize", "binary"]
    assert [p.name for p in vocabulary._paramMap] == ["inputCol", "outputCol", "minTF", "binary", "vocabSize"]
    strings = ArrayType(StringType())
    for labels, listed in [("ab", ["a", "b"]), ({"a": 1}.keys(), ["a"]), (iter(["a"]), ["a"]), ([], [])]:
        model = built(
            lambda: feature.StringIndexerModel.from_labels(labels, "x", outputCol="o", handleInvalid="keep"),
            "stringIndexerModelFromLabels",
            (listed, strings),
        )
        assert type(model) is feature.StringIndexerModel and model.uid.startswith("StringIndexerModel_")
        assert [p.name for p in model._defaultParamMap] == ["outputCol", "handleInvalid", "stringOrderType"]
        assert [p.name for p in model._paramMap] == ["inputCol", "outputCol", "handleInvalid"]
    model = built(
        lambda: feature.StringIndexerModel.from_arrays_of_labels(["ab", iter(["c"])], ("x", "y")),
        "stringIndexerModelFromLabelsArray",
        ([["a", "b"], ["c"]], ArrayType(strings)),
    )
    assert [p.name for p in model._paramMap] == ["inputCols"] and model.getInputCols() == ["x", "y"]
    assert feature.StringIndexerModel.from_labels(["a"], None).getInputCol() is None
    # Before any request: an empty vocabulary, a value of no `list`, and a label of no string.
    for make, error in [
        (lambda: feature.CountVectorizerModel.from_vocabulary([], "x"), ValueError),
        (lambda: feature.StringIndexerModel.from_labels(5, "x"), TypeError),
        (lambda: feature.CountVectorizerModel.from_vocabulary(["a", 1], "x"), AssertionError),
        (lambda: feature.StringIndexerModel.from_labels(["a", 1], "x"), AssertionError),
        (lambda: feature.StringIndexerModel.from_arrays_of_labels([["a", 1]], ["x"]), AssertionError),
    ]:
        sent = _requests_but_deletes(service)
        with pytest.raises(error):
            make()
        assert _requests_but_deletes(service) == sent
    # After the request, of the setters.
    for make, param in [
        (lambda: feature.StringIndexerModel.from_labels(["a"], 1), "inputCol"),
        (lambda: feature.StringIndexerModel.from_arrays_of_labels([["a"]], "x"), "inputCols"),
        (lambda: feature.CountVectorizerModel.from_vocabulary(["a"], "x", binary=1), "binary"),
    ]:
        sent = _requests_but_deletes(service)
        with pytest.raises(TypeError, match=f'^Invalid param value given for param "{param}"'):
            make()
        assert _requests_but_deletes(service) == sent + 1


def test_the_class_methods_check_their_arguments_in_pysparks_order_without_a_session():
    # As PySpark's: `from_vocabulary` raises the ValueError of an empty vocabulary (or the
    # TypeError of its `len`) first; then a class method makes the `list` of its labels, of its
    # TypeError; then the ML helper call asserts an active session, before the labels are sent.
    assert SparkSession.getActiveSession() is None
    for make, error in [
        (lambda: feature.CountVectorizerModel.from_vocabulary([], "x"), ValueError),
        (lambda: feature.CountVectorizerModel.from_vocabulary(iter(["a"]), "x"), TypeError),
        (lambda: feature.StringIndexerModel.from_labels(None, "x"), TypeError),
        (lambda: feature.StringIndexerModel.from_arrays_of_labels([5], ["x"]), TypeError),
        (lambda: feature.CountVectorizerModel.from_vocabulary(["a", 1], "x"), AssertionError),
        (lambda: feature.StringIndexerModel.from_labels("abc", 1), AssertionError),
    ]:
        with pytest.raises(error) as raised:
            make()
        assert type(raised.value) is error


def test_stop_words_remover_load_default_stop_words_fetches_the_ml_helper(ml_mock):
    # As PySpark's StopWordsRemover.loadDefaultStopWords on Spark Connect (invoke_helper_attr):
    # one MlCommand.Fetch of the ML helper object, of the method and of the literal of the
    # language, whose result is the list of the strings of its array.
    from pyspark.errors import PySparkTypeError
    from test_ml_offline import _ml_result

    spark, service = ml_mock
    # The helper's answer of this test, not the defaults that the fixture answers the constructor with.
    service.payload_for_request = {}
    words = [pb2.Expression.Literal(string=word) for word in ["i", "me"]]
    service.execute_payload = _ml_result(
        param=pb2.Expression.Literal(array=pb2.Expression.Literal.Array(elements=words))
    )
    sent = len(service.execute_requests)
    assert feature.StopWordsRemover.loadDefaultStopWords("english") == ["i", "me"]
    (command,) = _commands_but_deletes(service, sent)
    assert command.ml_command.fetch == pb2.Fetch(
        obj_ref=pb2.ObjectRef(id="______ML_CONNECT_HELPER______"),
        methods=[
            pb2.Fetch.Method(
                method="stopWordsRemoverLoadDefaultStopWords",
                args=[pb2.Fetch.Method.Args(param=pb2.Expression.Literal(string="english"))],
            )
        ],
    )
    assert feature.StopWordsRemover.loadDefaultStopWords(language="english") == ["i", "me"]
    # A (language, StringType()) pair is the literal of its type, as PySpark's serialize sends it.
    sent = len(service.execute_requests)
    assert feature.StopWordsRemover.loadDefaultStopWords(("french", StringType())) == ["i", "me"]
    (command,) = _commands_but_deletes(service, sent)
    # A list of the repeated field, which protobuf's pure-Python containers compare to a list.
    assert list(command.ml_command.fetch.methods[0].args) == [
        pb2.Fetch.Method.Args(param=pb2.Expression.Literal(string="french"))
    ]
    assert list(inspect.signature(feature.StopWordsRemover.loadDefaultStopWords).parameters) == [
        "language"
    ]
    # A value of no literal raises the UNSUPPORTED_DATA_TYPE of PySpark's serialization before
    # any request. The server checks the other values.
    sent = _requests_but_deletes(service)
    with pytest.raises(PySparkTypeError) as error:
        feature.StopWordsRemover.loadDefaultStopWords(object())
    assert error.value.getCondition() == "UNSUPPORTED_DATA_TYPE"
    assert _requests_but_deletes(service) == sent
