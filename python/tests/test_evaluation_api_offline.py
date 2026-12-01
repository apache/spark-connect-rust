# SPDX-License-Identifier: Apache-2.0
"""The pyspark.ml.evaluation API of the native evaluators, without a server.

- The cases of PySpark's `Params` API, of `evaluate` with a param map that is refused before any
  request, and of `isLargerBetter` (`_evaluation_api_cases.params_api_cases`) against
  tests/golden/evaluation_api_cases.json (from scripts/capture_evaluation_api_cases_golden.py).
- The `evaluate` of a param map: it evaluates a copy of the evaluator, as PySpark's
  `Evaluator.evaluate` does, so that the request sends the params of the copy and the evaluator
  keeps its own.
- The names of the module: those of pyspark.ml.evaluation, its `Evaluator` PySpark's own.

Official PySpark runs them too, as the reference (`_native_classes.native_class`), and skips the
test of the names of the native module.
"""

import json
from pathlib import Path

import pytest
from _evaluation_api_cases import EVALUATORS, _cls, params_api_cases
from _native_classes import native_module
from pyspark.sql.connect import proto as pb2
from test_ml_offline import (
    _commands_but_deletes,
    _literal_value,
    _ml_result,
    _native_sent,
)
from test_ml_offline import (
    _ml_mock_server as _ml_mock_server,
)
from test_ml_offline import (
    ml_mock as _ml_fixture,
)

ml_mock = _ml_fixture

ROOT = Path(__file__).resolve().parents[2]
CASES = json.loads((ROOT / "tests/golden/evaluation_api_cases.json").read_text())


def test_evaluator_is_pysparks():
    # The Evaluator of the module is PySpark's own abstract base class of the native evaluators, so
    # that the module has the names of pyspark.ml.evaluation, as pyspark.ml.connect.tuning has
    # PySpark's ParamGridBuilder.
    from pyspark.ml import evaluation

    if native_module() is None:
        pytest.skip("of this client's native classes")
    from pyspark.ml.connect import evaluation as module

    assert module.JavaEvaluator is evaluation.JavaEvaluator
    assert module.Evaluator is evaluation.Evaluator
    assert module.__all__ == evaluation.__all__
    assert sorted(name for name in module.__all__ if name != "Evaluator") == sorted(EVALUATORS)
    for name in EVALUATORS:
        cls = _cls(name)
        assert cls is getattr(module, name)
        assert issubclass(cls, module.Evaluator), name
        assert isinstance(cls(), module.Evaluator), name


@pytest.mark.parametrize("name", list(EVALUATORS))
def test_params_api_cases_are_pyspark_mls(name):
    ours = params_api_cases(name)
    golden = CASES[name]["params_api"]
    assert sorted(ours) == sorted(golden)
    differ = {tag: (ours[tag], golden[tag]) for tag in golden if ours[tag] != golden[tag]}
    assert not differ, json.dumps(differ, indent=1)


@pytest.mark.parametrize("name", list(EVALUATORS))
def test_evaluate_of_a_param_map_evaluates_a_copy(ml_mock, name):
    # As PySpark's Evaluator.evaluate: the request of a param map is the one of the copy with that
    # map (of the same uid), and the evaluator itself sends what it sent before.
    spark, service = ml_mock
    cls = _cls(name)
    df = spark.range(1)
    evaluator = cls()
    before = _native_sent(spark, service, evaluator, [])
    alt = {getattr(evaluator, key): value for key, value in EVALUATORS[name]["alt"].items()}

    sent = len(service.execute_requests)
    service.execute_payload = _ml_result(param=pb2.Expression.Literal(double=0.5))
    assert evaluator.evaluate(df, alt) == 0.5
    evaluate = _commands_but_deletes(service, sent)[0].ml_command.evaluate
    assert evaluate.evaluator.uid == evaluator.uid
    assert evaluate.evaluator.name == f"org.apache.spark.ml.evaluation.{name}"
    assert {key: _literal_value(v) for key, v in evaluate.params.params.items()} == _native_sent(
        spark, service, evaluator.copy(alt), []
    )
    assert _native_sent(spark, service, evaluator, []) == before


def test_subclass_evaluates_and_saves_its_selected_jvm_class(ml_mock, tmp_path):
    from pyspark.ml.evaluation import RegressionEvaluator

    class CustomEvaluator(RegressionEvaluator):
        pass

    spark, service = ml_mock
    evaluator = CustomEvaluator()
    evaluator._java_obj = "com.example.CustomEvaluator"
    service.execute_payload = _ml_result(param=pb2.Expression.Literal(double=0.75))
    assert evaluator.evaluate(spark.range(1)) == 0.75
    command = _commands_but_deletes(service)[-1].ml_command.evaluate
    assert command.evaluator.name == evaluator._java_obj and command.evaluator.uid == evaluator.uid
    writer = evaluator.write()
    evaluator._java_obj = "com.example.OtherEvaluator"
    writer.save(str(tmp_path / "saved"))
    assert _commands_but_deletes(service)[-1].ml_command.write.operator.name == evaluator._java_obj
    evaluator._java_obj = None
    with pytest.raises(AssertionError):
        evaluator.evaluate(spark.range(1))
    with pytest.raises(AssertionError):
        writer.save(str(tmp_path / "invalid"))
