# SPDX-License-Identifier: Apache-2.0
"""Python subclasses of the native ML classes, as of PySpark's classes: their constructors, uids,
copies and dispatchers, and the errors of a call that does not bind. Official PySpark runs them
too, as the reference (`_native_classes.native_class`), and skips the tests of the native classes'
own members."""

import sys

import pytest
from _native_classes import native_class, native_module


def _cls(module, name):
    return native_class(f"pyspark.ml.connect.{module}", name, f"pyspark.ml.{module}")


def _unexpected(qualname, name):
    # CPython 3.10+ names the function's qualified name in the message of an unexpected keyword.
    prefix = f"{qualname}" if sys.version_info >= (3, 10) else qualname.rsplit(".", 1)[-1]
    return f"{prefix}() got an unexpected keyword argument '{name}'"


def test_a_subclass_constructs_of_the_keywords_of_its_super_init():
    # PySpark's `__init__` sets the params of its keywords: a subclass's own `__init__` passes them,
    # of any arguments of its own, as `object.__new__` leaves them to it.
    LR = _cls("classification", "LogisticRegression")

    class A(LR):
        pass

    class B(LR):
        def __init__(self, n):
            super().__init__(maxIter=n)

    class C(LR):
        def __init__(self):
            super().__init__(maxIter=7)

    class E(LR):
        def __init__(self, **kwargs):
            kwargs.setdefault("regParam", 0.5)
            super().__init__(**kwargs)
            self.tag = "t"

    assert A().getMaxIter() == 100 and A(maxIter=3).getMaxIter() == 3
    assert B(9).getMaxIter() == 9 and not B(9).isSet("regParam")
    assert C().getMaxIter() == 7
    assert E().getRegParam() == 0.5 and E(regParam=0.2).getRegParam() == 0.2
    assert E().tag == "t"
    # `keyword_only` records the keywords of the call, as PySpark's does.
    assert B(9)._input_kwargs == {"maxIter": 9}
    assert LR(maxIter=4, tol=0.5)._input_kwargs == {"maxIter": 4, "tol": 0.5}


def test_a_subclass_has_a_uid_of_its_own_name_and_the_defaults_of_it():
    # `Identifiable._randomUID` names the uid after the class of the object, and the defaults of
    # the uid (outputCol) and of the class's name (seed) follow it: of the `JavaModel.__init__` of
    # a model too.
    LR = _cls("classification", "LogisticRegression")
    DT = _cls("classification", "DecisionTreeClassifier")
    Binarizer = _cls("feature", "Binarizer")
    DTModel = _cls("classification", "DecisionTreeClassificationModel")
    IndexerModel = _cls("feature", "StringIndexerModel")

    class Sub(LR):
        pass

    class Tree(DT):
        pass

    class Bin(Binarizer):
        pass

    class Fitted(DTModel):
        pass

    class Indexer(IndexerModel):
        pass

    for obj, name in [
        (Sub(), "Sub"),
        (LR(), "LogisticRegression"),
        (Tree(), "Tree"),
        (Fitted(), "Fitted"),
        (DTModel(), "DecisionTreeClassificationModel"),
    ]:
        prefix, suffix = obj.uid.rsplit("_", 1)
        assert prefix == name and len(suffix) == 12
    assert Tree().getSeed() == hash("Tree") and Fitted().getSeed() == hash("Fitted")
    b = Bin(threshold=0.5)
    assert b.uid.startswith("Bin_") and b.getOutputCol() == b.uid + "__output"
    indexer = Indexer()
    assert indexer.uid.startswith("Indexer_") and indexer.getOutputCol() == indexer.uid + "__output"
    # A subclass of a meta-model, whose constructor takes its objects (`PipelineModel(stages)`),
    # as of the `_randomUID` of PySpark's `Identifiable.__init__`.
    model = _cls("classification", "LogisticRegressionModel")()
    for base, make in [
        (_cls("pipeline", "PipelineModel"), lambda cls: cls([])),
        (_cls("classification", "OneVsRestModel"), lambda cls: cls([])),
        (_cls("tuning", "CrossValidatorModel"), lambda cls: cls(model)),
        (_cls("tuning", "TrainValidationSplitModel"), lambda cls: cls(model)),
    ]:
        sub = type("My" + base.__name__, (base,), {})
        prefix, suffix = make(sub).uid.rsplit("_", 1)
        assert prefix == sub.__name__ and len(suffix) == 12, base
        assert make(base).uid.startswith(base.__name__ + "_"), base


def test_the_uid_is_assignable_as_pysparks():
    LR = _cls("classification", "LogisticRegression")
    x = LR(maxIter=3)
    x.uid = "LogisticRegression_abcdefabcdef"
    assert x.uid == "LogisticRegression_abcdefabcdef" and repr(x) == x.uid
    assert x.extractParamMap()[x.maxIter] == 3


def test_a_copy_keeps_the_class_and_the_attributes_of_the_object():
    # PySpark's `Params.copy` makes its copy of `copy.copy`: of the object's class (a subclass) and
    # of its attributes, shared.
    LR = _cls("classification", "LogisticRegression")

    class A(LR):
        pass

    a = A(maxIter=4)
    a.tag = [1]
    c = a.copy()
    assert type(c) is A and c.uid == a.uid and c.getMaxIter() == 4 and c.tag is a.tag
    d = a.copy({a.maxIter: 6})
    assert type(d) is A and d.getMaxIter() == 6 and a.getMaxIter() == 4
    plain = LR()
    plain.extra = 5
    assert plain.copy().extra == 5 and type(plain.copy()) is LR


def test_the_dispatchers_are_pysparks_own():
    # `fit`, `fitMultiple`, `transform`, `evaluate`, `save` and `load` are PySpark's functions,
    # which run `_fit`, `_transform`, `_evaluate`, `copy`, `write` and `read` of the object.
    from pyspark.ml import classification
    from pyspark.ml.base import Estimator, Transformer
    from pyspark.ml.evaluation import Evaluator
    from pyspark.ml.util import MLReadable, MLWritable

    LR = _cls("classification", "LogisticRegression")
    LRModel = _cls("classification", "LogisticRegressionModel")
    Evaluation = _cls("evaluation", "BinaryClassificationEvaluator")
    assert LR.fit is Estimator.fit and LR.fitMultiple is Estimator.fitMultiple
    assert LRModel.transform is Transformer.transform
    assert Evaluation.evaluate is Evaluator.evaluate
    assert LR.save is MLWritable.save and LR.load.__func__ is MLReadable.load.__func__
    assert LR.__doc__ == classification.LogisticRegression.__doc__


def test_a_call_that_does_not_bind_raises_pysparks_message():
    LR = _cls("classification", "LogisticRegression")
    LRModel = _cls("classification", "LogisticRegressionModel")
    with pytest.raises(TypeError, match="^Method __init__ forces keyword arguments.$"):
        LR(1)
    with pytest.raises(TypeError) as error:
        LR(foo=1)
    assert str(error.value) == _unexpected("LogisticRegression.__init__", "foo")
    with pytest.raises(TypeError) as error:
        LRModel(None, None)
    assert str(error.value).endswith("__init__() takes from 1 to 2 positional arguments but 3 were given")
    with pytest.raises(AssertionError):
        LRModel(java_model=object())


def test_a_copy_checks_its_extra_before_the_params_walk():
    # `_copyValues` checks `extra` before it reads the params, which raises the AssertionError of a
    # model of no server-side object of cached members (an ensemble's `trees`).
    GBT = _cls("classification", "GBTClassificationModel")
    with pytest.raises(TypeError, match=r"^Expecting a dict, but received an object of type <class 'list'>\.$"):
        GBT().copy([1])
    with pytest.raises(TypeError, match="^Expecting a valid instance of Param, but received: maxDepth$"):
        GBT().copy({"maxDepth": 3})
    with pytest.raises(AssertionError):
        GBT().copy()


class _PicklableSubclass(_cls("classification", "LogisticRegression")):
    """A subclass that `pickle` finds by its module and name."""


def test_the_modules_have_pysparks_readers_and_writers_of_the_python_format():
    # PySpark's own classes, which its modules have and their `__all__` does not name.
    import importlib

    if native_module() is None:
        pytest.skip("of this client's native classes")
    helpers = {
        "pipeline": [
            "PipelineReader",
            "PipelineWriter",
            "PipelineModelReader",
            "PipelineModelWriter",
            "PipelineSharedReadWrite",
        ],
        "tuning": [
            "CrossValidatorReader",
            "CrossValidatorWriter",
            "CrossValidatorModelReader",
            "CrossValidatorModelWriter",
            "TrainValidationSplitReader",
            "TrainValidationSplitWriter",
            "TrainValidationSplitModelReader",
            "TrainValidationSplitModelWriter",
        ],
        "classification": [
            "OneVsRestReader",
            "OneVsRestWriter",
            "OneVsRestModelReader",
            "OneVsRestModelWriter",
        ],
    }
    for module, names in helpers.items():
        ours = importlib.import_module(f"pyspark.ml.connect.{module}")
        pysparks = importlib.import_module(f"pyspark.ml.{module}")
        for name in names:
            assert getattr(ours, name) is getattr(pysparks, name), (module, name)
            assert name not in getattr(ours, "__all__", []), (module, name)


def test_copy_deepcopy_and_pickle_of_an_estimator_an_evaluator_and_a_pipeline():
    # PySpark's objects copy, copy deep and pickle of their attributes: `copy.copy` shares them
    # (and a Pipeline's stages), `copy.deepcopy` and `pickle` copy them.
    import copy
    import pickle

    Evaluator = _cls("evaluation", "BinaryClassificationEvaluator")
    Binarizer = _cls("feature", "Binarizer")
    Pipeline = _cls("pipeline", "Pipeline")
    lr = _PicklableSubclass(maxIter=4)
    lr.extra = [1]
    for copied in (copy.copy(lr), copy.deepcopy(lr), pickle.loads(pickle.dumps(lr))):
        assert type(copied) is _PicklableSubclass and copied.uid == lr.uid
        assert copied.getMaxIter() == 4
        assert copied.extra == [1] and copied.isSet("maxIter") and not copied.isSet("tol")
    assert copy.copy(lr).extra is lr.extra and copy.deepcopy(lr).extra is not lr.extra
    evaluator = Evaluator(metricName="areaUnderPR")
    for copied in (copy.copy(evaluator), copy.deepcopy(evaluator), pickle.loads(pickle.dumps(evaluator))):
        assert copied.getMetricName() == "areaUnderPR" and copied.uid == evaluator.uid
    stage = Binarizer(threshold=0.5, inputCol="x", outputCol="y")
    pipeline = Pipeline(stages=[stage])
    assert copy.copy(pipeline).getStages()[0] is stage
    deep = copy.deepcopy(pipeline).getStages()[0]
    assert deep is not stage and deep.uid == stage.uid and deep.getThreshold() == 0.5
    assert pickle.loads(pickle.dumps(pipeline)).getStages()[0].getThreshold() == 0.5


class _ReducedSubclass(_cls("classification", "LogisticRegression")):
    """A subclass of its own `__reduce__`."""

    def __reduce__(self):
        return (str, ("reduced",))


class _StateSubclass(_cls("classification", "LogisticRegression")):
    """A subclass of its own `__getstate__`, of the attributes of the object and one of its own."""

    def __getstate__(self):
        state = dict(self.__dict__)
        state["extra"] = 1
        return state


class _SetStateSubclass(_cls("classification", "LogisticRegression")):
    """A subclass of its own `__setstate__`, which takes the attributes of the state."""

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.restored = True


class _LockedTokenizer(_cls("feature", "Tokenizer")):
    """A subclass of a lock, which its `__getstate__` drops and its `__setstate__` makes again."""

    def __init__(self, **kwargs):
        import threading

        super().__init__(**kwargs)
        self._lock = threading.Lock()

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["_lock"]
        return state

    def __setstate__(self, state):
        import threading

        self.__dict__.update(state)
        self._lock = threading.Lock()


def test_a_subclass_of_its_own_reduce_or_state_copies_and_pickles_of_them_as_pysparks():
    # PySpark's object is a plain object, of no `__copy__`: `copy.copy` (and `Params.copy` of it),
    # `copy.deepcopy` and `pickle` run a subclass's own `__reduce__`, `__getstate__` and
    # `__setstate__`, of PySpark's state of the object, its attributes, of its param maps and its
    # uid (`__dict__`, which `object.__getstate__` gives), so that the copy keeps its uid, params
    # and attributes, and a Pipeline of such a stage copies deep of them.
    import copy
    import pickle

    for copier in (copy.copy, copy.deepcopy, lambda obj: pickle.loads(pickle.dumps(obj))):
        assert copier(_ReducedSubclass(maxIter=3)) == "reduced"
    state = _StateSubclass(maxIter=3)
    assert state.__getstate__()["uid"] == state.uid and "uid" in vars(state)
    protocols = range(pickle.HIGHEST_PROTOCOL + 1)
    for copied in (
        copy.copy(state),
        state.copy(),
        copy.deepcopy(state),
        *(pickle.loads(pickle.dumps(state, protocol)) for protocol in protocols),
    ):
        assert type(copied) is _StateSubclass and copied.extra == 1 and copied.uid == state.uid
        assert copied.getMaxIter() == 3 and copied.isSet("maxIter") and not copied.isSet("tol")
    restored = _SetStateSubclass(maxIter=4)
    pickled = pickle.loads(pickle.dumps(restored))
    for copied in (copy.copy(restored), copy.deepcopy(restored), pickled):
        assert copied.restored is True and copied.uid == restored.uid and copied.getMaxIter() == 4
    tokenizer = _LockedTokenizer(inputCol="text", outputCol="words")
    pickled = pickle.loads(pickle.dumps(tokenizer))
    for copied in (copy.copy(tokenizer), copy.deepcopy(tokenizer), pickled):
        assert copied.uid == tokenizer.uid and copied.getInputCol() == "text"
        assert copied.getOutputCol() == "words" and copied._lock is not tokenizer._lock
    stage = copy.deepcopy(_cls("pipeline", "Pipeline")(stages=[tokenizer])).getStages()[0]
    assert type(stage) is _LockedTokenizer and stage.uid == tokenizer.uid
    assert stage.getInputCol() == "text"


def test_a_state_of_an_earlier_version_of_this_client_still_loads():
    # This client's state of an earlier version, of the uid, the set params and the own defaults of
    # the object by name and of its attributes, which a pickle of it holds: `__setstate__` reads
    # it, of an object of the class's `__new__`, as `copyreg.__newobj__` makes it.
    if native_module() is None:
        pytest.skip("of this client's native classes")
    LR = _cls("classification", "LogisticRegression")
    obj = LR.__new__(LR)
    uid = "LogisticRegression_abcdefabcdef"
    state = {"uid": uid, "params": {"maxIter": 5}, "defaults": {}, "__dict__": {"tag": [1]}}
    obj.__setstate__(state)
    assert obj.uid == uid and obj.getMaxIter() == 5 and obj.isSet("maxIter") and obj.tag == [1]
    assert obj.maxIter.parent == uid


def test_the_params_objects_pickle_at_every_protocol_as_pysparks():
    # PySpark's objects pickle as plain objects at every protocol, of their attributes: below
    # protocol 2 too, of the reduce of `copyreg`, where the default reduce of a class of a native
    # base fails. An estimator, a transformer, an evaluator, the meta-algorithms and the models of
    # no server-side object load of their class, uid, params and attributes.
    import pickle

    LR = _cls("classification", "LogisticRegression")
    Tokenizer = _cls("feature", "Tokenizer")
    Evaluator = _cls("evaluation", "RegressionEvaluator")

    def params(obj):
        # The values of the params of obj, by name, of a stage or an estimator by its uid.
        def value(given):
            if isinstance(given, list):
                return [value(item) for item in given]
            return getattr(given, "uid", given)

        return {param.name: value(given) for param, given in obj.extractParamMap().items()}

    subclass = _PicklableSubclass(maxIter=4)
    subclass.extra = [1]
    objects = [
        subclass,
        LR(maxIter=3, regParam=0.5),
        Tokenizer(inputCol="a", outputCol="b"),
        Evaluator(metricName="mae"),
        _cls("pipeline", "Pipeline")(stages=[Tokenizer(inputCol="a")]),
        _cls("tuning", "CrossValidator")(estimator=LR(), evaluator=Evaluator(), numFolds=3),
        _cls("classification", "OneVsRest")(classifier=LR(maxIter=2)),
        _cls("fpm", "PrefixSpan")(minSupport=0.5),
        _cls("classification", "LogisticRegressionModel")(),
        _cls("pipeline", "PipelineModel")(stages=[]),
        _cls("classification", "OneVsRestModel")(models=[]),
    ]
    for obj in objects:
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            loaded = pickle.loads(pickle.dumps(obj, protocol))
            assert type(loaded) is type(obj) and loaded.uid == obj.uid, (obj, protocol)
            assert params(loaded) == params(obj), (obj, protocol)
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        assert pickle.loads(pickle.dumps(subclass, protocol)).extra == [1], protocol


def test_copy_deepcopy_and_pickle_of_a_model_of_no_server_side_object():
    import copy
    import pickle

    LRModel = _cls("classification", "LogisticRegressionModel")
    model = LRModel()
    for copied in (copy.copy(model), copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert type(copied) is LRModel and copied.uid == model.uid


def test_a_writer_and_a_reader_copy_and_pickle_as_pysparks_plain_objects():
    # PySpark's writers and readers copy, copy deep and pickle at every protocol as plain objects,
    # of their class and attributes: `copy.copy` shares the attributes (a writer's `_instance` and
    # `optionMap`), and `copy.deepcopy` and `pickle` copy them; a reader's `_clazz` is the class.
    import copy
    import pickle

    LR = _cls("classification", "LogisticRegression")
    Evaluator = _cls("evaluation", "RegressionEvaluator")
    Pipeline = _cls("pipeline", "Pipeline")
    protocols = range(pickle.HIGHEST_PROTOCOL + 1)
    for obj in (LR(maxIter=4), Evaluator(metricName="mae"), Pipeline(stages=[LR(maxIter=4)])):
        writer = obj.write().overwrite().option("A", 1)
        shallow, deep = copy.copy(writer), copy.deepcopy(writer)
        for copied in [shallow, deep, *(pickle.loads(pickle.dumps(writer, p)) for p in protocols)]:
            assert type(copied) is type(writer) and list(vars(copied)) == list(vars(writer))
            assert copied.shouldOverwrite is True and copied.optionMap == {"a": "1"}
            assert type(copied._instance) is type(obj) and copied._instance.uid == obj.uid
        assert shallow._instance is obj and shallow.optionMap is writer.optionMap
        assert deep._instance is not obj and deep.optionMap is not writer.optionMap
        reader = type(obj).read()
        for copied in [
            copy.copy(reader),
            copy.deepcopy(reader),
            *(pickle.loads(pickle.dumps(reader, p)) for p in protocols),
        ]:
            assert type(copied) is type(reader)
            assert vars(copied) == {"_sparkSession": None, "_clazz": type(obj)}
    # A copy of a writer of a subclass is of the subclass, of its attributes.
    Sub = type("Sub", (type(LR().write()),), {})
    writer = Sub(LR())
    writer.extra = 1
    for copied in (copy.copy(writer), copy.deepcopy(writer)):
        assert type(copied) is Sub and list(vars(copied)) == list(vars(writer))


def test_a_model_of_no_server_side_object_has_no_summary_of_pysparks_params_walk():
    # PySpark's `_summary`, which its fit sets: a model of no server-side object has none, of the
    # `_java_obj` of its `__init__`, None, and the params walk (`Params.params`), which reads the
    # attributes of the `dir()` of the object, and so its `explainParams` and `copy`, take it.
    for model in (
        _cls("classification", "LogisticRegressionModel")(),
        _cls("clustering", "KMeansModel")(),
        _cls("regression", "LinearRegressionModel")(),
    ):
        assert not hasattr(model, "_summary") and not model.hasSummary
        assert model._java_obj is None
        names = [param.name for param in model.params]
        assert "maxIter" in names and names == sorted(names), names
        assert model.copy().uid == model.uid and "maxIter" in model.explainParams()



def test_the_params_take_numpy_values_as_pysparks_type_converters_do():
    # PySpark's converters: a NumPy string stays as given (it is a str), a NumPy int64 becomes an
    # int, and a float32 is no float of `toFloat`; the native object takes the values of the map.
    import numpy as np

    LR = _cls("classification", "LogisticRegression")
    lr = LR(family=np.str_("multinomial"))
    assert type(lr.getFamily()) is np.str_ and lr.getFamily() == "multinomial"
    assert type(lr.setMaxIter(np.int64(3)).getMaxIter()) is int
    message = 'Invalid param value given for param "regParam". Could not convert 0.5 to float'
    with pytest.raises(TypeError, match=f"^{message}$"):
        lr.setRegParam(np.float32(0.5))
    if native_module() is not None:
        native_module()._ml_sync(
            lr,
            {p.name: v for p, v in lr._paramMap.items()},
            {p.name: v for p, v in lr._defaultParamMap.items()},
        )
        assert native_module()._ml_params(lr)[0]["family"] == "multinomial"
    StringIndexer = _cls("feature", "StringIndexer")
    columns = StringIndexer(inputCols=[np.str_("a"), "b"]).getInputCols()
    assert [type(c) for c in columns] == [np.str_, str]


def test_the_private_params_state_is_pysparks():
    # PySpark's `_paramMap` and `_defaultParamMap` (by Param, in the order that they were set: the
    # defaults of a new object in its constructor's order), its `_set`, `_setDefault`,
    # `_copyValues` and `_input_kwargs`, of the object's attributes.
    LR = _cls("classification", "LogisticRegression")
    lr = LR(maxIter=5, regParam=0.1)
    assert [p.name for p in lr._paramMap] == ["maxIter", "regParam"]
    assert lr._input_kwargs == {"maxIter": 5, "regParam": 0.1}
    names = [p.name for p in lr._defaultParamMap]
    assert names[:4] == ["maxBlockSizeInMB", "threshold", "aggregationDepth", "standardization"]
    assert [p.name for p in lr.extractParamMap()][:4] == names[:4]
    assert lr._set(tol=0.5) is lr and lr.getTol() == 0.5 and lr.isSet("tol")
    lr._setDefault(maxIter=7)
    assert lr._defaultParamMap[lr.maxIter] == 7 and lr.getMaxIter() == 5
    other = LR()
    lr._copyValues(other)
    assert other.getMaxIter() == 5 and other.getTol() == 0.5
    with pytest.raises(TypeError, match="^Expecting a valid instance of Param, but received: x$"):
        lr._copyValues(LR(), {"x": 1})
    # A copy, a fit's model and a load are of the order of PySpark's `_copyValues` (of `params`).
    assert [p.name for p in lr.copy().extractParamMap()][:3] == [
        "aggregationDepth",
        "elasticNetParam",
        "family",
    ]


def test_an_assignment_of_the_uid_keeps_the_params_of_the_old_uid():
    # As PySpark's: an assignment of `uid` keeps the Params of the old uid, which do not belong to
    # the object, so the calls of a Param raise PySpark's ValueError, and those of a name read
    # the map; `_resetUid` gives them the new uid.
    LR = _cls("classification", "LogisticRegression")
    lr = LR(maxIter=7)
    old = lr.uid
    lr.uid = "LogisticRegression_abcdefabcdef"
    assert lr.maxIter.parent == old
    for call in (lr.getMaxIter, lambda: lr.isSet(lr.maxIter), lambda: lr.explainParam("maxIter")):
        with pytest.raises(ValueError, match="does not belong to"):
            call()
    assert lr.isSet("maxIter") is True
    assert [p.parent for p in lr.extractParamMap()][:1] == [old]
    # `_set` reads the Param of the name, of no check of its parent.
    assert lr.setMaxIter(3) is lr and lr.getOrDefault("maxIter") == 3
    assert lr.copy().uid == "LogisticRegression_abcdefabcdef"
    reset = LR(maxIter=7)._resetUid("LogisticRegression_abcdefabcdef")
    assert reset.uid == "LogisticRegression_abcdefabcdef" and reset.maxIter.parent == reset.uid
    assert reset.getMaxIter() == 7 and reset.setMaxIter(3).getMaxIter() == 3


def test_the_params_api_raises_pysparks_messages_of_a_call_that_does_not_bind():
    # PySpark's own functions of the Params API, of their qualified names.
    LR = _cls("classification", "LogisticRegression")
    lr = LR()
    cases = [
        (lambda: lr.getParam(foo=1), "Params.getParam() got an unexpected keyword argument 'foo'"),
        (lambda: lr.isSet(), "Params.isSet() missing 1 required positional argument: 'param'"),
        (lambda: lr.copy(foo=1), "JavaParams.copy() got an unexpected keyword argument 'foo'"),
        (lambda: lr.setMaxIter(), "LogisticRegression.setMaxIter() missing 1 required positional argument: 'value'"),
    ]
    if sys.version_info < (3, 10):
        return
    for call, message in cases:
        with pytest.raises(TypeError) as error:
            call()
        assert str(error.value) == message


def test_a_native_member_takes_the_params_of_the_maps_of_the_objects_that_its_object_holds():
    # The native members of an object read the native objects that it holds (an OneVsRest's
    # classifier, a Pipeline's stages, a validator's estimator, evaluator and grids, a
    # PipelineModel's stages), whose params are of their own maps: they are synced with it.
    if native_module() is None:
        pytest.skip("of this client's native classes")
    LR = _cls("classification", "LogisticRegression")
    OneVsRest = _cls("classification", "OneVsRest")
    Pipeline = _cls("pipeline", "Pipeline")
    PipelineModel = _cls("pipeline", "PipelineModel")
    CrossValidator = _cls("tuning", "CrossValidator")
    Evaluator = _cls("evaluation", "BinaryClassificationEvaluator")
    Binarizer = _cls("feature", "Binarizer")

    def native_set(obj):
        return native_module()._ml_params(obj)[0]

    def unsynced_lr(**params):
        # Direct dictionary writes bypass eager setters; holders must still sync them.
        instance = LR()
        instance._paramMap.update({getattr(instance, name): value for name, value in params.items()})
        return instance

    lr = unsynced_lr(maxIter=3)
    assert native_set(lr) == {}
    lr.write()
    assert native_set(lr) == {"maxIter": 3}
    classifier = unsynced_lr(regParam=0.25)
    OneVsRest(classifier=classifier).write()
    assert native_set(classifier) == {"regParam": 0.25}
    stage = Binarizer(threshold=0.5)
    Pipeline(stages=[stage]).write()
    assert native_set(stage) == {"threshold": 0.5}
    held = Binarizer(inputCol="x")
    model = PipelineModel(stages=[held])
    held.setThreshold(0.75)
    model.write()
    assert native_set(held) == {"inputCol": "x", "threshold": 0.75}
    estimator, evaluator, grid = unsynced_lr(tol=0.5), Evaluator(metricName="areaUnderPR"), unsynced_lr(maxIter=9)
    ovr = OneVsRest(classifier=estimator)
    CrossValidator(
        estimator=ovr, evaluator=evaluator, estimatorParamMaps=[{ovr.classifier: grid}]
    ).write()
    assert native_set(estimator) == {"tol": 0.5} and native_set(grid) == {"maxIter": 9}
    assert native_set(evaluator) == {"metricName": "areaUnderPR"}


def test_the_meta_algorithms_and_their_models_have_no_java_obj_as_pysparks():
    # PySpark's Pipeline, OneVsRest, validators and their models are no Java wrappers, of no
    # `_java_obj`; an estimator's is the name of its JVM class, and a model of no server-side
    # object's None (of `JavaWrapper.__init__`).
    model = _cls("classification", "LogisticRegressionModel")()
    for obj in (
        _cls("pipeline", "Pipeline")(),
        _cls("pipeline", "PipelineModel")([]),
        _cls("classification", "OneVsRest")(),
        _cls("classification", "OneVsRestModel")([]),
        _cls("tuning", "CrossValidator")(),
        _cls("tuning", "CrossValidatorModel")(model),
        _cls("tuning", "TrainValidationSplit")(),
        _cls("tuning", "TrainValidationSplitModel")(model),
    ):
        name = type(obj).__name__
        with pytest.raises(AttributeError, match=f"^'{name}' object has no attribute '_java_obj'$"):
            obj._java_obj  # noqa: B018
        assert not hasattr(obj, "_java_obj") and "uid" in vars(obj), name
        # Nor their `__del__`, of `JavaWrapper`.
        assert "__del__" not in dir(obj), name
    lr = _cls("classification", "LogisticRegression")()
    assert lr._java_obj == "org.apache.spark.ml.classification.LogisticRegression"
    assert model._java_obj is None


def test_cloudpickle_pickles_the_native_members_of_a_public_class_as_pysparks():
    # PySpark's members, of its classes, pickle by reference; those of a public class that run a
    # native member (a method, a property, a class method) are functions of PySpark's qualified
    # names, which cloudpickle pickles by value of a reference to the native member, as it pickles
    # a closure or a `functools.partial` of one (the function of a UDF): they all load and run.
    import functools
    import pickle

    from pyspark import cloudpickle

    LR = _cls("classification", "LogisticRegression")
    LRModel = _cls("classification", "LogisticRegressionModel")
    lr = LR(maxIter=3)
    coefficients = _cls("classification", "LinearSVCModel").coefficients
    for member in (lr.write, LR.read, LRModel.summary, coefficients):
        loaded = pickle.loads(cloudpickle.dumps(member))
        assert type(loaded) is type(member)
        assert type(pickle.loads(cloudpickle.dumps(lambda: member))()) is type(member)
    writer = pickle.loads(cloudpickle.dumps(functools.partial(lr.write)))()
    assert type(writer).__name__ == "RemoteMLWriter" and writer._instance.getMaxIter() == 3
    assert type(pickle.loads(cloudpickle.dumps(LR.read))()).__name__ == "RemoteMLReader"
    explained = pickle.loads(cloudpickle.dumps(functools.partial(lr.explainParam, "maxIter")))
    assert explained() == lr.explainParam("maxIter")


def test_the_native_members_of_a_public_class_have_pysparks_docstrings_and_signatures():
    # PySpark's docstring, signature, module and qualified name of each member: of the class of
    # PySpark's that defines it (`JavaMLWritable.write`, of the wrapper of `try_remote_write`), not
    # of the class of the object.
    import inspect

    import pyspark.ml.classification as reference

    LR = _cls("classification", "LogisticRegression")
    LRModel = _cls("classification", "LogisticRegressionModel")
    for public, pysparks, name, qualname in [
        (LR, reference.LogisticRegression, "write", "JavaMLWritable.write"),
        (LR, reference.LogisticRegression, "_fit", "JavaEstimator._fit"),
        (LR, reference.LogisticRegression, "clear", "JavaParams.clear"),
        (LRModel, reference.LogisticRegressionModel, "predict", "JavaPredictionModel.predict"),
        (LRModel, reference.LogisticRegressionModel, "predictRaw", "_JavaClassificationModel.predictRaw"),
        (LRModel, reference.LogisticRegressionModel, "evaluate", "LogisticRegressionModel.evaluate"),
        (LRModel, reference.LogisticRegressionModel, "_transform", "JavaTransformer._transform"),
    ]:
        member = getattr(public, name)
        assert member.__doc__ == getattr(pysparks, name).__doc__, name
        assert inspect.signature(member) == inspect.signature(getattr(pysparks, name)), name
        assert member.__qualname__ == qualname
        assert member.__module__ == getattr(pysparks, name).__module__, name


def _native_and_pysparks_classes():
    """The public class of each native class of `pyspark.ml.connect` and PySpark's class of its
    name: of the `__all__` of each module of `pyspark.ml` (and Pipeline and PipelineModel), but
    PySpark's own classes, which the package has as they are (`Evaluator`, `ParamGridBuilder`)."""
    import importlib

    pairs = []
    for module in (*_PARAMS_MODULES, "pipeline"):
        reference = importlib.import_module(f"pyspark.ml.{module}")
        ours = importlib.import_module(f"pyspark.ml.connect.{module}")
        for name in getattr(reference, "__all__", ["Pipeline", "PipelineModel"]):
            public, pysparks = getattr(ours, name, None), getattr(reference, name)
            native = getattr(native_module(), name, None)
            if public is pysparks and isinstance(native, type) and issubclass(public, native):
                # Migrated standard and compatibility imports alias the same public class.
                # Its retained upstream base still provides an independent reference.
                pysparks = next(
                    base for base in public.__bases__ if base.__name__ == name and base is not native
                )
            if isinstance(public, type) and public is not pysparks:
                pairs.append((public, pysparks))
    return pairs


_PARAMS_MODULES = (
    "classification",
    "clustering",
    "evaluation",
    "feature",
    "fpm",
    "recommendation",
    "regression",
    "tuning",
)


def _function_metadata(function):
    """What `inspect`, `help` and `typing` read of a function: its module, qualified name, name,
    docstring, signature, annotations and resolved type hints (or the type of their error)."""
    import inspect
    import typing

    try:
        hints = typing.get_type_hints(function)
    except Exception as error:  # noqa: BLE001 - PySpark's forward references of TYPE_CHECKING
        hints = type(error)
    return (
        function.__module__,
        function.__qualname__,
        function.__name__,
        function.__doc__,
        inspect.signature(function),
        function.__annotations__,
        hints,
    )


def test_the_getters_and_functions_of_every_native_class_are_of_pysparks_functions():
    # The getter of a native property (`LinearSVCModel.coefficients`, `numFeatures` of
    # `JavaPredictionModel`, `accuracy` of a summary's `_ClassificationSummary`) and every function
    # of a native member (the methods, `__repr__`, `__str__`, a Java wrapper's `__del__`) has the
    # module, qualified name, name, docstring, signature and annotations of PySpark's function,
    # whose names `typing.get_type_hints` resolves as of PySpark's (`-> "LinearSVCModel"`).
    import inspect

    if native_module() is None:
        pytest.skip("of this client's native classes")
    compared = 0
    pairs = _native_and_pysparks_classes()
    assert {"LogisticRegression", "FMRegressor", "IsotonicRegression", "IsotonicRegressionModel"} <= {
        public.__name__ for public, _ in pairs
    }
    for public, pysparks in pairs:
        for name in dir(pysparks):
            theirs = inspect.getattr_static(pysparks, name)
            ours = inspect.getattr_static(public, name)
            if isinstance(theirs, property):
                assert isinstance(ours, property), (public, name)
                theirs, ours = theirs.fget, ours.fget
            elif isinstance(theirs, (classmethod, staticmethod)):
                assert type(ours) is type(theirs), (public, name)
                theirs, ours = theirs.__func__, ours.__func__
            elif not inspect.isfunction(theirs):
                continue
            assert inspect.isfunction(ours), (public, name, ours)
            if ours is not theirs:
                compared += 1
                assert _function_metadata(ours) == _function_metadata(theirs), (public, name)
    # The native members of every class and their getters, more than a thousand.
    assert compared > 1000


# The members that `dir()` lists of a native class and of its objects, where PySpark's has none:
# the state of a pickle of an earlier version of this client (`__setstate__`). The attributes that
# PySpark's constructor, fit or load sets of each object (`uid`, `_paramMap`, `_defaultParamMap`,
# `_params`, `_java_obj`), which an object of this client's fit, load or copy makes at their first
# read, are of the object, as PySpark's, not of its class. Of a class, also the objects that the
# native class holds of those constructors, native properties (`INSTANCE_ATTRIBUTES` of
# test_ml_api_offline.py).
_NATIVE_ONLY_MEMBERS = {"__setstate__"}


def _names(obj):
    """`dir(obj)`, but `__slotnames__`, the cache of `copyreg._slotnames` that a pickle of an
    object of a class sets of the class, PySpark's too."""
    return set(dir(obj)) - {"__slotnames__"}


def test_dir_lists_of_a_native_class_only_the_members_that_it_needs_more_than_pysparks():
    # `dir()` of a public class has PySpark's members and those of `_NATIVE_ONLY_MEMBERS` only:
    # no `__signature__` (PySpark's signature is of its `__new__`), no `__deepcopy__` of a summary,
    # no `_setParams` of a feature stage, and a `__del__` where PySpark's class has one (of a Java
    # wrapper), not of a Pipeline, a OneVsRest, a validator or their models.
    from test_ml_api_offline import INSTANCE_ATTRIBUTES

    if native_module() is None:
        pytest.skip("of this client's native classes")
    for public, pysparks in _native_and_pysparks_classes():
        extra = _names(public) - _names(pysparks)
        allowed = _NATIVE_ONLY_MEMBERS | INSTANCE_ATTRIBUTES.get(public.__name__, set())
        assert extra <= allowed, (public, sorted(extra - allowed))
        assert _names(pysparks) <= _names(public), public
        assert ("__del__" in dir(public)) == ("__del__" in dir(pysparks)), public


def test_dir_of_the_objects_of_the_native_classes_is_pysparks_and_the_native_members():
    # Of an estimator, a model of no server-side object, a summary of PySpark's constructor, a
    # Pipeline, a PipelineModel and a validator, against PySpark's objects of the vendored
    # `pyspark.ml` classes: the names of `_NATIVE_ONLY_MEMBERS` that each has, and no other.
    if native_module() is None:
        pytest.skip("of this client's native classes")

    import pyspark.ml.pipeline as pipeline
    import pyspark.ml.tuning as tuning
    from pyspark.ml._upstream import classification, feature

    of_params = {"__setstate__"}
    cases = [
        (_cls("classification", "LinearSVC")(), classification.LinearSVC(), of_params),
        (_cls("feature", "Tokenizer")(), feature.Tokenizer(), of_params),
        (
            _cls("classification", "LinearSVCModel")(),
            classification.LinearSVCModel(),
            of_params,
        ),
        (
            _cls("classification", "LinearSVCSummary")("id.summary"),
            classification.LinearSVCSummary("id.summary"),
            set(),
        ),
        (_cls("pipeline", "Pipeline")(stages=[]), pipeline.Pipeline(stages=[]), of_params),
        (
            _cls("pipeline", "PipelineModel")([]),
            pipeline.PipelineModel([]),
            of_params,
        ),
        (_cls("tuning", "CrossValidator")(), tuning.CrossValidator(), of_params),
    ]
    for ours, pysparks, extra in cases:
        assert _names(ours) - _names(pysparks) == extra, type(ours)
        assert _names(pysparks) <= _names(ours), type(ours)


def test_the_native_members_bind_a_call_as_pysparks_functions():
    # Python binds a call of a native member as it binds PySpark's function, of its parameters (of
    # the wrapper of a decorator: `try_remote_intercept`'s `JavaParams.clear` takes any positional
    # arguments, and does nothing over Spark Connect), and raises its messages, of its qualified
    # name: before the native member runs, which a model of no server-side object fails.
    from pyspark.ml.linalg import Vectors

    lr = _cls("classification", "LogisticRegression")()
    model = _cls("classification", "LogisticRegressionModel")()
    value = Vectors.dense([1.0])
    assert lr.clear() is None and lr.clear(lr.maxIter, 1) is None
    cases = [
        (lambda: model.predict(value, 1), "JavaPredictionModel.predict() takes 2 positional arguments but 3 were given"),
        (lambda: model.predict(), "JavaPredictionModel.predict() missing 1 required positional argument: 'value'"),
        (lambda: model.predictRaw(value=value, x=1), _unexpected("_JavaClassificationModel.predictRaw", "x")),
        (lambda: model.evaluate(1, 2), "LogisticRegressionModel.evaluate() takes 2 positional arguments but 3 were given"),
        (lambda: model._transform(), "JavaTransformer._transform() missing 1 required positional argument: 'dataset'"),
        (lambda: lr.write(1), "JavaMLWritable.write() takes 1 positional argument but 2 were given"),
        (lambda: lr._fit(1, 2), "JavaEstimator._fit() takes 2 positional arguments but 3 were given"),
        (lambda: lr.clear(param=lr.maxIter), _unexpected("JavaParams.clear", "param")),
    ]
    with pytest.raises(AssertionError):
        model.predict(value)
    # The methods of a summary, of no params to sync, bind as PySpark's too: a relation method of
    # `try_remote_attribute_relation` of any arguments, which then asserts an active session.
    summary = _cls("classification", "LogisticRegressionSummary")()
    with pytest.raises(AssertionError):
        _cls("regression", "GeneralizedLinearRegressionSummary")().residuals(1, 2, x=3)
    cases += [
        (lambda: summary.fMeasureByLabel(1, 2), "_ClassificationSummary.fMeasureByLabel() takes from 1 to 2 positional arguments but 3 were given"),
        (lambda: summary.weightedFMeasure(y=1), _unexpected("_ClassificationSummary.weightedFMeasure", "y")),
    ]
    if sys.version_info < (3, 10):
        return
    for call, message in cases:
        with pytest.raises(TypeError) as error:
            call()
        assert str(error.value) == message


def test_the_class_and_static_methods_are_pysparks_functions():
    # A class method (`read`, of the wrapper of `try_remote_read`, `from_labels`) and a static
    # method (`loadDefaultStopWords`) of a public class are of PySpark's kind, docstring,
    # signature, module and qualified name, and Python binds a call of one as it binds PySpark's
    # function (a class method of its `cls` too). `read` gives the reader of the class of the
    # call, a subclass's. PrefixSpan's `clear` is `JavaParams.clear`, which takes any positional
    # arguments and does nothing over Spark Connect.
    import inspect

    import pyspark.ml.pipeline as pipeline_reference

    LR = _cls("classification", "LogisticRegression")
    Pipeline = _cls("pipeline", "Pipeline")
    Indexer = _cls("feature", "StringIndexerModel")
    Vectorizer = _cls("feature", "CountVectorizerModel")
    Remover = _cls("feature", "StopWordsRemover")
    # The public class inherits the original PySpark definition under its canonical module name.
    indexer_reference = Indexer.__bases__[-1] if native_module() is not None else Indexer
    vectorizer_reference = Vectorizer.__bases__[-1] if native_module() is not None else Vectorizer
    remover_reference = Remover.__bases__[-1] if native_module() is not None else Remover
    import pyspark.ml.classification as classification_reference

    for public, pysparks, name, qualname in [
        (LR, classification_reference.LogisticRegression, "read", "JavaMLReadable.read"),
        (Pipeline, pipeline_reference.Pipeline, "read", "Pipeline.read"),
        (Indexer, indexer_reference, "from_labels", "StringIndexerModel.from_labels"),
        (
            Indexer,
            indexer_reference,
            "from_arrays_of_labels",
            "StringIndexerModel.from_arrays_of_labels",
        ),
        (Vectorizer, vectorizer_reference, "from_vocabulary", "CountVectorizerModel.from_vocabulary"),
        (Remover, remover_reference, "loadDefaultStopWords", "StopWordsRemover.loadDefaultStopWords"),
    ]:
        ours, theirs = inspect.getattr_static(public, name), inspect.getattr_static(pysparks, name)
        assert type(ours) is type(theirs), name
        assert ours.__func__.__qualname__ == qualname, name
        assert ours.__func__.__module__ == theirs.__func__.__module__, name
        assert ours.__func__.__doc__ == theirs.__func__.__doc__, name
        assert inspect.signature(getattr(public, name)) == inspect.signature(getattr(pysparks, name)), name
    Sub = type("Sub", (LR,), {})
    assert type(Sub.read()).__name__ == type(LR.read()).__name__ == "RemoteMLReader"
    prefix_span = _cls("fpm", "PrefixSpan")()
    assert prefix_span.clear() is None and prefix_span.clear(1, 2) is None
    assert prefix_span.clear(prefix_span.minSupport) is None
    cases = [
        (lambda: LR.read(1), "JavaMLReadable.read() takes 1 positional argument but 2 were given"),
        (lambda: Pipeline.read(x=1), _unexpected("Pipeline.read", "x")),
        (
            lambda: Indexer.from_labels(1, 2, 3, 4, 5),
            "StringIndexerModel.from_labels() takes from 3 to 5 positional arguments but 6 were given",
        ),
        (lambda: Vectorizer.from_vocabulary(vocab=1), _unexpected("CountVectorizerModel.from_vocabulary", "vocab")),
        (
            lambda: Remover.loadDefaultStopWords(),
            "StopWordsRemover.loadDefaultStopWords() missing 1 required positional argument: 'language'",
        ),
    ]
    if sys.version_info < (3, 10):
        return
    for call, message in cases:
        with pytest.raises(TypeError) as error:
            call()
        assert str(error.value) == message


def test_a_writer_and_a_reader_are_pysparks_plain_objects_of_their_attributes():
    # PySpark's RemoteMLWriter and RemoteMLReader (ml/connect/readwrite.py:31-39, 202-206) are
    # plain classes of the attributes of their `__init__`, which PySpark's own `session`,
    # `overwrite` and `option` of `BaseReadWrite` and `MLWriter` (ml/util.py:534, 570-603) set, of
    # any value. Their `save` and `load` are functions of PySpark's names, docstrings and
    # signatures, which bind a call as PySpark's do, before the save or the load runs.
    import inspect

    import pyspark.ml.connect.readwrite as reference

    LR = _cls("classification", "LogisticRegression")
    Pipeline = _cls("pipeline", "Pipeline")
    lr = LR(maxIter=2)
    for obj in (lr, _cls("classification", "LogisticRegressionModel")(), Pipeline(stages=[])):
        assert list(vars(obj.write()).items()) == [
            ("_sparkSession", None),
            ("shouldOverwrite", False),
            ("optionMap", {}),
            ("_instance", obj),
        ]
    for cls in (LR, Pipeline):
        assert list(vars(cls.read()).items()) == [("_sparkSession", None), ("_clazz", cls)]
    Writer, Reader = type(lr.write()), type(LR.read())
    assert issubclass(Writer, reference.RemoteMLWriter) and issubclass(Reader, reference.RemoteMLReader)
    for cls, pysparks, name, qualname in [
        (Writer, reference.RemoteMLWriter, "save", "RemoteMLWriter.save"),
        (Writer, reference.RemoteMLWriter, "overwrite", "MLWriter.overwrite"),
        (Writer, reference.RemoteMLWriter, "option", "MLWriter.option"),
        (Writer, reference.RemoteMLWriter, "session", "BaseReadWrite.session"),
        (Reader, reference.RemoteMLReader, "load", "RemoteMLReader.load"),
        (Reader, reference.RemoteMLReader, "session", "BaseReadWrite.session"),
    ]:
        member, theirs = getattr(cls, name), getattr(pysparks, name)
        assert inspect.isfunction(member) and member.__qualname__ == qualname, name
        assert member.__module__ == theirs.__module__ and member.__doc__ == theirs.__doc__, name
        assert inspect.signature(member) == inspect.signature(theirs), name
    for cls, pysparks in [(Writer, reference.RemoteMLWriter), (Reader, reference.RemoteMLReader)]:
        assert cls.__doc__ is None and inspect.getdoc(cls) == inspect.getdoc(pysparks)
        assert inspect.signature(cls) == inspect.signature(pysparks)
        assert type(inspect.getattr_static(cls, "sparkSession")) is property
        assert not hasattr(cls, "__del__") and not hasattr(cls, "_java_obj")
    writer, reader = lr.write(), LR.read()
    assert writer.overwrite() is writer and writer.option(key="Key", value=1) is writer
    assert writer.session(sparkSession=None) is writer
    assert (writer.shouldOverwrite, writer.optionMap) == (True, {"key": "1"})
    writer.shouldOverwrite, writer.optionMap, writer._instance = 0, None, None
    assert (writer.shouldOverwrite, writer.optionMap, writer._instance) == (0, None, None)
    reader._clazz = int
    assert reader._clazz is int and reader.session(sparkSession=1)._sparkSession == 1
    assert list(vars(Writer(instance=lr)).items()) == list(vars(lr.write()).items())
    assert vars(Reader(LR)) == vars(LR.read())
    cases = [
        (lambda: Writer(), "RemoteMLWriter.__init__() missing 1 required positional argument: 'instance'"),
        (lambda: Reader(LR, 1), "RemoteMLReader.__init__() takes 2 positional arguments but 3 were given"),
        (lambda: writer.save(), "RemoteMLWriter.save() missing 1 required positional argument: 'path'"),
        (lambda: writer.save("p", 1), "RemoteMLWriter.save() takes 2 positional arguments but 3 were given"),
        (lambda: writer.overwrite(1), "MLWriter.overwrite() takes 1 positional argument but 2 were given"),
        (lambda: writer.option("k"), "MLWriter.option() missing 1 required positional argument: 'value'"),
        (lambda: writer.session(spark=1), _unexpected("BaseReadWrite.session", "spark")),
        (lambda: reader.load("p", 1), "RemoteMLReader.load() takes 2 positional arguments but 3 were given"),
        (lambda: Reader.load(), "RemoteMLReader.load() missing 2 required positional arguments: 'self' and 'path'"),
    ]
    if sys.version_info < (3, 10):
        return
    for call, message in cases:
        with pytest.raises(TypeError) as error:
            call()
        assert str(error.value) == message


def test_the_members_of_a_summary_have_pysparks_docstrings_and_signatures():
    # As the native members of a class of params: a member of a summary is a property of a
    # property of PySpark's (`r2`, `predictions`), and a method of a method (`fMeasureByLabel`,
    # `residuals`), of PySpark's docstring and signature.
    import importlib
    import inspect

    if native_module() is None:
        pytest.skip("of this client's native classes")
    for module, names in _SUMMARY_MODULES.items():
        reference = importlib.import_module(f"pyspark.ml.{module}")
        for name in names:
            public, pysparks = _cls(module, name), getattr(reference, name)
            for member in [m for m in dir(pysparks) if not m.startswith("_")]:
                theirs = inspect.getattr_static(pysparks, member)
                if isinstance(theirs, property):
                    ours = inspect.getattr_static(public, member)
                    assert isinstance(ours, property), (name, member)
                    assert ours.__doc__ == theirs.__doc__, (name, member)
                else:
                    ours = getattr(public, member)
                    assert ours.__doc__ == theirs.__doc__, (name, member)
                    assert inspect.signature(ours) == inspect.signature(theirs), (name, member)
                    # Of the class of PySpark's that defines the method, and its module.
                    assert ours.__qualname__ == theirs.__qualname__, (name, member)
                    assert ours.__module__ == theirs.__module__, (name, member)


def test_the_summaries_of_the_models_are_the_native_ones():
    # PySpark's `summary` of a model reads the `_summary` that its fit sets of its server-side
    # object (`super().summary` of LinearSVCModel's own): the native model fetches its own.
    if native_module() is None:
        pytest.skip("of this client's native classes")
    from pyspark.ml._upstream import classification as reference

    for name in ["LinearSVCModel", "MultilayerPerceptronClassificationModel", "FMClassificationModel"]:
        public = _cls("classification", name)
        assert public.summary is not getattr(reference, name).summary, name


_SUMMARY_MODULES = {
    "classification": [
        "BinaryLogisticRegressionSummary",
        "BinaryLogisticRegressionTrainingSummary",
        "BinaryRandomForestClassificationSummary",
        "BinaryRandomForestClassificationTrainingSummary",
        "FMClassificationSummary",
        "FMClassificationTrainingSummary",
        "LinearSVCSummary",
        "LinearSVCTrainingSummary",
        "LogisticRegressionSummary",
        "LogisticRegressionTrainingSummary",
        "MultilayerPerceptronClassificationSummary",
        "MultilayerPerceptronClassificationTrainingSummary",
        "RandomForestClassificationSummary",
        "RandomForestClassificationTrainingSummary",
    ],
    "regression": [
        "GeneralizedLinearRegressionSummary",
        "GeneralizedLinearRegressionTrainingSummary",
        "LinearRegressionSummary",
        "LinearRegressionTrainingSummary",
    ],
    "clustering": ["BisectingKMeansSummary", "GaussianMixtureSummary", "KMeansSummary"],
}


def test_the_summaries_are_subclasses_of_the_summaries_of_pysparks_bases_of_their_module():
    # Of PySpark's metaclass (`type`), and a subclass of the public class of each summary of the
    # module that PySpark's class is a subclass of, as a class of its MRO, not a virtual one: a
    # training summary of its summary, and the BinaryLogisticRegressionTrainingSummary of both the
    # BinaryLogisticRegressionSummary and the LogisticRegressionTrainingSummary.
    import importlib

    for module, names in _SUMMARY_MODULES.items():
        reference = importlib.import_module(f"pyspark.ml.{module}")
        for name in names:
            public, pysparks = _cls(module, name), getattr(reference, name)
            assert type(public) is type(pysparks) is type, name
            for base in pysparks.__mro__[1:]:
                if base.__module__ == reference.__name__ and base.__name__ in names:
                    assert _cls(module, base.__name__) in public.__mro__, (name, base.__name__)


class _PicklableSummary(_cls("clustering", "KMeansSummary")):
    """A subclass of a summary that `pickle` finds by its module and name, of the `java_obj` of its
    `super().__init__`."""

    def __init__(self):
        super().__init__("abc.summary")
        self.extra = 1


def test_a_summary_keeps_its_java_obj_and_copies_and_pickles_as_a_plain_object():
    # PySpark's `JavaWrapper.__init__` keeps the `java_obj` in the summary's attributes (of the
    # `super().__init__` of a subclass), which its members read. A summary of no server-side
    # object copies, copies deep and pickles, at every protocol, as a plain object: of its class
    # and of its attributes, shared by a shallow copy.
    import copy
    import pickle

    Summary = _cls("regression", "LinearRegressionSummary")
    assert vars(Summary(java_obj="x")) == {"_java_obj": "x"}
    for given in (None, "abc", "abc.summary"):
        summary = Summary(given)
        assert vars(summary) == {"_java_obj": given}
        summary.tag = [1]
        shallow, deep = copy.copy(summary), copy.deepcopy(summary)
        pickled = [
            pickle.loads(pickle.dumps(summary, protocol))
            for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
        ]
        for copied in [shallow, deep, *pickled]:
            assert type(copied) is Summary, given
            assert vars(copied) == {"_java_obj": given, "tag": [1]}, given
        assert shallow.tag is summary.tag and deep.tag is not summary.tag
    subclass = _PicklableSummary()
    assert vars(subclass) == {"_java_obj": "abc.summary", "extra": 1}
    for copied in (copy.deepcopy(subclass), pickle.loads(pickle.dumps(subclass))):
        assert type(copied) is _PicklableSummary and vars(copied) == vars(subclass)


def test_a_summary_constructs_as_pysparks_java_wrapper():
    # PySpark's `JavaWrapper.__init__(java_obj=None)`, and its errors of a call that does not bind;
    # of no active session, a member raises PySpark's AssertionError of `try_remote_call`.
    import re

    Summary = _cls("classification", "LinearSVCTrainingSummary")
    assert type(Summary()) is Summary and type(Summary(java_obj=None)) is Summary
    message = "JavaWrapper.__init__() takes from 1 to 2 positional arguments but 3 were given"
    with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
        Summary(None, 1)
    with pytest.raises(TypeError, match=re.escape(_unexpected("JavaWrapper.__init__", "x"))):
        Summary(x=1)
    with pytest.raises(AssertionError):
        Summary().accuracy
    with pytest.raises(AttributeError, match="^'LinearSVCTrainingSummary' object has no attribute 'foo'$"):
        Summary().foo


def test_object_setattr_and_delattr_of_a_subclass_set_its_attributes_as_pysparks():
    # PySpark's class has no `__setattr__` nor `__delattr__` of its own, so a subclass's hooks may
    # call `object.__setattr__` and `object.__delattr__` (CPython refuses them of a class whose
    # native base has its own), as may any code of the object's attributes.
    LR = _cls("classification", "LogisticRegression")

    class Hooked(LR):
        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)

        def __delattr__(self, name):
            object.__delattr__(self, name)

    hooked = Hooked(maxIter=3)
    assert hooked.getMaxIter() == 3 and hooked.uid.startswith("Hooked_")
    hooked.tag = "t"
    del hooked.tag
    assert not hasattr(hooked, "tag")
    plain = LR()
    object.__setattr__(plain, "tag", 1)
    object.__setattr__(plain, "uid", "LogisticRegression_abcdefabcdef")
    assert plain.tag == 1 and plain.uid == "LogisticRegression_abcdefabcdef"
    object.__delattr__(plain, "tag")
    assert not hasattr(plain, "tag")


def test_a_getter_that_raises_attribute_error_runs_once_as_pysparks():
    # Of no `__getattr__` of PySpark's class, a property whose getter raises `AttributeError` runs
    # once per read and raises its own error, and a missing attribute raises Python's message.
    LR = _cls("classification", "LogisticRegression")
    calls = []

    class Probed(LR):
        @property
        def probe(self):
            calls.append(1)
            raise AttributeError("the probe is not there")

    probed = Probed()
    with pytest.raises(AttributeError, match="^the probe is not there$"):
        probed.probe
    assert len(calls) == 1
    assert not hasattr(probed, "probe") and len(calls) == 2
    with pytest.raises(AttributeError, match="^'Probed' object has no attribute 'missing'$") as e:
        probed.missing
    if sys.version_info >= (3, 10):
        assert e.value.name == "missing" and e.value.obj is probed


def test_a_subclass_of_a_composite_model_of_its_own_init_constructs_as_pysparks():
    # `object.__new__` leaves the arguments to the subclass's own `__init__`, whose
    # `super().__init__(stages)` sets the objects of PySpark's `__init__` (`self.stages = stages`).
    PipelineModel = _cls("pipeline", "PipelineModel")
    CrossValidatorModel = _cls("tuning", "CrossValidatorModel")
    OneVsRestModel = _cls("classification", "OneVsRestModel")
    tokenizer = _cls("feature", "Tokenizer")()
    best = _cls("classification", "LinearSVCModel")()

    class Own(PipelineModel):
        def __init__(self, stages, extra=1):
            super().__init__(stages)
            self.extra = extra

    class OwnValidator(CrossValidatorModel):
        def __init__(self, bestModel, note="x", avgMetrics=None):
            super().__init__(bestModel, avgMetrics=avgMetrics)
            self.note = note

    class OwnOneVsRest(OneVsRestModel):
        def __init__(self, models, tag=0):
            super().__init__(models)
            self.tag = tag

    for own in (Own([tokenizer], extra=5), Own([tokenizer], 5)):
        assert own.extra == 5 and own.stages[0] is tokenizer and own.uid.startswith("Own_")
    assert Own([tokenizer]).extra == 1
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'stages'"):
        Own()
    validator = OwnValidator(best, note="y")
    assert validator.note == "y" and validator.bestModel is best
    assert validator.avgMetrics == [] and validator.subModels is None
    assert validator.stdMetrics == [] and validator.getNumFolds() == 3
    assert OwnValidator(best, avgMetrics=[1.0]).avgMetrics == [1.0]
    one_vs_rest = OwnOneVsRest([best], tag=3)
    assert one_vs_rest.tag == 3 and one_vs_rest.models[0] is best


class _OwnReduceModel(_cls("classification", "LinearSVCModel")):
    def __reduce__(self):
        return (_OwnReduceModel, ())


class _OwnStateModel(_cls("classification", "LinearSVCModel")):
    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_java_obj", None)
        return state


class _SlotsModel(_cls("classification", "LinearSVCModel")):
    __slots__ = ("tag",)


def test_a_subclass_of_a_model_of_a_reference_copies_and_pickles_of_its_own_reduce_and_slots(
    monkeypatch,
):
    # PySpark's model of a `RemoteModelRef` copies and pickles of `object.__reduce_ex__`: of a
    # subclass's own `__reduce__`, `__getstate__` or slots too, which run as of PySpark's, where
    # the model of the reference itself fails at the lock of its `_java_obj`. The `__del__` of a
    # copy of no `_java_obj`, and of the object that a failed deep copy made, raises the
    # AttributeError of its read, which Python reports as unraisable.
    import copy
    import gc
    import pickle

    from pyspark.ml.util import RemoteModelRef

    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: unraisable.append(type(u.exc_value)))
    reference = RemoteModelRef("reduced-model")
    for _ in range(6):
        reference.add_ref()
    reduced = _OwnReduceModel(reference)
    for copier in (copy.copy, copy.deepcopy, lambda obj: pickle.loads(pickle.dumps(obj))):
        copied = copier(reduced)
        assert type(copied) is _OwnReduceModel and copied._java_obj is None
    state = _OwnStateModel(reference)
    state._set(maxIter=7)
    for copier in (copy.copy, copy.deepcopy, lambda obj: pickle.loads(pickle.dumps(obj))):
        copied = copier(state)
        assert type(copied) is _OwnStateModel and not hasattr(copied, "_java_obj")
        assert copied.uid == state.uid and copied.getMaxIter() == 7
    slots = _SlotsModel(reference)
    slots.tag = "slot-value"
    copied = copy.copy(slots)
    assert type(copied) is _SlotsModel and copied.tag == "slot-value"
    assert copied._java_obj is reference
    for fails in (copy.deepcopy, pickle.dumps):
        with pytest.raises(TypeError, match="cannot pickle '_thread.lock' object"):
            fails(slots)
    del copied
    gc.collect()
    assert unraisable == [AttributeError] * 4


def test_a_deleted_java_obj_is_not_listed_nor_copied_as_pysparks(monkeypatch):
    # A deleted `_java_obj` of a model of a `RemoteModelRef`, as PySpark's attribute: not listed by
    # `dir()`, deleted in its copies and its pickles, and read of the `__del__` of each, which
    # Python reports as unraisable.
    import copy
    import gc
    import pickle

    from pyspark.ml.util import RemoteModelRef

    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: unraisable.append(type(u.exc_value)))
    model = _cls("classification", "LinearSVCModel")(RemoteModelRef("deleted-java-obj"))
    del model._java_obj
    assert not hasattr(model, "_java_obj") and "_java_obj" not in dir(model)
    copies = [copy.copy(model), pickle.loads(pickle.dumps(model))]
    assert [hasattr(c, "_java_obj") for c in copies] == [False, False]
    del model, copies
    gc.collect()
    assert unraisable == [AttributeError] * 3


def test_each_call_of_the_del_of_a_model_of_a_reference_releases_one_as_pysparks(monkeypatch):
    # PySpark's `__del__` releases a reference of the `RemoteModelRef` at each call, an explicit
    # one too: so one released too often raises the AssertionError of `release_ref` at the
    # collection, which Python reports as unraisable in it.
    import gc

    from pyspark.ml.util import RemoteModelRef

    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: unraisable.append(type(u.exc_value)))
    reference = RemoteModelRef("released-twice")
    reference.add_ref()
    model = _cls("classification", "LinearSVCModel")(reference)
    model.__del__()
    assert reference._ref_count == 1
    model.__del__()
    assert reference._ref_count == 0
    del model
    gc.collect()
    assert unraisable == [AssertionError] and reference._ref_count == 0
