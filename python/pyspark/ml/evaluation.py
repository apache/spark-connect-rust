# SPDX-License-Identifier: Apache-2.0
"""Standard evaluation APIs, with operations delegated to Rust."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.ml._upstream.evaluation import *  # noqa: F403
    from pyspark.ml._upstream.evaluation import JavaEvaluator as JavaEvaluator


def _load_evaluation():
    import sys
    from importlib.machinery import SourceFileLoader
    from pathlib import Path

    from pyspark import _pyspark
    from pyspark.ml._native_classes import publish

    # Load PySpark's definitions under their public module name for annotations and pickling.
    module = sys.modules[__name__]
    source = Path(__file__).with_name("_upstream") / "evaluation.py"
    SourceFileLoader(__name__, str(source)).exec_module(module)
    names = (
        "BinaryClassificationEvaluator", "RegressionEvaluator", "MulticlassClassificationEvaluator",
        "MultilabelClassificationEvaluator", "ClusteringEvaluator", "RankingEvaluator",
    )
    native = {name: getattr(_pyspark, name) for name in names}
    publish(native, module, public_module=__name__, eager_params=names)
    vars(module).update(native)


_load_evaluation()
del _load_evaluation
