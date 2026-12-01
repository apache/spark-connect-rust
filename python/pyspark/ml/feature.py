# SPDX-License-Identifier: Apache-2.0
"""Standard feature transformers and estimators for Spark ML."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.ml._upstream.feature import *  # noqa: F403


_NATIVE_FEATURES = ("VectorAssembler", "VectorSizeHint", "VectorSlicer")


def _load_feature():
    import sys
    from importlib.machinery import SourceFileLoader
    from pathlib import Path

    from pyspark import _pyspark
    from pyspark.ml._native_classes import publish

    module = sys.modules[__name__]
    source = Path(__file__).with_name("_upstream") / "feature.py"
    SourceFileLoader(__name__, str(source)).exec_module(module)
    native = {name: getattr(_pyspark, name) for name in _NATIVE_FEATURES}
    publish(native, module, public_module=__name__, eager_params=_NATIVE_FEATURES)
    vars(module).update(native)


_load_feature()
del _load_feature
