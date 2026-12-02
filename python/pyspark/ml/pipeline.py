# SPDX-License-Identifier: Apache-2.0
"""Standard pipeline APIs, with operations delegated to Rust."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.ml._upstream.pipeline import *  # noqa: F403


def _load_pipeline():
    import sys
    from importlib.machinery import SourceFileLoader
    from pathlib import Path

    from pyspark import _pyspark
    from pyspark.ml._native_classes import publish

    # Load PySpark's definitions under their public module name for annotations and pickling.
    module = sys.modules[__name__]
    source = Path(__file__).with_name("_upstream") / "pipeline.py"
    SourceFileLoader(__name__, str(source)).exec_module(module)
    names = ("Pipeline", "PipelineModel")
    native = {name: getattr(_pyspark, name) for name in names}
    publish(native, module, public_module=__name__, eager_params=names)
    vars(module).update(native)


_load_pipeline()
del _load_pipeline
