# SPDX-License-Identifier: Apache-2.0
"""Standard frequent-pattern mining APIs, with operations delegated to Rust."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.ml._upstream.fpm import *  # noqa: F403


def _load_fpm():
    import sys
    from importlib.machinery import SourceFileLoader
    from pathlib import Path

    from pyspark import _pyspark
    from pyspark.ml._native_classes import publish

    # Load PySpark's definitions under their public module name for annotations and pickling.
    module = sys.modules[__name__]
    source = Path(__file__).with_name("_upstream") / "fpm.py"
    SourceFileLoader(__name__, str(source)).exec_module(module)
    names = ("FPGrowth", "FPGrowthModel", "PrefixSpan")
    native = {name: getattr(_pyspark, name) for name in names}
    publish(native, module, public_module=__name__, eager_params=names)
    vars(module).update(native)


_load_fpm()
del _load_fpm
