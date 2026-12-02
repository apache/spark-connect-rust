# SPDX-License-Identifier: Apache-2.0
"""Standard tuning APIs, with both validators delegated to Rust."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.ml._upstream.tuning import *  # noqa: F403
    from pyspark.ml._upstream.tuning import (
        CrossValidatorModelReader as CrossValidatorModelReader,
    )
    from pyspark.ml._upstream.tuning import (
        CrossValidatorModelWriter as CrossValidatorModelWriter,
    )
    from pyspark.ml._upstream.tuning import (
        CrossValidatorReader as CrossValidatorReader,
    )
    from pyspark.ml._upstream.tuning import (
        CrossValidatorWriter as CrossValidatorWriter,
    )
    from pyspark.ml._upstream.tuning import (
        TrainValidationSplitModelReader as TrainValidationSplitModelReader,
    )
    from pyspark.ml._upstream.tuning import (
        TrainValidationSplitModelWriter as TrainValidationSplitModelWriter,
    )
    from pyspark.ml._upstream.tuning import (
        TrainValidationSplitReader as TrainValidationSplitReader,
    )
    from pyspark.ml._upstream.tuning import (
        TrainValidationSplitWriter as TrainValidationSplitWriter,
    )
    from pyspark.ml._upstream.tuning import (
        _ValidatorParams as _ValidatorParams,
    )


def _load_tuning():
    import sys
    from importlib.machinery import SourceFileLoader
    from pathlib import Path

    from pyspark import _pyspark
    from pyspark.ml._native_classes import publish

    # Load PySpark's definitions under their public module name for annotations and pickling.
    module = sys.modules[__name__]
    source = Path(__file__).with_name("_upstream") / "tuning.py"
    SourceFileLoader(__name__, str(source)).exec_module(module)
    names = (
        "CrossValidator", "CrossValidatorModel", "TrainValidationSplit", "TrainValidationSplitModel",
    )
    native = {name: getattr(_pyspark, name) for name in names}
    publish(native, module, public_module=__name__, eager_params=names)
    vars(module).update(native)


_load_tuning()
del _load_tuning
