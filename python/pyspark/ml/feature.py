# SPDX-License-Identifier: Apache-2.0
"""Standard feature transformers and estimators for Spark ML."""

from typing import TYPE_CHECKING, Any

from pyspark import _pyspark
from pyspark.ml.util import invoke_helper_attr as _upstream_helper

if TYPE_CHECKING:
    from pyspark.ml._upstream.feature import *  # noqa: F403


_NATIVE_FEATURES = (
    "Binarizer", "BucketedRandomProjectionLSH", "BucketedRandomProjectionLSHModel",
    "Bucketizer", "ChiSqSelector", "ChiSqSelectorModel",
    "CountVectorizer", "CountVectorizerModel", "DCT",
    "ElementwiseProduct", "FeatureHasher", "HashingTF", "IDF", "IDFModel",
    "Imputer", "ImputerModel", "IndexToString", "Interaction",
    "MaxAbsScaler", "MaxAbsScalerModel", "MinHashLSH", "MinHashLSHModel",
    "MinMaxScaler", "MinMaxScalerModel",
    "NGram", "Normalizer", "OneHotEncoder", "OneHotEncoderModel", "PCA", "PCAModel", "PolynomialExpansion",
    "QuantileDiscretizer", "RegexTokenizer", "RFormula", "RFormulaModel",
    "RobustScaler", "RobustScalerModel", "SQLTransformer", "StandardScaler", "StandardScalerModel",
    "StopWordsRemover", "StringIndexer", "StringIndexerModel", "TargetEncoder", "TargetEncoderModel", "Tokenizer",
    "UnivariateFeatureSelector", "UnivariateFeatureSelectorModel",
    "VarianceThresholdSelector", "VarianceThresholdSelectorModel",
    "VectorAssembler", "VectorIndexer", "VectorIndexerModel", "VectorSizeHint", "VectorSlicer",
    "Word2Vec", "Word2VecModel",
)


def _load_feature():
    import sys
    from importlib.machinery import SourceFileLoader
    from pathlib import Path

    from pyspark.ml._native_classes import publish

    module = sys.modules[__name__]
    source = Path(__file__).with_name("_upstream") / "feature.py"
    SourceFileLoader(__name__, str(source)).exec_module(module)
    native = {name: getattr(_pyspark, name) for name in _NATIVE_FEATURES}
    publish(native, module, public_module=__name__, eager_params=_NATIVE_FEATURES)
    vars(module).update(native)


_load_feature()
del _load_feature


def invoke_helper_attr(method: str, *args: Any) -> Any:
    # The upstream StopWordsRemover constructor fetches its locale before the default stop words.
    if method == "stopWordsRemoverGetDefaultOrUS" and not args:
        return _pyspark._ml_stop_words_default_locale()
    return _upstream_helper(method, *args)
