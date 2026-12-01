# SPDX-License-Identifier: Apache-2.0
"""Standard clustering APIs backed by Rust."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.ml._upstream.clustering import *  # noqa: F403
    from pyspark.ml._upstream.clustering import ClusteringSummary as ClusteringSummary


def _load_clustering():
    import sys
    from importlib.machinery import SourceFileLoader
    from pathlib import Path
    from types import SimpleNamespace

    from pyspark import _pyspark
    from pyspark.ml._native_classes import publish

    # Keep upstream globals, annotations, and subclass hooks under the public module name.
    module = sys.modules[__name__]
    source = Path(__file__).with_name("_upstream") / "clustering.py"
    SourceFileLoader(__name__, str(source)).exec_module(module)
    reference = SimpleNamespace(**vars(module))
    # Keep the original warning location and the public module's warning registry for computeCost.
    module._upstream_bisecting_kmeans_compute_cost = reference.BisectingKMeansModel.computeCost
    names = (
        "KMeans", "KMeansModel", "KMeansSummary",
        "BisectingKMeans", "BisectingKMeansModel", "BisectingKMeansSummary",
        "GaussianMixture", "GaussianMixtureModel", "GaussianMixtureSummary",
        "LDA", "LDAModel", "LocalLDAModel", "DistributedLDAModel",
        "PowerIterationClustering",
    )
    native = {name: getattr(_pyspark, name) for name in names}
    publish(
        native, reference, public_module=__name__,
        eager_params=(
            "KMeans", "KMeansModel", "BisectingKMeans", "BisectingKMeansModel",
            "GaussianMixture", "GaussianMixtureModel",
            "LDA", "LDAModel", "LocalLDAModel", "DistributedLDAModel",
            "PowerIterationClustering",
        ),
    )
    vars(module).update(native)


_load_clustering()
del _load_clustering
