"""Native clustering algorithms backed by Spark Connect's JVM ML API."""

from pyspark._pyspark import (
    LDA,
    DistributedLDAModel,
    GaussianMixture,
    GaussianMixtureModel,
    GaussianMixtureSummary,
    LDAModel,
    LocalLDAModel,
    PowerIterationClustering,
)

# Share the standard clustering classes and upstream summary base across both import paths.
from pyspark.ml.clustering import (
    BisectingKMeans,
    BisectingKMeansModel,
    BisectingKMeansSummary,
    ClusteringSummary,  # noqa: F401
    KMeans,
    KMeansModel,
    KMeansSummary,
)

__all__ = [
    "BisectingKMeans",
    "BisectingKMeansModel",
    "BisectingKMeansSummary",
    "KMeans",
    "KMeansModel",
    "KMeansSummary",
    "GaussianMixture",
    "GaussianMixtureModel",
    "GaussianMixtureSummary",
    "LDA",
    "LDAModel",
    "LocalLDAModel",
    "DistributedLDAModel",
    "PowerIterationClustering",
]

# The public classes of the native classes (see pyspark.ml._native_classes).
from pyspark.ml._native_classes import publish as _publish  # noqa: E402

_publish(globals(), "pyspark.ml.clustering")
