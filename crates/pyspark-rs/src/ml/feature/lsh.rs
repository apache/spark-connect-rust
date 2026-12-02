// SPDX-License-Identifier: Apache-2.0
//! Locality-sensitive hashing and neighbor queries.
use super::*;

feature_estimator!(PyBucketedRandomProjectionLSH, BucketedRandomProjectionLSH, PyBucketedRandomProjectionLSHModel, "BucketedRandomProjectionLSH", "org.apache.spark.ml.feature.BucketedRandomProjectionLSH", "{\"inputCol\": null, \"outputCol\": null, \"seed\": null, \"numHashTables\": 1, \"bucketLength\": null}",
[
        "bucketLength" => ("getBucketLength", get_bucket_length, param_bucket_length),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "numHashTables" => ("getNumHashTables", get_num_hash_tables, param_num_hash_tables),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "seed" => ("getSeed", get_seed, param_seed),
],
[("inputCol", Str), ("outputCol", Str), ("seed", Int), ("numHashTables", Int), ("bucketLength", Float)],
[
    (set_bucket_length, "setBucketLength", "bucketLength", Float),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_num_hash_tables, "setNumHashTables", "numHashTables", Int),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_seed, "setSeed", "seed", Int),
]);

native_model! {
    PyBucketedRandomProjectionLSHModel = "BucketedRandomProjectionLSHModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.BucketedRandomProjectionLSHModel";
    params: [
        "bucketLength" => ("getBucketLength", get_bucket_length, param_bucket_length),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "numHashTables" => ("getNumHashTables", get_num_hash_tables, param_num_hash_tables),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    ];
    setters: [
        "setInputCol" => (set_input_col, "inputCol"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];

    /// `approxNearestNeighbors`, as PySpark's: the server's `approxNearestNeighbors` of the positional arguments only, as PySpark's
    /// `try_remote_attribute_relation` sends them over Spark Connect, which drops keyword arguments.
    #[pyo3(name = "approxNearestNeighbors", signature = (*args, **_kwargs), text_signature = "($self, dataset, key, numNearestNeighbors, distCol='distCol')")]
    fn approx_nearest_neighbors(
        slf: &Bound<'_, Self>,
        args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<crate::dataframe::NewDataFrame> {
        let target = slf.try_borrow()?.core.target()?;
        let args: Vec<Bound<'_, PyAny>> = args.iter().collect();
        object::attribute_relation_py(&target, "approxNearestNeighbors", &args)
    }

    /// `approxSimilarityJoin`, as PySpark's: the server's `approxSimilarityJoin` of the positional arguments only, as PySpark's
    /// `try_remote_attribute_relation` sends them over Spark Connect, which drops keyword arguments.
    #[pyo3(name = "approxSimilarityJoin", signature = (*args, **_kwargs), text_signature = "($self, datasetA, datasetB, threshold, distCol='distCol')")]
    fn approx_similarity_join(
        slf: &Bound<'_, Self>,
        args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<crate::dataframe::NewDataFrame> {
        let target = slf.try_borrow()?.core.target()?;
        let args: Vec<Bound<'_, PyAny>> = args.iter().collect();
        object::attribute_relation_py(&target, "approxSimilarityJoin", &args)
    }
}

feature_estimator!(PyMinHashLSH, MinHashLSH, PyMinHashLSHModel, "MinHashLSH", "org.apache.spark.ml.feature.MinHashLSH", "{\"inputCol\": null, \"outputCol\": null, \"seed\": null, \"numHashTables\": 1}",
[
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "numHashTables" => ("getNumHashTables", get_num_hash_tables, param_num_hash_tables),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "seed" => ("getSeed", get_seed, param_seed),
],
[("inputCol", Str), ("outputCol", Str), ("seed", Int), ("numHashTables", Int)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_num_hash_tables, "setNumHashTables", "numHashTables", Int),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_seed, "setSeed", "seed", Int),
]);

native_model! {
    PyMinHashLSHModel = "MinHashLSHModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.MinHashLSHModel";
    params: [
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "numHashTables" => ("getNumHashTables", get_num_hash_tables, param_num_hash_tables),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    ];
    setters: [
        "setInputCol" => (set_input_col, "inputCol"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];

    /// `approxNearestNeighbors`, as PySpark's: the server's `approxNearestNeighbors` of the positional arguments only, as PySpark's
    /// `try_remote_attribute_relation` sends them over Spark Connect, which drops keyword arguments.
    #[pyo3(name = "approxNearestNeighbors", signature = (*args, **_kwargs), text_signature = "($self, dataset, key, numNearestNeighbors, distCol='distCol')")]
    fn approx_nearest_neighbors(
        slf: &Bound<'_, Self>,
        args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<crate::dataframe::NewDataFrame> {
        let target = slf.try_borrow()?.core.target()?;
        let args: Vec<Bound<'_, PyAny>> = args.iter().collect();
        object::attribute_relation_py(&target, "approxNearestNeighbors", &args)
    }

    /// `approxSimilarityJoin`, as PySpark's: the server's `approxSimilarityJoin` of the positional arguments only, as PySpark's
    /// `try_remote_attribute_relation` sends them over Spark Connect, which drops keyword arguments.
    #[pyo3(name = "approxSimilarityJoin", signature = (*args, **_kwargs), text_signature = "($self, datasetA, datasetB, threshold, distCol='distCol')")]
    fn approx_similarity_join(
        slf: &Bound<'_, Self>,
        args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<crate::dataframe::NewDataFrame> {
        let target = slf.try_borrow()?.core.target()?;
        let args: Vec<Bound<'_, PyAny>> = args.iter().collect();
        object::attribute_relation_py(&target, "approxSimilarityJoin", &args)
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyBucketedRandomProjectionLSH>(m)?;
    object::register_class::<PyBucketedRandomProjectionLSHModel>(m)?;
    object::register_class::<PyMinHashLSH>(m)?;
    object::register_class::<PyMinHashLSHModel>(m)?;
    Ok(())
}
