// SPDX-License-Identifier: Apache-2.0
//! Word embeddings and synonym queries.
use super::*;

feature_estimator!(PyWord2Vec, Word2Vec, PyWord2VecModel, "Word2Vec", "org.apache.spark.ml.feature.Word2Vec", "{\"vectorSize\": 100, \"minCount\": 5, \"numPartitions\": 1, \"stepSize\": 0.025, \"maxIter\": 1, \"seed\": null, \"inputCol\": null, \"outputCol\": null, \"windowSize\": 5, \"maxSentenceLength\": 1000}",
[
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
        "maxSentenceLength" => (
            "getMaxSentenceLength",
            get_max_sentence_length,
            param_max_sentence_length
        ),
        "minCount" => ("getMinCount", get_min_count, param_min_count),
        "numPartitions" => ("getNumPartitions", get_num_partitions, param_num_partitions),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "seed" => ("getSeed", get_seed, param_seed),
        "stepSize" => ("getStepSize", get_step_size, param_step_size),
        "vectorSize" => ("getVectorSize", get_vector_size, param_vector_size),
        "windowSize" => ("getWindowSize", get_window_size, param_window_size),
],
[("vectorSize", Int), ("minCount", Int), ("numPartitions", Int), ("stepSize", Float), ("maxIter", Int), ("seed", Int), ("inputCol", Str), ("outputCol", Str), ("windowSize", Int), ("maxSentenceLength", Int)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_max_iter, "setMaxIter", "maxIter", Int),
    (set_max_sentence_length, "setMaxSentenceLength", "maxSentenceLength", Int),
    (set_min_count, "setMinCount", "minCount", Int),
    (set_num_partitions, "setNumPartitions", "numPartitions", Int),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_seed, "setSeed", "seed", Int),
    (set_step_size, "setStepSize", "stepSize", Float),
    (set_vector_size, "setVectorSize", "vectorSize", Int),
    (set_window_size, "setWindowSize", "windowSize", Int),
]);

native_model! {
    PyWord2VecModel = "Word2VecModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.Word2VecModel";
    params: [
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "maxIter" => ("getMaxIter", get_max_iter, param_max_iter),
        "maxSentenceLength" => (
            "getMaxSentenceLength",
            get_max_sentence_length,
            param_max_sentence_length
        ),
        "minCount" => ("getMinCount", get_min_count, param_min_count),
        "numPartitions" => ("getNumPartitions", get_num_partitions, param_num_partitions),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "seed" => ("getSeed", get_seed, param_seed),
        "stepSize" => ("getStepSize", get_step_size, param_step_size),
        "vectorSize" => ("getVectorSize", get_vector_size, param_vector_size),
        "windowSize" => ("getWindowSize", get_window_size, param_window_size),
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

    /// `findSynonyms`, as PySpark's: the server's `findSynonyms` of the positional arguments only, as PySpark's
    /// `try_remote_attribute_relation` sends them over Spark Connect, which drops keyword arguments.
    #[pyo3(name = "findSynonyms", signature = (*args, **_kwargs), text_signature = "($self, word, num)")]
    fn find_synonyms(
        slf: &Bound<'_, Self>,
        args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<crate::dataframe::NewDataFrame> {
        let target = slf.try_borrow()?.core.target()?;
        let args: Vec<Bound<'_, PyAny>> = args.iter().collect();
        object::attribute_relation_py(&target, "findSynonyms", &args)
    }

    /// `Word2VecModel.getVectors`: the DataFrame of each word and its vector, of the server's
    /// `getVectors` (an attribute relation) of the positional arguments only, as PySpark's
    /// `try_remote_attribute_relation` sends them over Spark Connect, which drops keyword
    /// arguments: a positional argument fails on the server when the result is analyzed.
    #[pyo3(name = "getVectors", signature = (*args, **_kwargs), text_signature = "($self)")]
    fn get_vectors(
        slf: &Bound<'_, Self>,
        args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<crate::dataframe::NewDataFrame> {
        let target = slf.try_borrow()?.core.target()?;
        let args: Vec<Bound<'_, PyAny>> = args.iter().collect();
        object::attribute_relation_py(&target, "getVectors", &args)
    }

    /// `Word2VecModel.findSynonymsArray`, as PySpark's: the words and similarities of
    /// `findSynonyms`, as `(str, float)` tuples.
    #[pyo3(name = "findSynonymsArray", signature = (word, num), text_signature = "($self, word, num)")]
    fn find_synonyms_array(
        slf: &Bound<'_, Self>,
        word: &Bound<'_, PyAny>,
        num: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<(String, f64)>> {
        let rows = slf
            .call_method1("findSynonyms", (word, num))?
            .call_method0("collect")?;
        rows.try_iter()?
            .map(|row| {
                let row = row?;
                Ok((
                    row.getattr("word")?.str()?.extract::<String>()?,
                    row.getattr("similarity")?.extract::<f64>()?,
                ))
            })
            .collect()
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyWord2Vec>(m)?;
    object::register_class::<PyWord2VecModel>(m)?;
    Ok(())
}
