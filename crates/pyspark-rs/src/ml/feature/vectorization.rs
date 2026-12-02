// SPDX-License-Identifier: Apache-2.0
//! Feature hashing, vocabulary and term weighting.
use super::*;

feature_estimator!(PyCountVectorizer, CountVectorizer, PyCountVectorizerModel, "CountVectorizer", "org.apache.spark.ml.feature.CountVectorizer", "{\"minTF\": 1.0, \"minDF\": 1.0, \"maxDF\": 9223372036854775807, \"vocabSize\": 262144, \"binary\": false, \"inputCol\": null, \"outputCol\": null}",
[
        "binary" => ("getBinary", get_binary, param_binary),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "maxDF" => ("getMaxDF", get_max_df, param_max_df),
        "minDF" => ("getMinDF", get_min_df, param_min_df),
        "minTF" => ("getMinTF", get_min_tf, param_min_tf),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "vocabSize" => ("getVocabSize", get_vocab_size, param_vocab_size),
],
[("minTF", Float), ("minDF", Float), ("maxDF", Float), ("vocabSize", Int), ("binary", Bool), ("inputCol", Str), ("outputCol", Str)],
[
    (set_binary, "setBinary", "binary", Bool),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_max_df, "setMaxDF", "maxDF", Float),
    (set_min_df, "setMinDF", "minDF", Float),
    (set_min_tf, "setMinTF", "minTF", Float),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_vocab_size, "setVocabSize", "vocabSize", Int),
]);

native_model! {
    PyCountVectorizerModel = "CountVectorizerModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.CountVectorizerModel";
    params: [
        "binary" => ("getBinary", get_binary, param_binary),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "maxDF" => ("getMaxDF", get_max_df, param_max_df),
        "minDF" => ("getMinDF", get_min_df, param_min_df),
        "minTF" => ("getMinTF", get_min_tf, param_min_tf),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "vocabSize" => ("getVocabSize", get_vocab_size, param_vocab_size),
    ];
    setters: [
        "setBinary" => (set_binary, "binary"),
        "setInputCol" => (set_input_col, "inputCol"),
        "setMinTF" => (set_min_tf, "minTF"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
        "vocabulary" => (vocabulary, "vocabulary"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];

    /// `CountVectorizerModel.from_vocabulary`, as PySpark's `from_vocabulary`: the model that the
    /// server builds of `vocabulary`, which transforms `inputCol`, with `outputCol`, `minTF` and
    /// `binary` when they are given. In PySpark's order: an empty vocabulary raises PySpark's
    /// ValueError (of `len`); the model of `CountVectorizerModel()` gets the object that the server
    /// builds of its uid and of `list(vocabulary)` through the Rust client; then its setters set the
    /// params, of their TypeErrors, and `vocabSize` the size of the vocabulary.
    #[classmethod]
    #[pyo3(signature = (vocabulary, inputCol, outputCol=None, minTF=None, binary=None))]
    fn from_vocabulary<'py>(
        cls: &Bound<'py, PyType>,
        vocabulary: &Bound<'py, PyAny>,
        inputCol: &Bound<'py, PyAny>,
        outputCol: Option<&Bound<'py, PyAny>>,
        minTF: Option<&Bound<'py, PyAny>>,
        binary: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = cls.py();
        if vocabulary.len()? == 0 {
            return Err(PyValueError::new_err("Vocabulary list cannot be empty"));
        }
        let model = PyCountVectorizerModel::of_constructor(py, |uid| {
            let vocabulary = listed(vocabulary)?;
            let session = helper_session(py)?;
            let literal = params_api::param_literal(&vocabulary)?;
            crate::interrupt::interruptible_without_parts(py, &session, || {
                spark_connect::ml::CountVectorizerModel::create_from_vocabulary(&session, uid, literal)
            })
        })?;
        let model = set_given(
            model.into_any(),
            &[
                ("setInputCol", Some(inputCol)),
                ("setOutputCol", outputCol),
                ("setMinTF", minTF),
                ("setBinary", binary),
            ],
        )?;
        let size = PyDict::new(py);
        size.set_item("vocabSize", vocabulary.len()?)?;
        model.call_method("_set", (), Some(&size))?;
        Ok(model)
    }
}

feature_transformer!(PyHashingTF,
HashingTF,
"HashingTF",
"org.apache.spark.ml.feature.HashingTF",
"{\"numFeatures\": 262144, \"binary\": false, \"inputCol\": null, \"outputCol\": null}",
[
    "binary" => ("getBinary", get_binary, param_binary),
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "numFeatures" => ("getNumFeatures", get_num_features, param_num_features),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[
    ("numFeatures", Int),
    ("binary", Bool),
    ("inputCol", Str),
    ("outputCol", Str)
],
[
    (set_binary, "setBinary", "binary", Bool),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_num_features, "setNumFeatures", "numFeatures", Int),
    (set_output_col, "setOutputCol", "outputCol", Str),
], {
    /// PySpark's `HashingTF.indexOf`, which begins with `JavaWrapper._transfer_params_to_java`,
    /// whose import of `pyspark.core.context` fails over Spark Connect, as the official one's
    /// does (there is no JVM to index the term with).
    #[pyo3(name = "indexOf", signature = (term), text_signature = "($self, term)")]
    #[allow(non_snake_case, unused_variables)]
    fn index_of(slf: &Bound<'_, Self>, term: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.py().import("pyspark.core.context")?;
        Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "HashingTF.indexOf needs the JVM of PySpark's classic API",
        ))
    }
});

feature_estimator!(PyIDF, IDF, PyIDFModel, "IDF", "org.apache.spark.ml.feature.IDF", "{\"minDocFreq\": 0, \"inputCol\": null, \"outputCol\": null}",
[
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "minDocFreq" => ("getMinDocFreq", get_min_doc_freq, param_min_doc_freq),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("minDocFreq", Int), ("inputCol", Str), ("outputCol", Str)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_min_doc_freq, "setMinDocFreq", "minDocFreq", Int),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

native_model! {
    PyIDFModel = "IDFModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.IDFModel";
    params: [
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "minDocFreq" => ("getMinDocFreq", get_min_doc_freq, param_min_doc_freq),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    ];
    setters: [
        "setInputCol" => (set_input_col, "inputCol"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
        "docFreq" => (doc_freq, "docFreq"),
        "idf" => (idf, "idf"),
        "numDocs" => (num_docs, "numDocs"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];
}

feature_transformer!(PyFeatureHasher,
FeatureHasher,
"FeatureHasher",
"org.apache.spark.ml.feature.FeatureHasher",
"{\"numFeatures\": 262144, \"inputCols\": null, \"outputCol\": null, \"categoricalCols\": null}",
[
    "categoricalCols" => ("getCategoricalCols", get_categorical_cols, param_categorical_cols),
    "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
    "numFeatures" => ("getNumFeatures", get_num_features, param_num_features),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("numFeatures", Int), ("inputCols", StrList), ("outputCol", Str), ("categoricalCols", StrList)],
[
    (set_categorical_cols, "setCategoricalCols", "categoricalCols", StrList),
    (set_input_cols, "setInputCols", "inputCols", StrList),
    (set_num_features, "setNumFeatures", "numFeatures", Int),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyCountVectorizer>(m)?;
    object::register_class::<PyCountVectorizerModel>(m)?;
    object::register_class::<PyHashingTF>(m)?;
    object::register_class::<PyIDF>(m)?;
    object::register_class::<PyIDFModel>(m)?;
    object::register_class::<PyFeatureHasher>(m)?;
    Ok(())
}
