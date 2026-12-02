// SPDX-License-Identifier: Apache-2.0
//! Word embeddings and synonym queries.
use super::*;

feature_estimator!(
    Word2Vec,
    Word2VecModel,
    "Word2VecModel",
    [
        "inputCol",
        "maxIter",
        "maxSentenceLength",
        "minCount",
        "numPartitions",
        "outputCol",
        "seed",
        "stepSize",
        "vectorSize",
        "windowSize"
    ]
);
feature_params! { Word2Vec {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_max_iter(value: i32) => "maxIter", set_param_int32; max_iter -> i32 = |this| this.params.int_or("maxIter", 1);
    set_max_sentence_length(value: i32) => "maxSentenceLength", set_param_int32; max_sentence_length -> i32 = |this| this.params.int_or("maxSentenceLength", 1000);
    set_min_count(value: i32) => "minCount", set_param_int32; min_count -> i32 = |this| this.params.int_or("minCount", 5);
    set_num_partitions(value: i32) => "numPartitions", set_param_int32; num_partitions -> i32 = |this| this.params.int_or("numPartitions", 1);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_seed(value: i64) => "seed", set_param_int_narrow; seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash("org.apache.spark.ml.feature.Word2Vec"));
    set_step_size(value: f64) => "stepSize", set_param_double; step_size -> f64 = |this| this.params.double_or("stepSize", 0.025);
    set_vector_size(value: i32) => "vectorSize", set_param_int32; vector_size -> i32 = |this| this.params.int_or("vectorSize", 100);
    set_window_size(value: i32) => "windowSize", set_param_int32; window_size -> i32 = |this| this.params.int_or("windowSize", 5);
} }
feature_params! { Word2VecModel {
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    max_iter -> i32 = |this| this.params.int_or("maxIter", 1) => "maxIter";
    max_sentence_length -> i32 =
        |this| this.params.int_or("maxSentenceLength", 1000) => "maxSentenceLength";
    min_count -> i32 = |this| this.params.int_or("minCount", 5) => "minCount";
    num_partitions -> i32 = |this| this.params.int_or("numPartitions", 1) => "numPartitions";
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    // A fitted model has the defaults of its estimator (`copyValues`): the seed of the JVM class
    // name of Word2Vec.
    seed -> i64 =
        |this| this.params.long_opt(
            "seed").unwrap_or(java_string_hash("org.apache.spark.ml.feature.Word2Vec")) => "seed";
    step_size -> f64 = |this| this.params.double_or("stepSize", 0.025) => "stepSize";
    vector_size -> i32 = |this| this.params.int_or("vectorSize", 100) => "vectorSize";
    window_size -> i32 = |this| this.params.int_or("windowSize", 5) => "windowSize";
} }

impl Word2VecModel {
    /// The vector of each word, as `Word2VecModel.getVectors`: a DataFrame of `word` and `vector`.
    pub fn get_vectors(&self) -> MlResult<DataFrame> {
        model_relation(&self.cached, "getVectors", Vec::new())
    }

    /// The `num` words closest to `word`, as `Word2VecModel.findSynonyms` of a word: a DataFrame
    /// of `word` and `similarity`. The server rejects a word out of the vocabulary.
    pub fn find_synonyms(&self, word: &str, num: i32) -> MlResult<DataFrame> {
        model_relation(
            &self.cached,
            "findSynonyms",
            vec![
                FetchArg::Value(MlValue::String(word.to_string())),
                FetchArg::Value(MlValue::Int(num)),
            ],
        )
    }

    /// The `num` words closest to `vector`, as `Word2VecModel.findSynonyms` of a vector.
    pub fn find_synonyms_of_vector(&self, vector: &MlVector, num: i32) -> MlResult<DataFrame> {
        model_relation(
            &self.cached,
            "findSynonyms",
            vec![
                FetchArg::Value(MlValue::Vector(vector.clone())),
                FetchArg::Value(MlValue::Int(num)),
            ],
        )
    }

    /// The words and similarities of [`Self::find_synonyms`], collected, as
    /// `Word2VecModel.findSynonymsArray` of a word.
    pub fn find_synonyms_array(&self, word: &str, num: i32) -> MlResult<Vec<(String, f64)>> {
        synonyms_of(self.find_synonyms(word, num)?)
    }

    /// The words and similarities of [`Self::find_synonyms_of_vector`], collected, as
    /// `Word2VecModel.findSynonymsArray` of a vector.
    pub fn find_synonyms_array_of_vector(
        &self,
        vector: &MlVector,
        num: i32,
    ) -> MlResult<Vec<(String, f64)>> {
        synonyms_of(self.find_synonyms_of_vector(vector, num)?)
    }
}

/// The rows of a DataFrame of `word` and `similarity`, as `findSynonymsArray` collects them.
fn synonyms_of(synonyms: DataFrame) -> MlResult<Vec<(String, f64)>> {
    synonyms
        .collect()?
        .into_iter()
        .map(|row| {
            match (
                row.get(0).and_then(|v| v.as_str()),
                row.get(1).and_then(|v| v.as_f64()),
            ) {
                (Some(word), Some(similarity)) => Ok((word.to_string(), similarity)),
                _ => Err(SparkError::connect_msg(
                    "findSynonyms: the server returned a row that is not (string, double)",
                )),
            }
        })
        .collect()
}
