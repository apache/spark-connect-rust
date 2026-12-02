// SPDX-License-Identifier: Apache-2.0
//! Feature hashing, vocabulary and term weighting.
use super::*;

feature_estimator!(
    CountVectorizer,
    CountVectorizerModel,
    "CountVectorizerModel",
    [
        "binary",
        "inputCol",
        "maxDF",
        "minDF",
        "minTF",
        "outputCol",
        "vocabSize"
    ]
);
feature_params! { CountVectorizer {
    set_binary(value: bool) => "binary", set_param_bool; binary -> bool = |this| this.params.bool_or("binary", false);
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_max_df(value: f64) => "maxDF", set_param_double; max_df -> f64 = |this| this.params.double_or("maxDF", 9.223372036854776e+18);
    set_min_df(value: f64) => "minDF", set_param_double; min_df -> f64 = |this| this.params.double_or("minDF", 1.0);
    set_min_tf(value: f64) => "minTF", set_param_double; min_tf -> f64 = |this| this.params.double_or("minTF", 1.0);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_vocab_size(value: i32) => "vocabSize", set_param_int32; vocab_size -> i32 = |this| this.params.int_or("vocabSize", 262144);
} }
feature_params! { CountVectorizerModel {
    set_binary(value: bool) => "binary", set_param_bool;
    binary -> bool = |this| this.params.bool_or("binary", false);
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    max_df -> f64 = |this| this.params.double_or("maxDF", 9.223372036854776e+18) => "maxDF";
    min_df -> f64 = |this| this.params.double_or("minDF", 1.0) => "minDF";
    set_min_tf(value: f64) => "minTF", set_param_double;
    min_tf -> f64 = |this| this.params.double_or("minTF", 1.0);
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    vocab_size -> i32 = |this| this.params.int_or("vocabSize", 262144) => "vocabSize";
} }

impl CountVectorizerModel {
    /// The vocabulary, as `CountVectorizerModel.vocabulary`.
    pub fn vocabulary(&self) -> MlResult<Vec<String>> {
        strings_of("vocabulary", model_value(&self.cached, "vocabulary")?)
    }

    /// A model of the vocabulary `vocabulary`, which transforms `input_col`, as
    /// `CountVectorizerModel.from_vocabulary`: the server builds it (the ML helper's
    /// `countVectorizerModelFromVocabulary`, of the uid of the new model), and the model sets
    /// `outputCol`, `minTF` and `binary` when they are given, and `vocabSize`, the size of the
    /// vocabulary. An empty vocabulary raises PySpark's builtin `ValueError`.
    pub fn from_vocabulary(
        session: &SparkSession,
        vocabulary: impl IntoIterator<Item = impl Into<String>>,
        input_col: &str,
        output_col: Option<&str>,
        min_tf: Option<f64>,
        binary: Option<bool>,
    ) -> MlResult<Self> {
        let vocabulary: Vec<String> = vocabulary.into_iter().map(Into::into).collect();
        if vocabulary.is_empty() {
            return Err(SparkError::builtin_value_msg(
                "Vocabulary list cannot be empty",
            ));
        }
        let operator = MlOperator::new(
            "org.apache.spark.ml.feature.CountVectorizerModel",
            OperatorType::Model,
        );
        let cached = Self::create_from_vocabulary(
            session,
            &operator.uid,
            string_array(&vocabulary).to_literal()?,
        )?;
        let mut params = Params::new().set_param_string("inputCol", input_col);
        if let Some(output_col) = output_col {
            params = params.set_param_string("outputCol", output_col);
        }
        if let Some(min_tf) = min_tf {
            params = params.set_param_double("minTF", min_tf);
        }
        if let Some(binary) = binary {
            params = params.set_param_bool("binary", binary);
        }
        params = params.set_param_int_narrow("vocabSize", vocabulary.len() as i64);
        Ok(Self {
            operator,
            params,
            cached,
        })
    }

    /// Create the server model for a caller-provided UID and Spark SQL vocabulary literal.
    pub fn create_from_vocabulary(
        session: &SparkSession,
        uid: &str,
        vocabulary: proto::expression::Literal,
    ) -> MlResult<MlRef> {
        create_feature_model(
            session,
            "countVectorizerModelFromVocabulary",
            uid,
            vocabulary,
        )
    }
}

feature_transformer!(HashingTF);
feature_params! { HashingTF {
    set_binary(value: bool) => "binary", set_param_bool; binary -> bool = |this| this.params.bool_or("binary", false);
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_num_features(value: i32) => "numFeatures", set_param_int32; num_features -> i32 = |this| this.params.int_or("numFeatures", 262144);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

feature_estimator!(
    IDF,
    IDFModel,
    "IDFModel",
    ["inputCol", "minDocFreq", "outputCol"]
);
feature_params! { IDF {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_min_doc_freq(value: i32) => "minDocFreq", set_param_int32; min_doc_freq -> i32 = |this| this.params.int_or("minDocFreq", 0);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }
feature_params! { IDFModel {
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    min_doc_freq -> i32 = |this| this.params.int_or("minDocFreq", 0) => "minDocFreq";
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

impl IDFModel {
    /// The inverse document frequencies, as `IDFModel.idf`.
    pub fn idf(&self) -> MlResult<MlVector> {
        vector_of("idf", model_value(&self.cached, "idf")?)
    }

    /// The document frequency of each term, as `IDFModel.docFreq`.
    pub fn doc_freq(&self) -> MlResult<Vec<i64>> {
        longs_of("docFreq", model_value(&self.cached, "docFreq")?)
    }

    /// The number of documents of the fit, as `IDFModel.numDocs`.
    pub fn num_docs(&self) -> MlResult<i64> {
        long_of("numDocs", &model_value(&self.cached, "numDocs")?)
    }
}

feature_transformer!(FeatureHasher);
feature_params! { FeatureHasher {
    set_categorical_cols(value: impl IntoIterator<Item = impl Into<String>>) => "categoricalCols", set_param_string_array; categorical_cols -> Vec<String> = |this| this.params.string_array("categoricalCols");
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) => "inputCols", set_param_string_array; input_cols -> Vec<String> = |this| this.params.string_array("inputCols");
    set_num_features(value: i32) => "numFeatures", set_param_int32; num_features -> i32 = |this| this.params.int_or("numFeatures", 262144);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }
