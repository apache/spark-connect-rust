// SPDX-License-Identifier: Apache-2.0
//! Tokenization, n-grams and stop words.
use super::*;

feature_transformer!(Tokenizer);
feature_params! { Tokenizer {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

feature_transformer!(RegexTokenizer);
feature_params! { RegexTokenizer {
    set_gaps(value: bool) => "gaps", set_param_bool; gaps -> bool = |this| this.params.bool_or("gaps", true);
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_min_token_length(value: i32) => "minTokenLength", set_param_int32; min_token_length -> i32 = |this| this.params.int_or("minTokenLength", 1);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_pattern(value: &str) => "pattern", set_param_string; pattern -> &str = |this| this.params.string_or("pattern", "\\s+");
    set_to_lowercase(value: bool) => "toLowercase", set_param_bool; to_lowercase -> bool = |this| this.params.bool_or("toLowercase", true);
} }

feature_transformer!(NGram);
feature_params! { NGram {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_n(value: i32) => "n", set_param_int32; n -> i32 = |this| this.params.int_or("n", 2);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

feature_transformer!(StopWordsRemover);
feature_params! { StopWordsRemover {
    set_case_sensitive(value: bool) => "caseSensitive", set_param_bool; case_sensitive -> bool = |this| this.params.bool_or("caseSensitive", false);
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) => "inputCols", set_param_string_array; input_cols -> Vec<String> = |this| this.params.string_array("inputCols");
    set_locale(value: &str) => "locale", set_param_string; locale -> Option<&str> = |this| this.params.string_opt("locale");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) => "outputCols", set_param_string_array; output_cols -> Vec<String> = |this| this.params.string_array("outputCols");
    set_stop_words(value: impl IntoIterator<Item = impl Into<String>>) => "stopWords", set_param_string_array; stop_words -> Vec<String> = |this| this.params.string_array("stopWords");
} }
impl StopWordsRemover {
    /// The server locale that Spark uses by default for case-insensitive stop-word removal.
    pub fn default_locale(session: &SparkSession) -> spark_connect_core::error::Result<String> {
        fetch(
            &MlTarget::helper(session),
            "stopWordsRemoverGetDefaultOrUS",
            vec![],
        )?
        .into_string()
    }

    /// The default stop words of `language` that the server keeps, as PySpark's
    /// `StopWordsRemover.loadDefaultStopWords` reads them of Spark Connect's ML helper. The server
    /// rejects a language that it has none of.
    pub fn load_default_stop_words(
        session: &SparkSession,
        language: &str,
    ) -> spark_connect_core::error::Result<Vec<String>> {
        let language = proto::expression::Literal {
            literal_type: Some(proto::expression::literal::LiteralType::String(
                language.into(),
            )),
            ..Default::default()
        };
        Self::load_default_stop_words_literal(session, language)
    }

    /// Call the same helper with a Spark SQL literal, as PySpark can supply a typed argument.
    pub fn load_default_stop_words_literal(
        session: &SparkSession,
        language: proto::expression::Literal,
    ) -> spark_connect_core::error::Result<Vec<String>> {
        ml_string_array(ml_helper_attribute(
            session,
            "stopWordsRemoverLoadDefaultStopWords",
            vec![language],
        )?)
    }
}
