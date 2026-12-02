// SPDX-License-Identifier: Apache-2.0
//! Tokenization, n-grams and stop words.
use super::*;

feature_transformer!(PyTokenizer,
Tokenizer,
"Tokenizer",
"org.apache.spark.ml.feature.Tokenizer",
"{\"inputCol\": null, \"outputCol\": null}",
[
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("inputCol", Str), ("outputCol", Str)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

feature_transformer!(PyRegexTokenizer,
RegexTokenizer,
"RegexTokenizer",
"org.apache.spark.ml.feature.RegexTokenizer",
"{\"minTokenLength\": 1, \"gaps\": true, \"pattern\": \"\\\\s+\", \"inputCol\": null, \"outputCol\": null, \"toLowercase\": true}",
[
    "gaps" => ("getGaps", get_gaps, param_gaps),
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "minTokenLength" => ("getMinTokenLength", get_min_token_length, param_min_token_length),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    "pattern" => ("getPattern", get_pattern, param_pattern),
    "toLowercase" => ("getToLowercase", get_to_lowercase, param_to_lowercase),
],
[("minTokenLength", Int), ("gaps", Identity), ("pattern", Str), ("inputCol", Str), ("outputCol", Str), ("toLowercase", Bool)],
[
    (set_gaps, "setGaps", "gaps", Identity),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_min_token_length, "setMinTokenLength", "minTokenLength", Int),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_pattern, "setPattern", "pattern", Str),
    (set_to_lowercase, "setToLowercase", "toLowercase", Bool),
]);

feature_transformer!(PyNGram,
NGram,
"NGram",
"org.apache.spark.ml.feature.NGram",
"{\"n\": 2, \"inputCol\": null, \"outputCol\": null}",
[
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "n" => ("getN", get_n, param_n),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("n", Int), ("inputCol", Str), ("outputCol", Str)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_n, "setN", "n", Int),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

feature_transformer!(PyStopWordsRemover,
StopWordsRemover,
"StopWordsRemover",
"org.apache.spark.ml.feature.StopWordsRemover",
"{\"inputCol\": null, \"outputCol\": null, \"stopWords\": null, \"caseSensitive\": false, \"locale\": null, \"inputCols\": null, \"outputCols\": null}",
[
    "caseSensitive" => ("getCaseSensitive", get_case_sensitive, param_case_sensitive),
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
    "locale" => ("getLocale", get_locale, param_locale),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
    "stopWords" => ("getStopWords", get_stop_words, param_stop_words),
],
[("inputCol", Str), ("outputCol", Str), ("stopWords", StrList), ("caseSensitive", Bool), ("locale", Str), ("inputCols", StrList), ("outputCols", StrList)],
[
    (set_case_sensitive, "setCaseSensitive", "caseSensitive", Bool),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_input_cols, "setInputCols", "inputCols", StrList),
    (set_locale, "setLocale", "locale", Str),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_output_cols, "setOutputCols", "outputCols", StrList),
    (set_stop_words, "setStopWords", "stopWords", StrList),
],
{
    /// PySpark's `StopWordsRemover.loadDefaultStopWords`: the server's default stop words of
    /// `language`, a call of Spark Connect's ML helper on the active session (as
    /// `invoke_helper_attr`), which raises PySpark's bare AssertionError without one. The
    /// language is sent as the literal of its value, which the server checks, as PySpark's
    /// `serialize` sends an argument.
    #[staticmethod]
    #[pyo3(name = "loadDefaultStopWords")]
    fn load_default_stop_words(
        py: Python<'_>,
        language: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<String>> {
        let session = object::session_of(py, None)?;
        // A `(value, DataType)` pair is the literal of its type, as `serialize` sends it.
        let literal = if let Some(literal) = crate::functions::typed_pair_literal(language)? {
            literal.to_literal_proto()
        } else {
            let column = crate::functions::to_value_column(language)?;
            let spark_connect::expression::ExpressionNode::Literal(literal) =
                column.expression().node()
            else {
                return Err(crate::column::raise_pyspark(
                    py,
                    "PySparkTypeError",
                    "UNSUPPORTED_DATA_TYPE",
                    &[("data_type", &language.get_type().name()?.to_string())],
                ));
            };
            literal.to_literal_proto()
        };
        // A fetch of the ML helper, of a literal.
        crate::interrupt::interruptible_without_parts(py, &session, || {
            core::StopWordsRemover::load_default_stop_words_literal(&session, literal)
        })
    }
});

#[pyfunction(name = "_ml_stop_words_default_locale")]
fn stop_words_default_locale(py: Python<'_>) -> PyResult<String> {
    let session = object::session_of(py, None)?;
    crate::interrupt::interruptible_without_parts(py, &session, || {
        core::StopWordsRemover::default_locale(&session)
    })
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stop_words_default_locale, m)?)?;
    object::register_class::<PyTokenizer>(m)?;
    object::register_class::<PyRegexTokenizer>(m)?;
    object::register_class::<PyNGram>(m)?;
    object::register_class::<PyStopWordsRemover>(m)?;
    Ok(())
}
