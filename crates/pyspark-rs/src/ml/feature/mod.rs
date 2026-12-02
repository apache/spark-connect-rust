// SPDX-License-Identifier: Apache-2.0
//! Native bindings for standard PySpark feature stages.
use super::*;
use spark_connect::ml as core;

#[macro_use]
mod macros;
mod discretization;
mod encoding;
mod imputer;
mod indexing;
mod lsh;
mod pca;
mod r_formula;
mod scaling;
mod selection;
mod sql_transformer;
mod text;
mod vector;
mod vectorization;
mod word2vec;

/// The transform of a feature stage, after the check of its `params` argument (see
/// [`check_params`]).
fn transform_native<T>(
    slf: &Bound<'_, T>,
    dataset: &Bound<'_, PyAny>,
    params: Option<&Bound<'_, PyAny>>,
) -> PyResult<crate::dataframe::NewDataFrame>
where
    T: Native + PyClass,
    T::Core: Transformer,
{
    check_params(params)?;
    let input = dataset_of(dataset, "transform")?;
    let mut transformer = snapshot(slf)?;
    params_api::apply_python_class(slf, transformer.operator_mut())?;
    // Of the plan of the input, which the transform is built over.
    let output = crate::gc::detach_of_values(slf.py(), input.held_parts(), || {
        transformer.transform(&input).map_err(Box::new)
    })
    .to_pyerr()?;
    Ok(PyDataFrame::new(output))
}

/// The active session of the Python of a class method that builds a model (PySpark's
/// `invoke_helper_attr` of a remote session), which raises the AssertionError of PySpark without
/// one.
fn helper_session(py: Python<'_>) -> PyResult<spark_connect::SparkSession> {
    let active = crate::session::active_session(py)
        .ok_or_else(|| pyo3::exceptions::PyAssertionError::new_err(()))?;
    let session = active.borrow(py).session.clone();
    Ok(session)
}

/// `list(value)`, as PySpark's class methods take the labels, the vocabulary and each array of
/// labels: of any iterable, of the TypeError of `list` of another value.
fn listed<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    value.py().get_type::<PyList>().call1((value,))
}

/// The model `model` of a class method of PySpark, of the setters that it calls after the server
/// built its object: each setter of `setters` of a value that is not None, as PySpark's
/// `model.setInputCol(inputCol)` and `if outputCol is not None: model.setOutputCol(outputCol)`,
/// whose `TypeConverters` raise their TypeError then.
fn set_given<'py>(
    model: Bound<'py, PyAny>,
    setters: &[(&str, Option<&Bound<'py, PyAny>>)],
) -> PyResult<Bound<'py, PyAny>> {
    for (setter, value) in setters {
        if let Some(value) = value {
            model.call_method1(*setter, (value,))?;
        }
    }
    Ok(model)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    discretization::register(m)?;
    encoding::register(m)?;
    imputer::register(m)?;
    indexing::register(m)?;
    lsh::register(m)?;
    pca::register(m)?;
    r_formula::register(m)?;
    scaling::register(m)?;
    selection::register(m)?;
    sql_transformer::register(m)?;
    text::register(m)?;
    vector::register(m)?;
    vectorization::register(m)?;
    word2vec::register(m)?;
    m.add(
        "_ml_feature_names",
        vec![
            "Binarizer",
            "BucketedRandomProjectionLSH",
            "Bucketizer",
            "ChiSqSelector",
            "CountVectorizer",
            "DCT",
            "ElementwiseProduct",
            "FeatureHasher",
            "HashingTF",
            "IDF",
            "Imputer",
            "IndexToString",
            "Interaction",
            "MaxAbsScaler",
            "MinHashLSH",
            "MinMaxScaler",
            "NGram",
            "Normalizer",
            "OneHotEncoder",
            "PCA",
            "PolynomialExpansion",
            "QuantileDiscretizer",
            "RobustScaler",
            "RegexTokenizer",
            "RFormula",
            "SQLTransformer",
            "StandardScaler",
            "StopWordsRemover",
            "StringIndexer",
            "TargetEncoder",
            "Tokenizer",
            "UnivariateFeatureSelector",
            "VarianceThresholdSelector",
            "VectorAssembler",
            "VectorIndexer",
            "VectorSizeHint",
            "VectorSlicer",
            "Word2Vec",
            "BucketedRandomProjectionLSHModel",
            "ChiSqSelectorModel",
            "CountVectorizerModel",
            "IDFModel",
            "ImputerModel",
            "MaxAbsScalerModel",
            "MinHashLSHModel",
            "MinMaxScalerModel",
            "OneHotEncoderModel",
            "PCAModel",
            "RobustScalerModel",
            "RFormulaModel",
            "StandardScalerModel",
            "StringIndexerModel",
            "TargetEncoderModel",
            "UnivariateFeatureSelectorModel",
            "VarianceThresholdSelectorModel",
            "VectorIndexerModel",
            "Word2VecModel",
        ],
    )?;
    Ok(())
}
