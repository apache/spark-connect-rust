// SPDX-License-Identifier: Apache-2.0
//! String and vector category indices.
use super::*;

/// Convert the label list with its explicit SQL type so empty arrays and null
/// elements serialize like PySpark's StringIndexerModel factory arguments.
fn indexer_labels(
    labels: &Bound<'_, PyAny>,
    depth: usize,
) -> PyResult<(
    spark_connect::SparkSession,
    spark_connect_proto::expression::Literal,
)> {
    use spark_connect::types::DataType;
    let session = helper_session(labels.py())?;
    let mut data_type = DataType::String {
        collation: "UTF8_BINARY".into(),
    };
    for _ in 0..depth {
        data_type = DataType::Array {
            element_type: Box::new(data_type),
            contains_null: true,
        };
    }
    let literal = crate::functions::typed_literal(labels, &data_type)?;
    Ok((session, literal.to_literal_proto()))
}

feature_estimator!(PyStringIndexer, StringIndexer, PyStringIndexerModel, "StringIndexer", "org.apache.spark.ml.feature.StringIndexer", "{\"inputCol\": null, \"outputCol\": null, \"inputCols\": null, \"outputCols\": null, \"handleInvalid\": \"error\", \"stringOrderType\": \"frequencyDesc\"}",
[
        "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
        "stringOrderType" => ("getStringOrderType", get_string_order_type, param_string_order_type),
],
[("inputCol", Str), ("outputCol", Str), ("inputCols", StrList), ("outputCols", StrList), ("handleInvalid", Str), ("stringOrderType", Str)],
[
    (set_handle_invalid, "setHandleInvalid", "handleInvalid", Str),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_input_cols, "setInputCols", "inputCols", StrList),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_output_cols, "setOutputCols", "outputCols", StrList),
    (set_string_order_type, "setStringOrderType", "stringOrderType", Str),
]);

native_model! {
    PyStringIndexerModel = "StringIndexerModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.StringIndexerModel";
    params: [
        "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
        "outputCols" => ("getOutputCols", get_output_cols, param_output_cols),
        "stringOrderType" => ("getStringOrderType", get_string_order_type, param_string_order_type),
    ];
    setters: [
        "setHandleInvalid" => (set_handle_invalid, "handleInvalid"),
        "setInputCol" => (set_input_col, "inputCol"),
        "setInputCols" => (set_input_cols, "inputCols"),
        "setOutputCol" => (set_output_col, "outputCol"),
        "setOutputCols" => (set_output_cols, "outputCols"),
    ];
    properties: [
        "labels" => (labels, "labels"),
        "labelsArray" => (labels_array, "labelsArray"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];

    /// `StringIndexerModel.from_labels`, as PySpark's: the model that the server builds of `labels`,
    /// which indexes `inputCol`, with `outputCol` and `handleInvalid` when given. In PySpark's
    /// order: the model of `StringIndexerModel()` gets the object that the server builds of its uid
    /// and of `(list(labels), ArrayType(StringType()))`, a literal of strings that asserts each of
    /// them; then its setters set the params, of their TypeErrors.
    #[classmethod]
    #[pyo3(signature = (labels, inputCol, outputCol=None, handleInvalid=None))]
    fn from_labels<'py>(
        cls: &Bound<'py, PyType>,
        labels: &Bound<'py, PyAny>,
        inputCol: &Bound<'py, PyAny>,
        outputCol: Option<&Bound<'py, PyAny>>,
        handleInvalid: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = cls.py();
        let model = PyStringIndexerModel::of_constructor(py, |uid| {
            let (session, labels) = indexer_labels(&listed(labels)?, 1)?;
            crate::interrupt::interruptible_without_parts(py, &session, || {
                spark_connect::ml::StringIndexerModel::create_from_labels(&session, uid, labels)
            })
        })?;
        set_given(
            model.into_any(),
            &[
                ("setInputCol", Some(inputCol)),
                ("setOutputCol", outputCol),
                ("setHandleInvalid", handleInvalid),
            ],
        )
    }

    /// `StringIndexerModel.from_arrays_of_labels`, as PySpark's: the model of the labels of each of
    /// `inputCols`, with `outputCols` and `handleInvalid` when given. In PySpark's order: the
    /// model of `StringIndexerModel()` gets the object that the server builds of its uid and of
    /// `([list(labels) for labels in arrayOfLabels], ArrayType(ArrayType(StringType())))`; then its
    /// setters set the params, of their TypeErrors.
    #[classmethod]
    #[pyo3(signature = (arrayOfLabels, inputCols, outputCols=None, handleInvalid=None))]
    fn from_arrays_of_labels<'py>(
        cls: &Bound<'py, PyType>,
        arrayOfLabels: &Bound<'py, PyAny>,
        inputCols: &Bound<'py, PyAny>,
        outputCols: Option<&Bound<'py, PyAny>>,
        handleInvalid: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = cls.py();
        let model = PyStringIndexerModel::of_constructor(py, |uid| {
            let arrays = arrayOfLabels
                .try_iter()?
                .map(|labels| listed(&labels?))
                .collect::<PyResult<Vec<_>>>()?;
            let (session, labels) = indexer_labels(PyList::new(py, arrays)?.as_any(), 2)?;
            crate::interrupt::interruptible_without_parts(py, &session, || {
                spark_connect::ml::StringIndexerModel::create_from_arrays_of_labels(&session, uid, labels)
            })
        })?;
        set_given(
            model.into_any(),
            &[
                ("setInputCols", Some(inputCols)),
                ("setOutputCols", outputCols),
                ("setHandleInvalid", handleInvalid),
            ],
        )
    }
}

feature_transformer!(PyIndexToString,
IndexToString,
"IndexToString",
"org.apache.spark.ml.feature.IndexToString",
"{\"inputCol\": null, \"outputCol\": null, \"labels\": null}",
[
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "labels" => ("getLabels", get_labels, param_labels),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("inputCol", Str), ("outputCol", Str), ("labels", StrList)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_labels, "setLabels", "labels", StrList),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

feature_estimator!(PyVectorIndexer, VectorIndexer, PyVectorIndexerModel, "VectorIndexer", "org.apache.spark.ml.feature.VectorIndexer", "{\"maxCategories\": 20, \"inputCol\": null, \"outputCol\": null, \"handleInvalid\": \"error\"}",
[
        "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "maxCategories" => ("getMaxCategories", get_max_categories, param_max_categories),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("maxCategories", Int), ("inputCol", Str), ("outputCol", Str), ("handleInvalid", Str)],
[
    (set_handle_invalid, "setHandleInvalid", "handleInvalid", Str),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_max_categories, "setMaxCategories", "maxCategories", Int),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

native_model! {
    PyVectorIndexerModel = "VectorIndexerModel" in "pyspark.ml.connect.feature",
        jvm: "org.apache.spark.ml.feature.VectorIndexerModel";
    params: [
        "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
        "inputCol" => ("getInputCol", get_input_col, param_input_col),
        "maxCategories" => ("getMaxCategories", get_max_categories, param_max_categories),
        "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    ];
    setters: [
        "setInputCol" => (set_input_col, "inputCol"),
        "setOutputCol" => (set_output_col, "outputCol"),
    ];
    properties: [
        "numFeatures" => (num_features, "numFeatures"),
    ];
    methods: [];
    relations: [
    ];
    relation_methods: [
    ];
    summary: None;
    cached: [];

    /// `VectorIndexerModel.categoryMaps`, as PySpark's: the rows of the model's `categoryMapsDF`
    /// (an attribute relation, which Spark Connect allows, unlike `categoryMaps`), of each feature
    /// index, a dict from each original value to its category index, in the order of the rows.
    #[getter]
    #[pyo3(name = "categoryMaps")]
    fn category_maps_of(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let target = slf.try_borrow()?.core.target()?;
        let df = object::attribute_relation_py(&target, "categoryMapsDF", &[])?;
        let rows = df.into_pyobject(py)?.call_method0("collect")?;
        let maps = PyDict::new(py);
        for row in rows.try_iter()? {
            let row = row?;
            let feature = row.getattr("featureIndex")?.extract::<i64>()?;
            let value = row.getattr("originalValue")?.extract::<f64>()?;
            let category = row.getattr("categoryIndex")?.extract::<i64>()?;
            let values = match maps.get_item(feature)? {
                Some(values) => values.cast_into::<PyDict>()?,
                None => {
                    let values = PyDict::new(py);
                    maps.set_item(feature, &values)?;
                    values
                }
            };
            values.set_item(value, category)?;
        }
        Ok(maps.into_any().unbind())
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyStringIndexer>(m)?;
    object::register_class::<PyStringIndexerModel>(m)?;
    object::register_class::<PyIndexToString>(m)?;
    object::register_class::<PyVectorIndexer>(m)?;
    object::register_class::<PyVectorIndexerModel>(m)?;
    Ok(())
}
