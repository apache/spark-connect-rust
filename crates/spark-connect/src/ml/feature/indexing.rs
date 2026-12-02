// SPDX-License-Identifier: Apache-2.0
//! String and vector category indices.
use super::*;

/// StringIndexer Estimator: converts string columns to numeric indices.
#[derive(Debug, Clone)]
pub struct StringIndexer {
    operator: MlOperator,
    params: Params,
}

impl StringIndexer {
    pub fn new() -> Self {
        StringIndexer {
            operator: MlOperator::new(
                "org.apache.spark.ml.feature.StringIndexer",
                OperatorType::Estimator,
            ),
            params: Params::new(),
        }
    }

    pub(super) fn model_from_info(
        &self,
        info: proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
    ) -> spark_connect_core::error::Result<StringIndexerModel> {
        let cached = CachedModel::from_info(&info, session, "StringIndexer")?;
        Ok(StringIndexerModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.feature.StringIndexerModel",
                info.uid.as_deref().unwrap_or(&self.operator.uid),
                OperatorType::Model,
            ),
            params: self.params.clone(),
            cached,
        })
    }
}

ml_params! {
    StringIndexer {
        set_handle_invalid(value: &str) => "handleInvalid", set_param_string;
        handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
        set_input_col(value: &str) => "inputCol", set_param_string;
        input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
        set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) =>
            "inputCols", set_param_string_array;
        input_cols -> Vec<String> = |this| this.params.string_array("inputCols");
        set_output_col(value: &str) => "outputCol", set_param_string;
        output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
        set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) =>
            "outputCols", set_param_string_array;
        output_cols -> Vec<String> = |this| this.params.string_array("outputCols");
        set_string_order_type(value: &str) => "stringOrderType", set_param_string;
        string_order_type -> &str =
            |this| this.params.string_or("stringOrderType", "frequencyDesc");
    }
}

impl Default for StringIndexer {
    fn default() -> Self {
        Self::new()
    }
}

impl Estimator for StringIndexer {
    fn operator(&self) -> &MlOperator {
        &self.operator
    }

    fn operator_mut(&mut self) -> &mut MlOperator {
        &mut self.operator
    }

    fn params(&self) -> &Params {
        &self.params
    }

    fn params_mut(&mut self) -> &mut Params {
        &mut self.params
    }

    fn fit_impl(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<Box<dyn Model>> {
        // The server fits the indexer and caches the model, as PySpark does.
        let info = fit_via_command(&self.operator, &self.params, df)?;
        Ok(Box::new(self.model_from_info(info, &df.session)?))
    }
}

/// StringIndexerModel: a StringIndexer fitted by Spark Connect and cached for its fitting
/// session. Its transform refers to the cached model, as a fitted PySpark model's does.
#[derive(Debug, Clone)]
pub struct StringIndexerModel {
    operator: MlOperator,
    params: Params,
    cached: CachedModel,
}

impl Transformer for StringIndexerModel {
    fn operator(&self) -> &MlOperator {
        &self.operator
    }

    fn operator_mut(&mut self) -> &mut MlOperator {
        &mut self.operator
    }

    fn params(&self) -> &Params {
        &self.params
    }

    fn params_mut(&mut self) -> &mut Params {
        &mut self.params
    }

    fn build_ml_relation(
        &self,
        input: &DataFrame,
    ) -> spark_connect_core::error::Result<proto::MlRelation> {
        self.cached.build_ml_relation(input, &self.params)
    }

    fn transform_impl(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<DataFrame> {
        self.cached.transform(df, &self.params)
    }
}

impl Model for StringIndexerModel {
    fn ml_ref(&self) -> Option<&MlRef> {
        Some(&self.cached)
    }

    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

ml_params! {
    StringIndexerModel {
        set_handle_invalid(value: &str) => "handleInvalid", set_param_string;
        handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
        set_input_col(value: &str) => "inputCol", set_param_string;
        input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
        set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) =>
            "inputCols", set_param_string_array;
        input_cols -> Option<Vec<String>> = |this| this.params.string_array_opt("inputCols");
        set_output_col(value: &str) => "outputCol", set_param_string;
        output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
        set_output_cols(value: impl IntoIterator<Item = impl Into<String>>) =>
            "outputCols", set_param_string_array;
        output_cols -> Option<Vec<String>> = |this| this.params.string_array_opt("outputCols");
        string_order_type -> &str =
            |this| this.params.string_or("stringOrderType", "frequencyDesc") => "stringOrderType";
    }
}

impl StringIndexerModel {
    /// Create the server model for a Python or Rust caller's UID and array of labels.
    pub fn create_from_labels(
        session: &SparkSession,
        uid: &str,
        labels: proto::expression::Literal,
    ) -> MlResult<MlRef> {
        create_feature_model(session, "stringIndexerModelFromLabels", uid, labels)
    }

    /// Create the server model from a typed array of label arrays, one per input column.
    pub fn create_from_arrays_of_labels(
        session: &SparkSession,
        uid: &str,
        labels: proto::expression::Literal,
    ) -> MlResult<MlRef> {
        create_feature_model(session, "stringIndexerModelFromLabelsArray", uid, labels)
    }

    /// The labels of a model of one column, as `StringIndexerModel.labels`. The server rejects it
    /// of a model of several columns, whose labels are [`Self::labels_array`]. PySpark deprecates
    /// `labels` since 3.1.0: it will be removed in future versions, in favor of `labelsArray`
    /// (`labels_array`).
    pub fn labels(&self) -> MlResult<Vec<String>> {
        strings_of("labels", model_value(&self.cached, "labels")?)
    }

    /// The labels of each column, as `StringIndexerModel.labelsArray`.
    pub fn labels_array(&self) -> MlResult<Vec<Vec<String>>> {
        array_of("labelsArray", model_value(&self.cached, "labelsArray")?)?
            .into_iter()
            .map(|labels| strings_of("labelsArray", labels))
            .collect()
    }

    /// A model of the labels `labels`, which indexes `input_col`, as
    /// `StringIndexerModel.from_labels`: the server builds it (the ML helper's
    /// `stringIndexerModelFromLabels`, of the uid of the new model and the labels typed as an array
    /// of strings), and the model sets `outputCol` and `handleInvalid` when they are given.
    pub fn from_labels(
        session: &SparkSession,
        labels: impl IntoIterator<Item = impl Into<String>>,
        input_col: &str,
        output_col: Option<&str>,
        handle_invalid: Option<&str>,
    ) -> MlResult<Self> {
        let labels: Vec<String> = labels.into_iter().map(Into::into).collect();
        let operator = MlOperator::new(
            "org.apache.spark.ml.feature.StringIndexerModel",
            OperatorType::Model,
        );
        let cached = Self::create_from_labels(
            session,
            &operator.uid,
            string_array(&labels).to_typed_literal(&array_type(string_type()))?,
        )?;
        let mut params = Params::new().set_param_string("inputCol", input_col);
        if let Some(output_col) = output_col {
            params = params.set_param_string("outputCol", output_col);
        }
        if let Some(handle_invalid) = handle_invalid {
            params = params.set_param_string("handleInvalid", handle_invalid);
        }
        Ok(Self {
            operator,
            params,
            cached,
        })
    }

    /// A model of the labels of each column of `array_of_labels`, which indexes `input_cols`, as
    /// `StringIndexerModel.from_arrays_of_labels`: the server builds it (the ML helper's
    /// `stringIndexerModelFromLabelsArray`, of the arrays typed as an array of arrays of strings),
    /// and the model sets `outputCols` and `handleInvalid` when they are given.
    pub fn from_arrays_of_labels(
        session: &SparkSession,
        array_of_labels: impl IntoIterator<Item = impl IntoIterator<Item = impl Into<String>>>,
        input_cols: impl IntoIterator<Item = impl Into<String>>,
        output_cols: Option<Vec<String>>,
        handle_invalid: Option<&str>,
    ) -> MlResult<Self> {
        let arrays = MlValue::Array(
            array_of_labels
                .into_iter()
                .map(|labels| {
                    let labels: Vec<String> = labels.into_iter().map(Into::into).collect();
                    string_array(&labels)
                })
                .collect(),
        );
        let operator = MlOperator::new(
            "org.apache.spark.ml.feature.StringIndexerModel",
            OperatorType::Model,
        );
        let cached = Self::create_from_arrays_of_labels(
            session,
            &operator.uid,
            arrays.to_typed_literal(&array_type(array_type(string_type())))?,
        )?;
        let mut params = Params::new().set_param_string_array("inputCols", input_cols);
        if let Some(output_cols) = output_cols {
            params = params.set_param_string_array("outputCols", output_cols);
        }
        if let Some(handle_invalid) = handle_invalid {
            params = params.set_param_string("handleInvalid", handle_invalid);
        }
        Ok(Self {
            operator,
            params,
            cached,
        })
    }
}

typed_feature_estimator!(StringIndexer, StringIndexerModel);

feature_transformer!(IndexToString);
feature_params! { IndexToString {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_labels(value: impl IntoIterator<Item = impl Into<String>>) => "labels", set_param_string_array; labels -> Vec<String> = |this| this.params.string_array("labels");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

feature_estimator!(
    VectorIndexer,
    VectorIndexerModel,
    "VectorIndexerModel",
    ["handleInvalid", "inputCol", "maxCategories", "outputCol"]
);
feature_params! { VectorIndexer {
    set_handle_invalid(value: &str) => "handleInvalid", set_param_string; handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_max_categories(value: i32) => "maxCategories", set_param_int32; max_categories -> i32 = |this| this.params.int_or("maxCategories", 20);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }
feature_params! { VectorIndexerModel {
    handle_invalid -> &str =
        |this| this.params.string_or("handleInvalid", "error") => "handleInvalid";
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    max_categories -> i32 = |this| this.params.int_or("maxCategories", 20) => "maxCategories";
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

impl VectorIndexerModel {
    /// The length of the vectors that the model transforms, as `VectorIndexerModel.numFeatures`.
    pub fn num_features(&self) -> MlResult<i32> {
        int_of("numFeatures", &model_value(&self.cached, "numFeatures")?)
    }

    /// The category index of each value of each categorical feature, as
    /// `VectorIndexerModel.categoryMaps`, which collects the rows of the model's `categoryMapsDF`
    /// (featureIndex, originalValue, categoryIndex): of each feature index, its original values
    /// and their category indices, ordered by the value. A feature that it has none of is
    /// continuous.
    pub fn category_maps(&self) -> MlResult<std::collections::BTreeMap<i32, Vec<(f64, i32)>>> {
        let rows = model_relation(&self.cached, "categoryMapsDF", Vec::new())?.collect()?;
        let mut maps: std::collections::BTreeMap<i32, Vec<(f64, i32)>> = Default::default();
        for row in rows {
            let field = |index: usize| row.get(index);
            // PySpark's `int` of each index is a Python int of any size: one out of the range of
            // an `i32` is an error, rather than truncated.
            let int = |index: usize| {
                field(index)
                    .and_then(|v| v.as_i64())
                    .and_then(|v| i32::try_from(v).ok())
            };
            let (Some(feature), Some(value), Some(category)) =
                (int(0), field(1).and_then(|v| v.as_f64()), int(2))
            else {
                return Err(SparkError::connect_msg(
                    "categoryMapsDF: the server returned a row that is not (int, double, int)",
                ));
            };
            maps.entry(feature).or_default().push((value, category));
        }
        for values in maps.values_mut() {
            values.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        Ok(maps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_string_indexer_creation() {
        let indexer = StringIndexer::new()
            .set_input_col("category")
            .set_output_col("category_index");

        assert_eq!(indexer.input_col(), Some("category"));
        assert_eq!(indexer.output_col(), "category_index");
    }

    #[test]
    fn test_string_indexer_operator_name() {
        let indexer = StringIndexer::new();
        let op = indexer.operator();
        assert_eq!(op.name, "org.apache.spark.ml.feature.StringIndexer");
        assert_eq!(op.op_type, OperatorType::Estimator);
    }
}
