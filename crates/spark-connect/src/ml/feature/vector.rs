// SPDX-License-Identifier: Apache-2.0
//! Vector assembly, slicing and mathematical transformations.
use super::*;

/// VectorAssembler Transformer: combines multiple columns into a single vector column.
#[derive(Debug, Clone)]
pub struct VectorAssembler {
    operator: MlOperator,
    params: Params,
}

impl VectorAssembler {
    pub fn new() -> Self {
        VectorAssembler {
            operator: MlOperator::new(
                "org.apache.spark.ml.feature.VectorAssembler",
                OperatorType::Transformer,
            ),
            params: Params::new(),
        }
    }
}

ml_params! {
    VectorAssembler {
        set_handle_invalid(value: &str) => "handleInvalid", set_param_string;
        handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
        set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) =>
            "inputCols", set_param_string_array;
        input_cols -> Vec<String> = |this| this.params.string_array("inputCols");
        set_output_col(value: &str) => "outputCol", set_param_string;
        output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    }
}

impl Default for VectorAssembler {
    fn default() -> Self {
        Self::new()
    }
}

impl Transformer for VectorAssembler {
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

    fn transform_impl(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<DataFrame> {
        let ml_relation = operator_transform(
            proto::ml_relation::transform::Operator::Transformer(self.operator.to_proto()),
            &self.params,
        )?;
        let mut relation = proto::Relation::default();
        relation.common = Some(proto::RelationCommon::default());
        relation.rel_type = Some(proto::relation::RelType::MlRelation(Box::new(ml_relation)));
        Ok(transform_of(df, relation, None))
    }
}

impl VectorAssembler {
    /// The writer of this `VectorAssembler`, as PySpark's `write()`, which saves it of the
    /// session that `MlWriter::session` gives it.
    pub fn write(&self) -> MlWriter {
        MlWriter::operator(&self.operator, &self.params)
    }

    /// Load a `VectorAssembler` saved to `path`, as PySpark's `VectorAssembler.load(path)`.
    pub fn load(session: &SparkSession, path: &str) -> MlResult<Self> {
        let jvm_class = "org.apache.spark.ml.feature.VectorAssembler";
        let (operator, params) =
            read_operator(session, jvm_class, OperatorType::Transformer, path)?;
        Ok(Self { operator, params })
    }
}

feature_transformer!(VectorSizeHint);
feature_params! { VectorSizeHint {
    set_handle_invalid(value: &str) => "handleInvalid", set_param_string; handle_invalid -> &str = |this| this.params.string_or("handleInvalid", "error");
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_size(value: i32) => "size", set_param_int32; size -> Option<i32> = |this| this.params.long_opt("size").map(|v| v as i32);
} }

feature_transformer!(VectorSlicer);
feature_params! { VectorSlicer {
    set_indices(value: impl IntoIterator<Item = i64>) => "indices", set_param_int_array; indices -> Option<Vec<i64>> = |this| this.params.array_opt("indices").map(|values| values.iter().filter_map(|v| match v.literal_type { Some(proto::expression::literal::LiteralType::Integer(v)) => Some(i64::from(v)), Some(proto::expression::literal::LiteralType::Long(v)) => Some(v), _ => None }).collect());
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_names(value: impl IntoIterator<Item = impl Into<String>>) => "names", set_param_string_array; names -> Vec<String> = |this| this.params.string_array("names");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

feature_transformer!(DCT);
feature_params! { DCT {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_inverse(value: bool) => "inverse", set_param_bool; inverse -> bool = |this| this.params.bool_or("inverse", false);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

feature_transformer!(ElementwiseProduct);
feature_params! { ElementwiseProduct {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_scaling_vec(value: impl Into<MlVector>) => "scalingVec", set_param_vector; scaling_vec -> Option<MlVector> = |this| MlVector::from_literal(this.params.literal("scalingVec")?);
} }

feature_transformer!(Interaction);
feature_params! { Interaction {
    set_input_cols(value: impl IntoIterator<Item = impl Into<String>>) => "inputCols", set_param_string_array; input_cols -> Vec<String> = |this| this.params.string_array("inputCols");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

feature_transformer!(PolynomialExpansion);
feature_params! { PolynomialExpansion {
    set_degree(value: i32) => "degree", set_param_int32; degree -> i32 = |this| this.params.int_or("degree", 2);
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_assembler_creation() {
        let assembler = VectorAssembler::new()
            .set_input_cols(vec!["col1", "col2", "col3"])
            .set_output_col("vector_col");

        assert_eq!(assembler.input_cols().len(), 3);
        assert_eq!(assembler.output_col(), "vector_col");
    }

    #[test]
    fn test_vector_assembler_operator_name() {
        let assembler = VectorAssembler::new();
        let op = assembler.operator();
        assert_eq!(op.name, "org.apache.spark.ml.feature.VectorAssembler");
        assert_eq!(op.op_type, OperatorType::Transformer);
    }
}
