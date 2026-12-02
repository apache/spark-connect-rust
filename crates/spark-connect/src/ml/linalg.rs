// SPDX-License-Identifier: Apache-2.0
//! Dense and sparse ML vectors and matrices and their Spark Connect literals.

use crate::types::DataType;
use spark_connect_proto as proto;

/// A dense or sparse ML vector used as an estimator parameter.
#[derive(Debug, Clone, PartialEq)]
pub enum MlVector {
    Dense(Vec<f64>),
    Sparse {
        size: i32,
        indices: Vec<i32>,
        values: Vec<f64>,
    },
}

impl From<Vec<f64>> for MlVector {
    fn from(values: Vec<f64>) -> Self {
        Self::Dense(values)
    }
}

impl<const N: usize> From<[f64; N]> for MlVector {
    fn from(values: [f64; N]) -> Self {
        Self::Dense(values.into())
    }
}

impl MlVector {
    #[allow(deprecated)] // PySpark's ML serializer uses struct_type for vector UDTs.
    pub(super) fn to_literal(&self) -> proto::expression::Literal {
        use proto::expression::literal::{specialized_array::ValueType as A, LiteralType as L};
        let lit = |value| proto::expression::Literal {
            literal_type: Some(value),
            ..Default::default()
        };
        let null = || lit(L::Null(DataType::Null.to_proto()));
        let doubles = |values: Vec<f64>| {
            lit(L::SpecializedArray(
                proto::expression::literal::SpecializedArray {
                    value_type: Some(A::Doubles(proto::Doubles { values })),
                },
            ))
        };
        let elements = match self {
            Self::Dense(values) => vec![lit(L::Byte(1)), null(), null(), doubles(values.clone())],
            Self::Sparse {
                size,
                indices,
                values,
            } => vec![
                lit(L::Byte(0)),
                lit(L::Integer(*size)),
                lit(L::SpecializedArray(
                    proto::expression::literal::SpecializedArray {
                        value_type: Some(A::Ints(proto::Ints {
                            values: indices.clone(),
                        })),
                    },
                )),
                doubles(values.clone()),
            ],
        };
        lit(L::Struct(proto::expression::literal::Struct {
            struct_type: Some(proto::DataType {
                kind: Some(proto::data_type::Kind::Udt(Box::new(
                    proto::data_type::Udt {
                        r#type: "udt".into(),
                        jvm_class: Some("org.apache.spark.ml.linalg.VectorUDT".into()),
                        ..Default::default()
                    },
                ))),
            }),
            elements,
        }))
    }

    pub(super) fn from_literal(value: &proto::expression::literal::LiteralType) -> Option<Self> {
        use proto::expression::literal::{specialized_array::ValueType as A, LiteralType as L};
        let L::Struct(value) = value else {
            return None;
        };
        let fields = &value.elements;
        let L::SpecializedArray(array) = fields.get(3)?.literal_type.as_ref()? else {
            return None;
        };
        let A::Doubles(values) = array.value_type.as_ref()? else {
            return None;
        };
        match fields.first()?.literal_type.as_ref()? {
            L::Byte(1) => Some(Self::Dense(values.values.clone())),
            L::Byte(0) => {
                let L::Integer(size) = fields.get(1)?.literal_type.as_ref()? else {
                    return None;
                };
                let L::SpecializedArray(array) = fields.get(2)?.literal_type.as_ref()? else {
                    return None;
                };
                let A::Ints(indices) = array.value_type.as_ref()? else {
                    return None;
                };
                Some(Self::Sparse {
                    size: *size,
                    indices: indices.values.clone(),
                    values: values.values.clone(),
                })
            }
            _ => None,
        }
    }
}

/// A dense or sparse ML matrix used as an estimator parameter, such as the
/// `lowerBoundsOnCoefficients` of `LogisticRegression`. As Spark's `Matrix`, its values are in
/// column-major order, or in row-major order when it `is_transposed`; a sparse matrix is of the
/// compressed sparse column format (of rows, when it `is_transposed`).
#[derive(Debug, Clone, PartialEq)]
pub enum MlMatrix {
    Dense {
        num_rows: i32,
        num_cols: i32,
        values: Vec<f64>,
        is_transposed: bool,
    },
    Sparse {
        num_rows: i32,
        num_cols: i32,
        col_ptrs: Vec<i32>,
        row_indices: Vec<i32>,
        values: Vec<f64>,
        is_transposed: bool,
    },
}

impl MlMatrix {
    /// The literal of the matrix, as PySpark's ML serializer (`serialize_param` of
    /// `pyspark.ml.connect.serialize`) sends a `DenseMatrix` or a `SparseMatrix`: a struct of the
    /// MatrixUDT, of its type (1 dense, 0 sparse), its shape, its column pointers and row indices
    /// (nulls of a dense matrix), its values and whether it is transposed.
    #[allow(deprecated)] // PySpark's ML serializer uses struct_type for matrix UDTs.
    pub(super) fn to_literal(&self) -> proto::expression::Literal {
        use proto::expression::literal::{specialized_array::ValueType as A, LiteralType as L};
        let lit = |value| proto::expression::Literal {
            literal_type: Some(value),
            ..Default::default()
        };
        let null = || lit(L::Null(DataType::Null.to_proto()));
        let array = |value| {
            lit(L::SpecializedArray(
                proto::expression::literal::SpecializedArray {
                    value_type: Some(value),
                },
            ))
        };
        let ints = |values: &[i32]| {
            array(A::Ints(proto::Ints {
                values: values.to_vec(),
            }))
        };
        let doubles = |values: &[f64]| {
            array(A::Doubles(proto::Doubles {
                values: values.to_vec(),
            }))
        };
        let elements = match self {
            Self::Dense {
                num_rows,
                num_cols,
                values,
                is_transposed,
            } => vec![
                lit(L::Byte(1)),
                lit(L::Integer(*num_rows)),
                lit(L::Integer(*num_cols)),
                null(),
                null(),
                doubles(values),
                lit(L::Boolean(*is_transposed)),
            ],
            Self::Sparse {
                num_rows,
                num_cols,
                col_ptrs,
                row_indices,
                values,
                is_transposed,
            } => vec![
                lit(L::Byte(0)),
                lit(L::Integer(*num_rows)),
                lit(L::Integer(*num_cols)),
                ints(col_ptrs),
                ints(row_indices),
                doubles(values),
                lit(L::Boolean(*is_transposed)),
            ],
        };
        lit(L::Struct(proto::expression::literal::Struct {
            struct_type: Some(proto::DataType {
                kind: Some(proto::data_type::Kind::Udt(Box::new(
                    proto::data_type::Udt {
                        r#type: "udt".into(),
                        jvm_class: Some("org.apache.spark.ml.linalg.MatrixUDT".into()),
                        ..Default::default()
                    },
                ))),
            }),
            elements,
        }))
    }
}

impl MlMatrix {
    /// The matrix of the struct of its UDT, as `deserialize_param` reads a `MatrixUDT`: its type
    /// (0 sparse, 1 dense), its shape, its column pointers and row indices (of a sparse matrix),
    /// its values and whether it is transposed.
    pub(crate) fn from_literal(value: &proto::expression::literal::LiteralType) -> Option<Self> {
        use proto::expression::literal::{specialized_array::ValueType as A, LiteralType as L};
        let L::Struct(value) = value else {
            return None;
        };
        let fields = &value.elements;
        let int = |i: usize| match fields.get(i)?.literal_type.as_ref()? {
            L::Integer(v) => Some(*v),
            _ => None,
        };
        let ints = |i: usize| match fields.get(i)?.literal_type.as_ref()? {
            L::SpecializedArray(array) => match array.value_type.as_ref()? {
                A::Ints(values) => Some(values.values.clone()),
                _ => None,
            },
            _ => None,
        };
        let values = match fields.get(5)?.literal_type.as_ref()? {
            L::SpecializedArray(array) => match array.value_type.as_ref()? {
                A::Doubles(values) => values.values.clone(),
                _ => return None,
            },
            _ => return None,
        };
        let is_transposed = match fields.get(6)?.literal_type.as_ref()? {
            L::Boolean(v) => *v,
            _ => return None,
        };
        match fields.first()?.literal_type.as_ref()? {
            L::Byte(1) => Some(Self::Dense {
                num_rows: int(1)?,
                num_cols: int(2)?,
                values,
                is_transposed,
            }),
            L::Byte(0) => Some(Self::Sparse {
                num_rows: int(1)?,
                num_cols: int(2)?,
                col_ptrs: ints(3)?,
                row_indices: ints(4)?,
                values,
                is_transposed,
            }),
            _ => None,
        }
    }
}
