// SPDX-License-Identifier: Apache-2.0
//! Vector assembly, slicing and mathematical transformations.
use super::*;

feature_transformer!(PyVectorAssembler,
VectorAssembler,
"VectorAssembler",
"org.apache.spark.ml.feature.VectorAssembler",
"{\"inputCols\": null, \"outputCol\": null, \"handleInvalid\": \"error\"}",
[
    "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
    "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[
    ("inputCols", StrList),
    ("outputCol", Str),
    ("handleInvalid", Str)
],
[
    (set_handle_invalid, "setHandleInvalid", "handleInvalid", Str),
    (set_input_cols, "setInputCols", "inputCols", StrList),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

feature_transformer!(PyVectorSizeHint,
VectorSizeHint,
"VectorSizeHint",
"org.apache.spark.ml.feature.VectorSizeHint",
"{\"inputCol\": null, \"size\": null, \"handleInvalid\": \"error\"}",
[
    "handleInvalid" => ("getHandleInvalid", get_handle_invalid, param_handle_invalid),
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "size" => ("getSize", get_size, param_size),
],
[("inputCol", Str), ("size", Int), ("handleInvalid", Str)],
[
    (set_handle_invalid, "setHandleInvalid", "handleInvalid", Str),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_size, "setSize", "size", Int),
]);

feature_transformer!(PyVectorSlicer,
VectorSlicer,
"VectorSlicer",
"org.apache.spark.ml.feature.VectorSlicer",
"{\"inputCol\": null, \"outputCol\": null, \"indices\": null, \"names\": null}",
[
    "indices" => ("getIndices", get_indices, param_indices),
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "names" => ("getNames", get_names, param_names),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[
    ("inputCol", Str),
    ("outputCol", Str),
    ("indices", IntList),
    ("names", StrList)
],
[
    (set_indices, "setIndices", "indices", IntList),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_names, "setNames", "names", StrList),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

feature_transformer!(PyDCT,
DCT,
"DCT",
"org.apache.spark.ml.feature.DCT",
"{\"inverse\": false, \"inputCol\": null, \"outputCol\": null}",
[
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "inverse" => ("getInverse", get_inverse, param_inverse),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("inverse", Bool), ("inputCol", Str), ("outputCol", Str)],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_inverse, "setInverse", "inverse", Bool),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

feature_transformer!(PyElementwiseProduct,
ElementwiseProduct,
"ElementwiseProduct",
"org.apache.spark.ml.feature.ElementwiseProduct",
"{\"scalingVec\": null, \"inputCol\": null, \"outputCol\": null}",
[
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
    "scalingVec" => ("getScalingVec", get_scaling_vec, param_scaling_vec),
],
[
    ("scalingVec", Vector),
    ("inputCol", Str),
    ("outputCol", Str)
],
[
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_output_col, "setOutputCol", "outputCol", Str),
    (set_scaling_vec, "setScalingVec", "scalingVec", Vector),
]);

feature_transformer!(PyInteraction,
Interaction,
"Interaction",
"org.apache.spark.ml.feature.Interaction",
"{\"inputCols\": null, \"outputCol\": null}",
[
    "inputCols" => ("getInputCols", get_input_cols, param_input_cols),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("inputCols", StrList), ("outputCol", Str)],
[
    (set_input_cols, "setInputCols", "inputCols", StrList),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

feature_transformer!(PyPolynomialExpansion,
PolynomialExpansion,
"PolynomialExpansion",
"org.apache.spark.ml.feature.PolynomialExpansion",
"{\"degree\": 2, \"inputCol\": null, \"outputCol\": null}",
[
    "degree" => ("getDegree", get_degree, param_degree),
    "inputCol" => ("getInputCol", get_input_col, param_input_col),
    "outputCol" => ("getOutputCol", get_output_col, param_output_col),
],
[("degree", Int), ("inputCol", Str), ("outputCol", Str)],
[
    (set_degree, "setDegree", "degree", Int),
    (set_input_col, "setInputCol", "inputCol", Str),
    (set_output_col, "setOutputCol", "outputCol", Str),
]);

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    object::register_class::<PyVectorAssembler>(m)?;
    object::register_class::<PyVectorSizeHint>(m)?;
    object::register_class::<PyVectorSlicer>(m)?;
    object::register_class::<PyDCT>(m)?;
    object::register_class::<PyElementwiseProduct>(m)?;
    object::register_class::<PyInteraction>(m)?;
    object::register_class::<PyPolynomialExpansion>(m)?;
    Ok(())
}
