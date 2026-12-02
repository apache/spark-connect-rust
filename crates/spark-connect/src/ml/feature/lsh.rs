// SPDX-License-Identifier: Apache-2.0
//! Locality-sensitive hashing and neighbor queries.
use super::*;

feature_estimator!(
    BucketedRandomProjectionLSH,
    BucketedRandomProjectionLSHModel,
    "BucketedRandomProjectionLSHModel",
    ["bucketLength", "inputCol", "numHashTables", "outputCol"]
);
feature_params! { BucketedRandomProjectionLSH {
    set_bucket_length(value: f64) => "bucketLength", set_param_double; bucket_length -> Option<f64> = |this| this.params.get_param("bucketLength").map(|_| this.params.double_or("bucketLength", 0.0));
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_num_hash_tables(value: i32) => "numHashTables", set_param_int32; num_hash_tables -> i32 = |this| this.params.int_or("numHashTables", 1);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_seed(value: i64) => "seed", set_param_int_narrow; seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash("org.apache.spark.ml.feature.BucketedRandomProjectionLSH"));
} }
feature_params! { BucketedRandomProjectionLSHModel {
    bucket_length -> Option<f64> =
        |this| this.params.double_opt("bucketLength") => "bucketLength";
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    num_hash_tables -> i32 = |this| this.params.int_or("numHashTables", 1) => "numHashTables";
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

feature_estimator!(
    MinHashLSH,
    MinHashLSHModel,
    "MinHashLSHModel",
    ["inputCol", "numHashTables", "outputCol"]
);
feature_params! { MinHashLSH {
    set_input_col(value: &str) => "inputCol", set_param_string; input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    set_num_hash_tables(value: i32) => "numHashTables", set_param_int32; num_hash_tables -> i32 = |this| this.params.int_or("numHashTables", 1);
    set_output_col(value: &str) => "outputCol", set_param_string; output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
    set_seed(value: i64) => "seed", set_param_int_narrow; seed -> i64 = |this| this.params.long_opt("seed").unwrap_or(java_string_hash("org.apache.spark.ml.feature.MinHashLSH"));
} }
feature_params! { MinHashLSHModel {
    set_input_col(value: &str) => "inputCol", set_param_string;
    input_col -> Option<&str> = |this| this.params.string_opt("inputCol");
    num_hash_tables -> i32 = |this| this.params.int_or("numHashTables", 1) => "numHashTables";
    set_output_col(value: &str) => "outputCol", set_param_string;
    output_col -> String = |this| this.params.output_col_or_default(&this.operator.uid);
} }

/// The LSH methods of a model of `$model`, as `_LSHModel` of pyspark.ml has them.
macro_rules! lsh_model_methods {
    ($model:ident) => {
        impl $model {
            /// The `num_nearest_neighbors` rows of `dataset` nearest to `key`, with their distance
            /// in `dist_col`, as `approxNearestNeighbors` (PySpark's `distCol` is "distCol").
            pub fn approx_nearest_neighbors(
                &self,
                dataset: &DataFrame,
                key: &MlVector,
                num_nearest_neighbors: i32,
                dist_col: &str,
            ) -> MlResult<DataFrame> {
                model_relation(
                    &self.cached,
                    "approxNearestNeighbors",
                    vec![
                        FetchArg::Input(dataset.clone()),
                        FetchArg::Value(MlValue::Vector(key.clone())),
                        FetchArg::Value(MlValue::Int(num_nearest_neighbors)),
                        FetchArg::Value(MlValue::String(dist_col.to_string())),
                    ],
                )
            }

            /// The pairs of rows of `dataset_a` and `dataset_b` within `threshold`, as
            /// `datasetA` and `datasetB` with their distance in `dist_col`, as
            /// `approxSimilarityJoin` (PySpark's `distCol` is "distCol").
            pub fn approx_similarity_join(
                &self,
                dataset_a: &DataFrame,
                dataset_b: &DataFrame,
                threshold: f64,
                dist_col: &str,
            ) -> MlResult<DataFrame> {
                model_relation(
                    &self.cached,
                    "approxSimilarityJoin",
                    vec![
                        FetchArg::Input(dataset_a.clone()),
                        FetchArg::Input(dataset_b.clone()),
                        FetchArg::Value(MlValue::Double(threshold)),
                        FetchArg::Value(MlValue::String(dist_col.to_string())),
                    ],
                )
            }
        }
    };
}

lsh_model_methods!(BucketedRandomProjectionLSHModel);
lsh_model_methods!(MinHashLSHModel);
