//! ML module mirroring `pyspark.ml` over Spark Connect: its estimators, transformers, models and
//! evaluators, which send the `MlCommand`s of `pyspark.ml.util`'s `try_remote_*` wrappers.
//!
//! This module provides the foundation for machine learning in Spark Connect:
//! - `Params`: parameter management for ML operators
//! - `MlOperator`: represents ML operators (estimators, transformers, models, evaluators)
//! - Base traits: `Estimator`, `Transformer`, `Model`, `Evaluator`
//! - Concrete example: `StandardScaler` estimator + `StandardScalerModel`

#[macro_use]
mod macros;

mod base;
mod classification;
mod clustering;
mod evaluation;
mod feature;
mod fpm;
mod functions;
mod linalg;
mod meta;
mod model_ref;
mod object;
mod operator;
mod param_specs;
mod params;
mod persistence;
mod pipeline;
mod recommendation;
mod regression;
mod stage_kinds;
mod stat;
mod summary;
mod tree_api;
mod tuning;
mod value;

#[cfg(test)]
mod tests;

pub use base::*;
pub use classification::*;
pub use clustering::*;
pub use evaluation::*;
pub use feature::*;
pub use fpm::*;
pub use functions::{array_to_vector, vector_to_array, vector_to_array_with_dtype};
pub use linalg::{MlMatrix, MlVector};
pub use meta::*;
pub use model_ref::MlRef;
pub use object::*;
pub use operator::*;
pub use params::Params;
pub use persistence::*;
pub use pipeline::*;
pub use recommendation::*;
pub use regression::*;
pub use stat::*;
pub use summary::{MlSummary, TrainingSummary};
pub use tree_api::*;
pub use tuning::*;

use crate::dataframe::DataFrame;
use crate::expression::LiteralExpression;
use crate::plan::{LogicalPlan, RelationOwner};
use crate::session::SparkSession;
use crate::types::DataType;
use model_ref::{CachedModel, CachedModelRef};
use params::{assertion_error, java_string_hash};
use spark_connect_core::error::{SparkError, SparkErrorKind};
use spark_connect_proto as proto;
use std::collections::HashMap;
use std::sync::Arc;
