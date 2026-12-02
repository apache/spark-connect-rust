// SPDX-License-Identifier: Apache-2.0
//! Standard Spark ML feature stages. Fitting and transformation execute on Spark Connect.
use super::*;

#[macro_use]
mod macros;
mod model;
use model::*;

mod discretization;
pub use discretization::*;
mod encoding;
pub use encoding::*;
mod imputer;
pub use imputer::*;
mod indexing;
pub use indexing::*;
mod lsh;
pub use lsh::*;
mod pca;
pub use pca::*;
mod r_formula;
pub use r_formula::*;
mod scaling;
pub use scaling::*;
mod selection;
pub use selection::*;
mod sql_transformer;
pub use sql_transformer::*;
mod text;
pub use text::*;
mod vector;
pub use vector::*;
mod vectorization;
pub use vectorization::*;
mod word2vec;
pub use word2vec::*;

#[cfg(test)]
mod tests;
