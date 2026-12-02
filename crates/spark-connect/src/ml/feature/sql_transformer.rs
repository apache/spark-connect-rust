// SPDX-License-Identifier: Apache-2.0
//! SQL expression transformations.
use super::*;

feature_transformer!(SQLTransformer);
feature_params! { SQLTransformer {
    set_statement(value: &str) => "statement", set_param_string; statement -> Option<&str> = |this| this.params.string_opt("statement");
} }
