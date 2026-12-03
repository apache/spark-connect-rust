// SPDX-License-Identifier: Apache-2.0
//! Macros shared by ML algorithm implementations.

/// Declares the ML params of one class: the typed builders and getters of its parameters, and
/// `PARAM_NAMES`. Usage: `ml_params! { Class { <rows> } }`, once per class, with one row per
/// parameter in the order of PySpark's `params`. A row is one of two kinds:
///
/// * A setter row, `set_x(value: T) => "wireName", put_fn; x -> Ret = |this| body;`, emits the
///   builder `set_x(value)`, which stores `put_fn("wireName", value)`, and the getter `x(&self)
///   -> Ret`, whose body `body` reads the parameter, or returns its pyspark.ml default.
/// * A getter-only row, `x -> Ret = |this| body => "wireName";`, is for a parameter with no
///   pyspark.ml setter (a model's parameter, which the server sets): it emits only the getter.
///
/// The `PARAM_NAMES` constant lists the wire name of every row, in row order. A second
/// invocation for the same class fails to compile on the duplicate constant.
///
/// This macro is defined before the area modules, so that all of them see it.
macro_rules! ml_params {
    ($name:ident { $($rows:tt)* }) => {
        ml_params! { @munch $name [] [] $($rows)* }
    };
    // A setter row and the getter of its parameter.
    (@munch $name:ident [$($items:tt)*] [$($wires:literal,)*]
        $set:ident($arg:ident: $ty:ty) => $wire:literal, $put:ident;
        $get:ident -> $ret:ty = |$this:ident| $body:expr; $($rest:tt)*
    ) => {
        ml_params! { @munch $name
            [$($items)*
                #[doc = concat!("Set `", $wire, "`.")]
                pub fn $set(mut self, $arg: $ty) -> Self {
                    self.params = self.params.$put($wire, $arg);
                    self
                }
                #[doc = "Get the parameter, or its pyspark.ml default when it is not set."]
                pub fn $get(&self) -> $ret {
                    let $this = self;
                    $body
                }
            ]
            [$($wires,)* $wire,]
            $($rest)*
        }
    };
    // A getter-only row.
    (@munch $name:ident [$($items:tt)*] [$($wires:literal,)*]
        $get:ident -> $ret:ty = |$this:ident| $body:expr => $wire:literal; $($rest:tt)*
    ) => {
        ml_params! { @munch $name
            [$($items)*
                #[doc = "Get the parameter, or its pyspark.ml default when it is not set."]
                pub fn $get(&self) -> $ret {
                    let $this = self;
                    $body
                }
            ]
            [$($wires,)* $wire,]
            $($rest)*
        }
    };
    // All rows are read: the impl block with the names of the rows, in row order.
    (@munch $name:ident [$($items:tt)*] [$($wires:literal,)*]) => {
        impl $name {
            /// The wire names of the parameters of this class, in row order.
            pub const PARAM_NAMES: &'static [&'static str] = &[$($wires),*];
            $($items)*
        }
    };
}

/// The [`Model::held_parts`](super::Model::held_parts) and [`Model::clear_held_parts`](super::Model::clear_held_parts) of a model whose training summary,
/// the target of a summary dataset, is the field `$field` (an `Option<MlTarget>`).
macro_rules! training_summary_parts {
    ($field:ident) => {
        fn held_parts(&self) -> Vec<crate::gc::PartRef<'_>> {
            self.$field.iter().flat_map(MlTarget::held_parts).collect()
        }

        fn clear_held_parts(&mut self) {
            self.$field = None;
        }

        fn training_summary(&self) -> Option<&MlTarget> {
            self.$field.as_ref()
        }
    };
}

/// Associate an estimator with its existing concrete fit method. Composite estimators take
/// UID-scoped parameter maps and dispatch them through their own stage hierarchy.
macro_rules! impl_typed_estimator {
    ($estimator:ident, $model:ident) => {
        impl_typed_estimator!(@impl $estimator, $model, fit, Params, |stage, params| {
            $crate::ml::Estimator::params_mut(stage).extend_from(params);
            Ok(())
        });
    };
    ($estimator:ident, $model:ident, scoped $fit:ident) => {
        impl_typed_estimator!(@impl $estimator, $model, $fit, ParamMap, $crate::ml::Estimator::apply_param_map);
    };
    (@impl $estimator:ident, $model:ident, $fit:ident, $params:ident, $apply:expr) => {
        impl $crate::ml::TypedEstimator for $estimator {
            type Model = $model;
            type FitParams = $crate::ml::$params;

            fn fit_typed(&mut self, df: &$crate::DataFrame) -> spark_connect_core::error::Result<Self::Model> {
                self.$fit(df)
            }

            fn apply_fit_params(&mut self, params: &Self::FitParams) -> spark_connect_core::error::Result<()> {
                ($apply)(self, params)
            }
        }
    };
}
