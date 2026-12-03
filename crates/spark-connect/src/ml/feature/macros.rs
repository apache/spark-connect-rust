// SPDX-License-Identifier: Apache-2.0
//! Feature stage definitions and parameter accessors.

macro_rules! feature_stage {
    ($(#[$doc:meta])* $name:ident, $kind:ident) => {
        #[doc = concat!("Spark ML `", stringify!($name), "` feature stage.")]
        $(#[$doc])*
        #[derive(Debug, Clone)]
        pub struct $name {
            operator: MlOperator,
            params: Params,
        }
        impl $name {
            pub fn new() -> Self {
                Self {
                    operator: MlOperator::new(
                        concat!("org.apache.spark.ml.feature.", stringify!($name)),
                        OperatorType::$kind,
                    ),
                    params: Params::new(),
                }
            }
        }
        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }
        impl $name {
            #[doc = concat!("Load a `", stringify!($name), "` saved to `path`, as PySpark's `", stringify!($name), ".load(path)`.")]
            pub fn load(session: &SparkSession, path: &str) -> spark_connect_core::error::Result<Self> {
                let jvm_class = concat!("org.apache.spark.ml.feature.", stringify!($name));
                let (operator, params) = read_operator(session, jvm_class, OperatorType::$kind, path)?;
                Ok(Self { operator, params })
            }
        }
    };
}

macro_rules! feature_estimator {
    ($(#[$doc:meta])* $name:ident, $model:ident, $jvm_model:literal, [$($model_param:literal),* $(,)?], no_model_load) => {
        feature_estimator!(@stage $(#[$doc])* $name, $model, $jvm_model, [$($model_param),*]);
    };
    ($(#[$doc:meta])* $name:ident, $model:ident, $jvm_model:literal, [$($model_param:literal),* $(,)?]) => {
        feature_estimator!(@stage $(#[$doc])* $name, $model, $jvm_model, [$($model_param),*]);
        impl $model {
            #[doc = concat!("Load a `", stringify!($model), "` saved to `path`, as PySpark's `", stringify!($model), ".load(path)`: the server caches it, as a fitted model.")]
            pub fn load(session: &SparkSession, path: &str) -> spark_connect_core::error::Result<Self> {
                let jvm_class = concat!("org.apache.spark.ml.feature.", $jvm_model);
                let (cached, operator, params) = read_model(session, jvm_class, path)?;
                Ok(Self { operator, params, cached })
            }
        }
    };
    (@stage $(#[$doc:meta])* $name:ident, $model:ident, $jvm_model:literal, [$($model_param:literal),* $(,)?]) => {
        feature_stage!($(#[$doc])* $name, Estimator);
        impl_typed_estimator!($name, $model);
        impl $name {
            #[doc = concat!("Fit a typed `", stringify!($model), "`, as `Estimator::fit` fits it, which boxes it.")]
            pub fn fit(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<$model> {
                self.ensure_operator();
                let info = fit_via_command(&self.operator, &self.params, df)?;
                let cached = CachedModel::from_info(&info, &df.session, stringify!($name))?;
                // A model need not accept every training parameter (LSH seed, discretizer buckets).
                let mut params = self.params.clone();
                params.params.retain(|name, _| [$($model_param),*].contains(&name.as_str()));
                Ok($model {
                    operator: MlOperator::with_uid(concat!("org.apache.spark.ml.feature.", $jvm_model), info.uid.as_deref().unwrap_or(&self.operator.uid), OperatorType::Model),
                    params, cached,
                })
            }
        }
        impl Estimator for $name {
            fn operator(&self) -> &MlOperator { &self.operator }
            fn operator_mut(&mut self) -> &mut MlOperator { &mut self.operator }
            fn params(&self) -> &Params { &self.params }
            fn params_mut(&mut self) -> &mut Params { &mut self.params }
            fn fit_impl(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<Box<dyn Model>> {
                Ok(Box::new(Self::fit(self, df)?))
            }
        }
        #[doc = concat!("A fitted `", stringify!($name), "`, cached in its Spark session.")]
        #[derive(Debug, Clone)]
        pub struct $model { operator: MlOperator, params: Params, cached: CachedModel }
        impl Transformer for $model {
            fn operator(&self) -> &MlOperator { &self.operator }
            fn operator_mut(&mut self) -> &mut MlOperator { &mut self.operator }
            fn params(&self) -> &Params { &self.params }
            fn params_mut(&mut self) -> &mut Params { &mut self.params }
            fn build_ml_relation(&self, df: &DataFrame) -> spark_connect_core::error::Result<proto::MlRelation> {
                self.cached.build_ml_relation(df, &self.params)
            }
            fn transform_impl(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<DataFrame> { self.cached.transform(df, &self.params) }
        }
        impl Model for $model {
            fn clone_box(&self) -> Box<dyn Model> { Box::new(self.clone()) }
            fn ml_ref(&self) -> Option<&MlRef> { Some(&self.cached) }
        }
    };
}

macro_rules! feature_transformer {
    ($name:ident) => {
        feature_stage!($name, Transformer);
        impl $name {
            #[doc = concat!("The writer of this `", stringify!($name), "`, as PySpark's `write()`, which saves it of the session that `MlWriter::session` gives it.")]
            pub fn write(&self) -> MlWriter {
                MlWriter::operator(&self.operator, &self.params)
            }
        }
        impl Transformer for $name {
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
            fn transform_impl(
                &mut self,
                df: &DataFrame,
            ) -> spark_connect_core::error::Result<DataFrame> {
                let ml_relation = proto::Relation {
                    rel_type: Some(proto::relation::RelType::MlRelation(Box::new(
                        operator_transform(
                            proto::ml_relation::transform::Operator::Transformer(
                                self.operator.to_proto(),
                            ),
                            &self.params,
                        )?,
                    ))),
                    ..Default::default()
                };
                Ok(transform_of(df, ml_relation, None))
            }
        }
    };
}

// The feature area's rows use the shared `ml_params!` macro.
macro_rules! feature_params {
    ($($t:tt)*) => {
        ml_params! { $($t)* }
    };
}

/// Typed fit and persistence for stages with a custom estimator implementation.
macro_rules! typed_feature_estimator {
    ($name:ident, $model:ident) => {
        impl_typed_estimator!($name, $model);
        impl $name {
            #[doc = concat!("Fit a typed `", stringify!($model), "`, as `Estimator::fit` fits it, which boxes it.")]
            pub fn fit(&mut self, df: &DataFrame) -> MlResult<$model> {
                let model = Estimator::fit(self, df)?;
                model.downcast_ref::<$model>().cloned().ok_or_else(|| {
                    SparkError::connect_msg(concat!("the fit gave no ", stringify!($model)))
                })
            }

            #[doc = concat!("Load a `", stringify!($name), "` saved to `path`, as PySpark's `", stringify!($name), ".load(path)`.")]
            pub fn load(session: &SparkSession, path: &str) -> MlResult<Self> {
                let jvm_class = concat!("org.apache.spark.ml.feature.", stringify!($name));
                let (operator, params) = read_operator(session, jvm_class, OperatorType::Estimator, path)?;
                Ok(Self { operator, params })
            }
        }

        impl $model {
            #[doc = concat!("Load a `", stringify!($model), "` saved to `path`, as PySpark's `", stringify!($model), ".load(path)`: the server caches it, as a fitted model.")]
            pub fn load(session: &SparkSession, path: &str) -> MlResult<Self> {
                let jvm_class = concat!("org.apache.spark.ml.feature.", stringify!($model));
                let (cached, operator, params) = read_model(session, jvm_class, path)?;
                Ok(Self { operator, params, cached })
            }
        }
    };
}
