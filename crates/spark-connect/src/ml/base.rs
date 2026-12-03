// SPDX-License-Identifier: Apache-2.0
//! The common estimator, transformer, model and evaluator traits.

use super::{
    fetch, meta, operator_transform, with_transform_input, FetchArg, MlOperator, MlRef, MlTarget,
    MlValue, MlVector, MlWriter, OperatorType, ParamMap, Params,
};
use crate::dataframe::DataFrame;
use spark_connect_core::error::SparkError;
use spark_connect_proto as proto;

/// Base trait for ML Estimators that fit to data and produce Models.
///
/// Mirrors `pyspark.ml.base.Estimator`, whose fit over Spark Connect is `try_remote_fit`'s.
pub trait Estimator: Send + Sync {
    /// Get the operator definition for this estimator.
    fn operator(&self) -> &MlOperator;

    /// Get mutable operator definition.
    fn operator_mut(&mut self) -> &mut MlOperator;

    /// Get or initialize the operator.
    fn ensure_operator(&mut self) {
        if self.operator().uid.is_empty() {
            let new_op = MlOperator::new(&self.operator().name.clone(), OperatorType::Estimator);
            *self.operator_mut() = new_op;
        }
    }

    /// Get the parameters of this estimator.
    fn params(&self) -> &Params;

    /// Get mutable parameters.
    fn params_mut(&mut self) -> &mut Params;

    /// Fit this estimator to a DataFrame and return a Model.
    /// This is the main fitting method that must be implemented by subclasses.
    fn fit_impl(&mut self, _df: &DataFrame) -> spark_connect_core::error::Result<Box<dyn Model>>;

    /// Public fit method with optional parameter overrides.
    fn fit(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<Box<dyn Model>> {
        self.ensure_operator();
        self.fit_impl(df)
    }

    /// A writer that saves the estimator, which is not fitted, of a session that
    /// [`MlWriter::session`] sets (see [`MlWriter`]), as `estimator.write()` of PySpark.
    fn write(&self) -> MlWriter {
        MlWriter::operator(self.operator(), self.params())
    }

    /// Set the values of `map` of the params of this estimator (of its uid), as PySpark's
    /// `copy(extra)` of a param map sets them; a meta-algorithm sets them in its stages.
    fn apply_param_map(&mut self, map: &ParamMap) -> spark_connect_core::error::Result<()> {
        self.ensure_operator();
        let class = self.operator().name.clone();
        let uid = self.operator().uid.clone();
        meta::apply_pairs(self.params_mut(), &class, &uid, map)
    }
}

/// An estimator whose single and multi-model fits return its concrete model type.
/// Import this trait to call `fit_multiple` on an estimator.
///
/// ```no_run
/// use spark_connect::DataFrame;
/// use spark_connect::ml::{KMeans, KMeansModel, Params, TypedEstimator};
///
/// # fn example(training: &DataFrame) -> Result<(), Box<dyn std::error::Error>> {
/// let maps = [2, 3].map(|k| Params::new().set_param_int32("k", k));
/// let models: Vec<KMeansModel> = KMeans::new().fit_multiple(training, &maps)?;
/// # Ok(())
/// # }
/// ```
pub trait TypedEstimator: Estimator + Clone {
    /// The model returned by this estimator's fit.
    type Model: Model;

    /// Single-stage estimators take [`Params`]. Pipelines, one-vs-rest classifiers and
    /// tuning validators take a [`ParamMap`] that can address nested stages by UID.
    type FitParams;

    /// Fit one concrete model using this estimator's current settings.
    fn fit_typed(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<Self::Model>;

    /// Apply the overrides for one fit to this estimator.
    fn apply_fit_params(
        &mut self,
        params: &Self::FitParams,
    ) -> spark_connect_core::error::Result<()>;

    /// Fit a separate copy for each set of overrides, returning models in input order.
    /// An empty slice returns an empty vector. The first error stops the remaining fits.
    fn fit_multiple(
        &self,
        df: &DataFrame,
        param_maps: &[Self::FitParams],
    ) -> spark_connect_core::error::Result<Vec<Self::Model>> {
        param_maps
            .iter()
            .map(|params| {
                let mut copy = self.clone();
                copy.apply_fit_params(params)?;
                copy.fit_typed(df)
            })
            .collect()
    }
}

/// Base trait for ML Transformers that apply transformations to data.
///
/// Mirrors `pyspark.ml.base.Transformer`, whose transform over Spark Connect is
/// `try_remote_transform_relation`'s.
pub trait Transformer: Send + Sync {
    /// Get the operator definition for this transformer.
    fn operator(&self) -> &MlOperator;

    /// Get mutable operator definition.
    fn operator_mut(&mut self) -> &mut MlOperator;

    /// Get or initialize the operator.
    fn ensure_operator(&mut self) {
        if self.operator().uid.is_empty() {
            let new_op = MlOperator::new(&self.operator().name.clone(), OperatorType::Transformer);
            *self.operator_mut() = new_op;
        }
    }

    /// Get the parameters of this transformer.
    fn params(&self) -> &Params;

    /// Get mutable parameters.
    fn params_mut(&mut self) -> &mut Params;

    /// Transform a DataFrame by applying this transformer.
    fn transform_impl(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<DataFrame>;

    /// Public transform method.
    fn transform(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<DataFrame> {
        self.ensure_operator();
        self.transform_impl(df)
    }

    /// Set the values of `map` of the params of this transformer (of its uid), as PySpark's
    /// `copy(extra)` of a param map sets them; a pipeline model sets them in its stages.
    fn apply_param_map(&mut self, map: &ParamMap) -> spark_connect_core::error::Result<()> {
        self.ensure_operator();
        let class = self.operator().name.clone();
        let uid = self.operator().uid.clone();
        meta::apply_pairs(self.params_mut(), &class, &uid, map)
    }

    /// Build the MlRelation for this transformation.
    fn build_ml_relation(
        &self,
        input: &DataFrame,
    ) -> spark_connect_core::error::Result<proto::MlRelation> {
        with_transform_input(
            operator_transform(
                proto::ml_relation::transform::Operator::Transformer(self.operator().to_proto()),
                self.params(),
            )?,
            input,
        )
    }
}

/// Base trait for ML Models (result of fitting an Estimator).
///
/// Mirrors `pyspark.ml.base.Model`.
pub trait Model: Transformer + AsAny {
    /// Clone this model into a boxed trait object.
    fn clone_box(&self) -> Box<dyn Model>;

    /// The references of the model to the parts of plans (see [`crate::gc`]), each field once: of
    /// the summary dataset of its training summary, and of those of the models that it holds, such
    /// as the models of the classes of a OneVsRestModel, of their binary training sets. None of a
    /// model of no summary dataset. Not a stable API.
    #[doc(hidden)]
    fn held_parts(&self) -> Vec<crate::gc::PartRef<'_>> {
        Vec::new()
    }

    /// Drop the references that [`Model::held_parts`] gives, the training summaries of the model
    /// and of the models that it holds, which it then has not: the garbage collector of a binding
    /// breaks a reference cycle through its wrapper this way (see
    /// [`DataFrame::clear_plan`](crate::DataFrame::clear_plan)). Not a stable API.
    #[doc(hidden)]
    fn clear_held_parts(&mut self) {}

    /// The target of the training summary that the model holds, of the object of the model (see
    /// [`training_summary`](super::training_summary)), if it holds one: the field of the model of the
    /// [`Model::held_parts`] of its training summary. None of a model of none, such as a loaded
    /// one. Not a stable API.
    #[doc(hidden)]
    fn training_summary(&self) -> Option<&MlTarget> {
        None
    }

    /// The server-side object of the model, whose methods [`fetch`] reads (see
    /// [`MlTarget::object`]), of a model that the server holds. None of a model that holds no
    /// single object, such as a pipeline model.
    fn ml_ref(&self) -> Option<&MlRef> {
        None
    }

    /// The warning that the server sent with the model of its fit (`warning_message`): of a tree
    /// model whose training stopped early because it grew beyond the threshold of the memory
    /// control of the server's ML cache (of the session's
    /// `spark.connect.session.connectML.mlCache.memoryControl.maxModelSize`), such as "The random
    /// forest training stops early because the model size (35016 bytes) exceeds threshold (24000
    /// bytes).", the warnings of the fit a line each (of a boosting tree, the forest's of its tree
    /// before its own). PySpark's `try_remote_fit` logs it to the `pyspark.ml.util` logger, at
    /// WARNING; the Rust client keeps it on the model, and hands it to the handler of
    /// [`SparkSession::set_ml_fit_warning_handler`](crate::SparkSession::set_ml_fit_warning_handler)
    /// as the fit's result arrives. None of a model
    /// of a fit without a warning, of a load or a fetch, and of a model of no single server-side
    /// object, such as a pipeline model, whose stages have their own.
    fn fit_warning(&self) -> Option<&str> {
        self.ml_ref().and_then(MlRef::fit_warning)
    }

    /// The target of the methods of the model's server-side object, or an error of a model that
    /// the server does not hold.
    fn model_target(&self) -> spark_connect_core::error::Result<MlTarget> {
        self.ml_ref().map(MlTarget::object).ok_or_else(|| {
            SparkError::value_msg(format!(
                "{} is not a server-side model",
                self.operator().name
            ))
        })
    }

    /// The server's description of the model, as PySpark's `JavaModel.__repr__` reads it (its
    /// `toString`).
    fn describe(&self) -> spark_connect_core::error::Result<String> {
        fetch(&self.model_target()?, "toString", vec![])?.into_string()
    }

    /// A writer that saves the model (see [`MlWriter`]), of the session that holds it, as
    /// `model.write()` of PySpark.
    fn write(&self) -> spark_connect_core::error::Result<MlWriter> {
        let object = self.ml_ref().ok_or_else(|| {
            SparkError::value_msg(format!(
                "{} is not a server-side model to save",
                self.operator().name
            ))
        })?;
        Ok(MlWriter::object(object, self.params()))
    }
}

/// The concrete type of a boxed model, as `Model` is a supertrait of it: `model.downcast_ref`
/// of a `Box<dyn Model>` that a fit returns.
pub trait AsAny: std::any::Any {
    fn as_any(&self) -> &dyn std::any::Any;
}

impl<T: std::any::Any> AsAny for T {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl dyn Model {
    /// The model as its concrete type `M`, if it is one (a `LinearRegressionModel` of the
    /// `Box<dyn Model>` of `LinearRegression::fit` of the trait).
    pub fn downcast_ref<M: Model>(&self) -> Option<&M> {
        self.as_any().downcast_ref::<M>()
    }
}

/// The members of every prediction model of `pyspark.ml` (`JavaPredictionModel`): the number of
/// the features, and the prediction of a single vector, of the model's server-side object.
pub trait PredictionModel: Model {
    /// The number of features that the model was trained on (`numFeatures`), or -1 if unknown.
    /// PySpark reads the server's int as a Python int of any size: one out of the range of an
    /// `i32` is an error, rather than truncated.
    fn num_features(&self) -> spark_connect_core::error::Result<i32> {
        let value = fetch(&self.model_target()?, "numFeatures", vec![])?.into_value()?;
        let num_features = value.as_i64().ok_or_else(|| {
            SparkError::value_msg(format!("numFeatures is not an int: {value:?}"))
        })?;
        i32::try_from(num_features).map_err(|_| {
            SparkError::value_msg(format!(
                "numFeatures of the model is out of the range of an int: {num_features}"
            ))
        })
    }

    /// The prediction of a single vector of features (`predict`).
    fn predict(&self, features: &MlVector) -> spark_connect_core::error::Result<f64> {
        let value = fetch(
            &self.model_target()?,
            "predict",
            vec![FetchArg::Value(MlValue::Vector(features.clone()))],
        )?
        .into_value()?;
        value
            .as_f64()
            .ok_or_else(|| SparkError::value_msg(format!("predict is not a double: {value:?}")))
    }
}

/// Base trait for ML Evaluators that measure model quality.
///
/// Mirrors `pyspark.ml.evaluation.Evaluator`, whose evaluate over Spark Connect is
/// `try_remote_evaluate`'s.
pub trait Evaluator: Send + Sync {
    /// Get the operator definition for this evaluator.
    fn operator(&self) -> &MlOperator;

    /// Get the parameters of this evaluator.
    fn params(&self) -> &Params;

    /// Get mutable parameters, where the evaluator exposes them. The default is None, so that an
    /// implementation outside this crate needs no change.
    fn params_mut(&mut self) -> Option<&mut Params> {
        None
    }

    /// Whether the metric should be maximized. Implementations may override this per metric.
    fn is_larger_better(&self) -> bool {
        true
    }

    /// Evaluate a DataFrame and return a metric value.
    fn evaluate(&self, _df: &DataFrame) -> spark_connect_core::error::Result<f64>;

    /// Set the values of `map` of the params of this evaluator (of its uid), as PySpark's
    /// `copy(extra)` of a param map sets them, of an evaluator whose params are mutable.
    fn apply_param_map(&mut self, map: &ParamMap) -> spark_connect_core::error::Result<()> {
        let class = self.operator().name.clone();
        let uid = self.operator().uid.clone();
        match self.params_mut() {
            Some(params) => meta::apply_pairs(params, &class, &uid, map),
            None => Ok(()),
        }
    }

    /// A writer that saves the evaluator, of a session that [`MlWriter::session`] sets (see
    /// [`MlWriter`]), as `evaluator.write()` of PySpark.
    fn write(&self) -> MlWriter {
        MlWriter::operator(self.operator(), self.params())
    }
}
