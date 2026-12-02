// SPDX-License-Identifier: Apache-2.0
//! One-vs-rest reduction and its fitted collection of binary classifiers.
//!
//! Class counts and worker pools follow PySpark (see [`python_int`] and [`class_threads`]).
//! The estimator and model use PySpark’s Python persistence format.

use crate::dataframe::DataFrame;
use crate::ml::meta::{
    json_to_ml_value, load_python_metadata, metadata_item, metadata_str, ml_value_json,
    ONE_VS_REST_CLASS, ONE_VS_REST_MODEL_CLASS,
};
use crate::ml::{
    join_path, json_object, load_stage, meta, save_metadata, validators,
    DecisionTreeClassificationModel, DecisionTreeClassifier, Estimator, FMClassificationModel,
    FMClassifier, GBTClassificationModel, GBTClassifier, LinearSVC, LinearSVCModel,
    LogisticRegression, LogisticRegressionModel, MetaSave, Metadata, MlOperator, MlValue, MlWriter,
    Model, MultilayerPerceptronClassificationModel, MultilayerPerceptronClassifier, NaiveBayes,
    NaiveBayesModel, OperatorType, ParamMap, Params, PipelineStage,
    RandomForestClassificationModel, RandomForestClassifier, Transformer,
};
use crate::row::Value;
use crate::session::SparkSession;
use spark_connect_core::error::{Result, SparkError, SparkErrorKind};
use spark_connect_proto as proto;
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

/// A native binary classifier that can be fitted independently for each OneVsRest class.
#[derive(Debug, Clone)]
pub enum Classifier {
    LogisticRegression(LogisticRegression),
    LinearSVC(LinearSVC),
    DecisionTreeClassifier(DecisionTreeClassifier),
    RandomForestClassifier(RandomForestClassifier),
    GBTClassifier(GBTClassifier),
    NaiveBayes(NaiveBayes),
    FMClassifier(FMClassifier),
    MultilayerPerceptronClassifier(MultilayerPerceptronClassifier),
}

macro_rules! classifier_from {
    ($($name:ident),* $(,)?) => {$(
        impl From<$name> for Classifier {
            fn from(value: $name) -> Self { Self::$name(value) }
        }
    )*};
}
classifier_from!(
    LogisticRegression,
    LinearSVC,
    DecisionTreeClassifier,
    RandomForestClassifier,
    GBTClassifier,
    NaiveBayes,
    FMClassifier,
    MultilayerPerceptronClassifier
);

impl Classifier {
    fn estimator_mut(&mut self) -> &mut dyn Estimator {
        match self {
            Self::LogisticRegression(x) => x,
            Self::LinearSVC(x) => x,
            Self::DecisionTreeClassifier(x) => x,
            Self::RandomForestClassifier(x) => x,
            Self::GBTClassifier(x) => x,
            Self::NaiveBayes(x) => x,
            Self::FMClassifier(x) => x,
            Self::MultilayerPerceptronClassifier(x) => x,
        }
    }

    /// The classifier as its estimator, of which its writer and its uid are read.
    pub(crate) fn estimator(&self) -> &dyn Estimator {
        match self {
            Self::LogisticRegression(x) => x,
            Self::LinearSVC(x) => x,
            Self::DecisionTreeClassifier(x) => x,
            Self::RandomForestClassifier(x) => x,
            Self::GBTClassifier(x) => x,
            Self::NaiveBayes(x) => x,
            Self::FMClassifier(x) => x,
            Self::MultilayerPerceptronClassifier(x) => x,
        }
    }

    /// Whether this classifier accepts instance weights, that is whether it is a `HasWeightCol` of
    /// PySpark: every classifier but the multilayer perceptron, FM included.
    pub fn supports_weight(&self) -> bool {
        !matches!(self, Self::MultilayerPerceptronClassifier(_))
    }
}

/// Multiclass reduction that fits one native binary classifier per class.
///
/// As in PySpark, the classes are `int(max label) + 1`, of Python's `int`. Fits use independent
/// snapshots of the base classifier and at most `parallelism` threads.
#[derive(Debug, Clone)]
pub struct OneVsRest {
    operator: MlOperator,
    params: Params,
    classifier: Option<Classifier>,
}

impl OneVsRest {
    pub fn new() -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.classification.OneVsRest",
                OperatorType::Estimator,
            ),
            params: Params::new(),
            classifier: None,
        }
    }

    /// Set the native binary classifier. Fits do not mutate the supplied estimator.
    pub fn set_classifier(mut self, classifier: impl Into<Classifier>) -> Self {
        self.classifier = Some(classifier.into());
        self
    }

    /// The `parallelism` that a fit reads, of either int width, unlike [`Self::parallelism`],
    /// which narrows it: None when it is set to a null.
    pub fn parallelism_i64(&self) -> Option<i64> {
        use proto::expression::literal::LiteralType as L;
        match self.params.literal("parallelism") {
            Some(L::Null(_)) => None,
            Some(L::Integer(value)) => Some(i64::from(*value)),
            Some(L::Long(value)) => Some(*value),
            _ => Some(1),
        }
    }

    /// The column param `name` of a fit, as its getter gives it: the set string, or `default`
    /// when it is not set; None when it is set to a null.
    fn column_param<'a>(&'a self, name: &str, default: &'a str) -> Option<&'a str> {
        match self.params.literal(name) {
            Some(proto::expression::literal::LiteralType::Null(_)) => None,
            _ => Some(self.params.string_or(name, default)),
        }
    }

    /// The largest label of `df`, of which PySpark's `OneVsRest._fit` takes its classes, as
    /// `int(max) + 1`. As PySpark's, it reads it first, as
    /// `dataset.agg({labelCol: "max"}).head()["max(" + labelCol + ")"]`: the field of that name
    /// of the first row of the aggregate of the label column as named (which the server resolves
    /// and names), of the column's own type, so of a string column its greatest string. It is a
    /// null when `df` has no rows or only null labels. A label column set to a null raises the
    /// AttributeError of PySpark's `F.col(None)` (of `str.endswith`), before any request.
    pub fn max_label(
        &self,
        df: &DataFrame,
    ) -> spark_connect_core::error::Result<crate::row::Value> {
        let label = self
            .column_param("labelCol", "label")
            .ok_or_else(|| SparkError {
                kind: SparkErrorKind::AttributeError,
                ..SparkError::value_msg("'NoneType' object has no attribute 'endswith'")
            })?;
        let rows = df
            .agg([crate::functions::max(crate::functions::col(label))])
            .limit(1)
            .collect()?;
        // `head()` of no row is None, whose subscript raises this TypeError.
        let row = rows.first().ok_or_else(|| SparkError {
            kind: SparkErrorKind::BuiltinTypeError,
            ..SparkError::value_msg("'NoneType' object is not subscriptable")
        })?;
        // As `Row.__getitem__` of a name that the row has not.
        let key = format!("max({label})");
        row.get_by_name(&key)
            .cloned()
            .ok_or_else(|| SparkError::value("KEY_NOT_EXISTS", &[("key", &key)]))
    }

    /// The fits of the classifier of each of `num_classes` classes on `training`, `threads` at a
    /// time, as the tasks of PySpark's `OneVsRest._fit` run in its pool. `training` is the
    /// dataset of the label, the features and the weight columns of the fit, as cached
    /// (PySpark's `multiclassLabeled`). The binary training set of the class `index` is `training`
    /// with the binary label `mc2b$<index>`, `1.0` of the rows whose label (the column of
    /// `training`, `multiclassLabeled[labelCol]`) is `float(index)` and `0.0` of the others. Its
    /// classifier is a copy of the classifier with the binary label as its `labelCol`, and the
    /// estimator's `featuresCol` and `predictionCol` (as set, a null too, else their defaults), and
    /// `weight` as its `weightCol`, the weight column of a classifier that takes one.
    ///
    /// The model of the fits, of the classes' models in the order of the classes, and the binary
    /// training set of each class, which its model's training summary is of.
    pub fn fit_classes(
        &self,
        training: &DataFrame,
        num_classes: usize,
        threads: usize,
        weight: Option<&str>,
    ) -> spark_connect_core::error::Result<(OneVsRestModel, Vec<DataFrame>)> {
        use crate::column::{lit_double, when};
        use std::sync::atomic::{AtomicUsize, Ordering};
        let classifier = self
            .classifier
            .as_ref()
            .ok_or_else(|| classifier_unset(&self.operator.uid))?;
        let count = num_classes;
        let label = self.label_col();
        let next = AtomicUsize::new(0);
        let results = std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for _ in 0..threads.min(count) {
                let next = &next;
                workers.push(scope.spawn(move || {
                    let mut results = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        if index >= count {
                            break;
                        }
                        // PySpark's `OneVsRest._fit` names the binary label of the class
                        // "mc2b$" + str(index).
                        let binary_label = format!("mc2b${index}");
                        let binary = training.with_column(
                            &binary_label,
                            when(
                                training.col(label).eq(lit_double(index as f64)),
                                lit_double(1.0),
                            )
                            .otherwise(lit_double(0.0)),
                        );
                        let mut base = classifier.clone();
                        let estimator = base.estimator_mut();
                        let mut params = std::mem::take(estimator.params_mut())
                            .set_param_string("labelCol", &binary_label);
                        // The values of the estimator's getters, which a null is too.
                        for (name, default) in
                            [("featuresCol", "features"), ("predictionCol", "prediction")]
                        {
                            match self.params.get_param(name) {
                                Some(value) => {
                                    params.params.insert(name.to_string(), value.clone());
                                }
                                None => params = params.set_param_string(name, default),
                            }
                        }
                        if let Some(weight) = weight {
                            params = params.set_param_string("weightCol", weight);
                        }
                        *estimator.params_mut() = params;
                        let model = estimator.fit(&binary);
                        results.push((index, model, binary));
                    }
                    results
                }));
            }
            let mut results = Vec::new();
            for worker in workers {
                results.extend(
                    worker
                        .join()
                        .map_err(|_| SparkError::connect_msg("OneVsRest worker panicked"))?,
                );
            }
            Ok::<_, SparkError>(results)
        })?;
        let mut results = results;
        results.sort_by_key(|(index, _, _)| *index);
        let mut models = Vec::with_capacity(count);
        let mut datasets = Vec::with_capacity(count);
        for (_, model, binary) in results {
            models.push(model?);
            datasets.push(binary);
        }
        let model = OneVsRestModel {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.classification.OneVsRestModel",
                &self.operator.uid,
                OperatorType::Model,
            ),
            // The estimator's params, as `_copyValues` copies them, but `parallelism`, which a
            // model has not.
            params: self.params.clone().clear_param("parallelism"),
            models,
            session_id: training.session.session_id().to_string(),
            classifier: self.classifier.clone(),
        };
        Ok((model, datasets))
    }
}

impl Default for OneVsRest {
    fn default() -> Self {
        Self::new()
    }
}

/// PySpark's KeyError of the fit of a OneVsRest of the uid `uid` whose classifier is not set
/// (`getClassifier`), of the repr of the param.
fn classifier_unset(uid: &str) -> SparkError {
    SparkError {
        kind: SparkErrorKind::KeyError,
        ..SparkError::value_msg(format!(
            "Param(parent='{uid}', name='classifier', doc='base binary classifier')"
        ))
    }
}

/// The storage level of PySpark's `StorageLevel.MEMORY_AND_DISK`, at which `OneVsRest._fit` and
/// `OneVsRestModel._transform` cache a dataset that is not persisted.
fn memory_and_disk() -> proto::StorageLevel {
    proto::StorageLevel {
        use_disk: true,
        use_memory: true,
        use_off_heap: false,
        deserialized: false,
        replication: 1,
    }
}

impl Estimator for OneVsRest {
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
    fn fit_impl(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<Box<dyn Model>> {
        Ok(Box::new(self.fit(df)?))
    }

    /// The values of `map` of its own params, and of its classifier's (a copy of it with `map`,
    /// as `OneVsRest.copy` does).
    fn apply_param_map(&mut self, map: &ParamMap) -> spark_connect_core::error::Result<()> {
        self.ensure_operator();
        let class = self.operator().name.clone();
        let uid = self.operator().uid.clone();
        meta::apply_pairs(self.params_mut(), &class, &uid, map)?;
        if let Some(classifier) = self.classifier.as_mut() {
            classifier.estimator_mut().apply_param_map(map)?;
        }
        Ok(())
    }

    /// The writer of PySpark's Python format, as `OneVsRestWriter` (see `OneVsRest::writer`).
    fn write(&self) -> MlWriter {
        self.writer()
    }
}

impl OneVsRest {
    /// Fit the typed OneVsRest model, of one fitted binary classifier per class, as PySpark's
    /// `OneVsRest._fit` fits it, in its order:
    /// - the classifier, of which a fit of none raises PySpark's KeyError of the param;
    /// - the classes, `int(max) + 1` of the max label of [`Self::max_label`], of Python's `int`
    ///   and its errors: a TypeError of a null (of no rows), a ValueError of NaN or of a string
    ///   that is no integer, an OverflowError of an infinity; and a fraction truncated, so that a
    ///   max label of -0.5 fits one class;
    /// - the dataset of the label, the features and, of a classifier that takes weights, the
    ///   weight columns (`dataset.select(labelCol, featuresCol[, weightCol])`), cached while the
    ///   classes fit when `df` is not persisted, as `_cache_spark_dataset(...,
    ///   StorageLevel.MEMORY_AND_DISK)` caches it: persisted, or of a copy saved under
    ///   `SPARKML_TEMP_DFS_PATH` when that is set, which the ML helper deletes after;
    /// - in the cache, PySpark's list of the tasks of the classes, of at most `i32::MAX` of them
    ///   here, and its pool of `min(parallelism, classes)` threads, which needs one at least
    ///   ("Number of processes must be at least 1", of a negative max label too), and the fits of
    ///   the classes ([`Self::fit_classes`]).
    pub fn fit(&mut self, df: &DataFrame) -> spark_connect_core::error::Result<OneVsRestModel> {
        self.ensure_operator();
        let classifier = self
            .classifier
            .as_ref()
            .ok_or_else(|| classifier_unset(&self.operator.uid))?;
        let supports_weight = classifier.supports_weight();
        let num_classes = python_int(&self.max_label(df)?)?.saturating_add(1);
        let label = self.label_col();
        // `dataset.select(labelCol, None)` raises PySpark's TypeError of a column that is None.
        let features = self
            .column_param("featuresCol", "features")
            .ok_or_else(|| {
                SparkError::classed(
                    SparkErrorKind::TypeError,
                    "NOT_EXPECTED_TYPE",
                    &[
                        ("arg_name", "cols"),
                        ("expected_type", "Column or str"),
                        ("arg_type", "NoneType"),
                    ],
                )
            })?;
        // `weightCol` when it is set to a non-empty name and the classifier is a `HasWeightCol`.
        let weight = self
            .weight_col()
            .filter(|name| !name.is_empty() && supports_weight);
        let mut columns = vec![
            crate::functions::col(label),
            crate::functions::col(features),
        ];
        if let Some(weight) = weight {
            columns.push(crate::functions::col(weight));
        }
        let training = df.select(columns);
        let enable = is_storage_level_none(&df.storage_level()?);
        validators::with_cached_at(&training, memory_and_disk(), enable, |cached| {
            let threads = class_threads(num_classes, self.parallelism_i64())?;
            let (model, _) = self.fit_classes(cached, num_classes as usize, threads, weight)?;
            Ok(model)
        })
    }
}

/// A composite model whose submodels remain alive through lazy transformed DataFrames.
pub struct OneVsRestModel {
    operator: MlOperator,
    params: Params,
    models: Vec<Box<dyn Model>>,
    session_id: String,
    /// The classifier that fitted the models (`classifier` of PySpark's `_OneVsRestParams`).
    classifier: Option<Classifier>,
}

impl Clone for OneVsRestModel {
    fn clone(&self) -> Self {
        Self {
            operator: self.operator.clone(),
            params: self.params.clone(),
            models: self.models.iter().map(|m| m.clone_box()).collect(),
            session_id: self.session_id.clone(),
            classifier: self.classifier.clone(),
        }
    }
}

impl OneVsRestModel {
    pub fn num_classes(&self) -> usize {
        self.models.len()
    }

    /// PySpark's `OneVsRestModel._transform`, of the same DataFrame operations (and so the same
    /// requests): the scores of each submodel, of its own params, are appended to an accumulator
    /// column, which the rawPrediction and the prediction are derived from.
    fn transformed(&self, df: &DataFrame) -> spark_connect_core::error::Result<DataFrame> {
        use crate::column::{col, lit, Column};
        use crate::expression::Expression;
        use crate::functions::{array, array_append};
        if df.session.session_id() != self.session_id {
            return Err(SparkError::value_msg(
                "A fitted ML model must transform data from its fitting session",
            ));
        }
        let original = df.columns()?;
        let acc = format!("mbc$acc{}", Uuid::new_v4());
        let raw = self.params.string_or("rawPredictionCol", "rawPrediction");
        let new_dataset =
            df.with_column(&acc, array(Vec::<Column>::new()).cast_str("array<double>"));
        // PySpark persists the dataset when its input is not persisted, at MEMORY_AND_DISK.
        let enable = is_storage_level_none(&df.storage_level()?);
        let aggregated =
            validators::with_cached_at(&new_dataset, memory_and_disk(), enable, |cached| {
                let mut aggregated = cached.clone();
                for base in &self.models {
                    let tmp = format!("mbc$tmp{}", Uuid::new_v4());
                    let mut model = base.clone_box();
                    let transformed = model.transform(&aggregated)?.select(
                        original
                            .iter()
                            .map(|name| col(name))
                            .chain([col(raw), col(&acc)]),
                    );
                    let updated = transformed
                        .with_column(&tmp, array_append(col(&acc), vector_get(col(raw), lit(1))));
                    aggregated = updated
                        .select(
                            original
                                .iter()
                                .map(|name| col(name))
                                .chain(std::iter::once(col(&tmp))),
                        )
                        .with_column_renamed(&tmp, &acc);
                }
                Ok(aggregated)
            })?;
        let mut result = aggregated;
        if !raw.is_empty() {
            result = result.with_column(
                raw,
                Column::new(Expression::function(
                    "array_to_vector",
                    vec![col(&acc).expression().clone()],
                )),
            );
        }
        let prediction = self.params.string_or("predictionCol", "prediction");
        if !prediction.is_empty() {
            // The index of the classifier with the highest score as the prediction.
            result = result.with_column(prediction, array_argmax(col(&acc)).cast_str("double"));
        }
        Ok(result.drop([acc]))
    }
}

/// Whether a storage level is PySpark's `StorageLevel(False, False, False, False)` (of replication
/// 1, which its `==` compares too): the storage of a DataFrame that is not persisted.
fn is_storage_level_none(level: &proto::StorageLevel) -> bool {
    !level.use_disk
        && !level.use_memory
        && !level.use_off_heap
        && !level.deserialized
        && level.replication == 1
}

/// PySpark's `InternalFunction.vector_get`: the element `idx` of the vector `vec`, which is dense
/// or sparse, and an error for an index out of range.
fn vector_get(vec: crate::column::Column, idx: crate::column::Column) -> crate::column::Column {
    use crate::column::{lit, lit_double, lit_string, when, Column};
    use crate::expression::Expression;
    use crate::functions::{array_size, get, raise_error, unwrap_udt};
    let unwrapped = unwrap_udt(vec);
    let is_dense = unwrapped.clone().get_field("type").eq(lit(1));
    let values = unwrapped.clone().get_field("values");
    let size = when(is_dense.clone(), array_size(values.clone()))
        .otherwise(unwrapped.clone().get_field("size"));
    // The internal function of the server, sent without a flag, as PySpark's connect client does.
    let sparse_idx = Column::new(Expression::function(
        "array_binary_search",
        vec![
            unwrapped.clone().get_field("indices").expression().clone(),
            idx.expression().clone(),
        ],
    ));
    let value = when(is_dense, get(values.clone(), idx.clone()))
        .when(
            sparse_idx.clone().ge(lit(0)),
            get(values.clone(), sparse_idx),
        )
        .otherwise(lit_double(0.0));
    let message = Column::new(Expression::function(
        "printf",
        vec![
            lit_string("Vector index must be in [0, %s), but got %s")
                .expression()
                .clone(),
            size.clone().expression().clone(),
            idx.clone().expression().clone(),
        ],
    ));
    when(
        idx.clone().ge(lit(0)).and(idx.clone().lt(size.clone())),
        value,
    )
    .otherwise(raise_error(message))
}

/// PySpark's `InternalFunction.array_argmax`: the index of the first greatest of `scores`, which
/// ignores NaN and null, and is -1 when no score is above negative infinity.
fn array_argmax(scores: crate::column::Column) -> crate::column::Column {
    use crate::column::{lit, lit_double, when};
    use crate::functions::{aggregate_with_finish, r#struct};
    aggregate_with_finish(
        scores,
        r#struct([
            lit_double(f64::NEG_INFINITY).alias("v"),
            lit(-1).alias("i"),
            lit(0).alias("j"),
        ]),
        |args| {
            let acc = args[0].clone();
            let value = args[1].clone();
            let best = acc.clone().get_field("v");
            let index = acc.clone().get_field("i");
            let current = acc.get_field("j");
            when(
                value
                    .clone()
                    .is_nan()
                    .not()
                    .and(value.clone().is_null().not())
                    .and(value.clone().gt(best.clone())),
                r#struct([
                    value.alias("v"),
                    current.clone().alias("i"),
                    current.clone() + lit(1),
                ]),
            )
            .otherwise(r#struct([
                best.alias("v"),
                index.alias("i"),
                current + lit(1),
            ]))
        },
        |args| args[0].clone().get_field("i"),
    )
}

impl Transformer for OneVsRestModel {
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
        self.transformed(df)
    }

    /// The values of `map` of its own params, and of each of its models' (a copy of each with
    /// `map`, as `OneVsRestModel.copy` copies them: `[model.copy(extra) for model in
    /// self.models]`), so that a value of a param of the classifier's uid, the models' own, sets
    /// it in each model, as of `model.transform(dataset, {lr.featuresCol: "f2"})`.
    fn apply_param_map(&mut self, map: &ParamMap) -> spark_connect_core::error::Result<()> {
        self.ensure_operator();
        let class = self.operator().name.clone();
        let uid = self.operator().uid.clone();
        meta::apply_pairs(self.params_mut(), &class, &uid, map)?;
        for model in &mut self.models {
            model.apply_param_map(map)?;
        }
        Ok(())
    }

    fn build_ml_relation(
        &self,
        df: &DataFrame,
    ) -> spark_connect_core::error::Result<proto::MlRelation> {
        // The composite transform is a SQL plan, represented as the input of an identity
        // SQLTransformer when a caller specifically requests an MlRelation.
        Ok(proto::MlRelation {
            ml_type: Some(proto::ml_relation::MlType::Transform(Box::new(
                proto::ml_relation::Transform {
                    operator: Some(proto::ml_relation::transform::Operator::Transformer(
                        MlOperator::new(
                            "org.apache.spark.ml.feature.SQLTransformer",
                            OperatorType::Transformer,
                        )
                        .to_proto(),
                    )),
                    input: Some(Box::new(self.transformed(df)?.relation()?)),
                    params: Some(
                        Params::new()
                            .set_param_string("statement", "SELECT * FROM __THIS__")
                            .to_proto(),
                    ),
                },
            ))),
            ..Default::default()
        })
    }
}
impl Model for OneVsRestModel {
    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }

    /// Of the models of the classes, whose training summaries are of their binary training sets.
    fn held_parts(&self) -> Vec<crate::gc::PartRef<'_>> {
        self.models
            .iter()
            .flat_map(|model| model.held_parts())
            .collect()
    }

    fn clear_held_parts(&mut self) {
        for model in &mut self.models {
            model.clear_held_parts();
        }
    }

    /// The writer of PySpark's Python format, as `OneVsRestModelWriter` (see
    /// `OneVsRestModel::writer`).
    fn write(&self) -> spark_connect_core::error::Result<MlWriter> {
        Ok(self.writer())
    }
}

/// A binary submodel of a OneVsRestModel (`models`): its typed model, as the classifier that
/// fitted it, or the boxed model of a classifier without a typed model.
pub enum SubModel {
    LogisticRegression(LogisticRegressionModel),
    LinearSVC(LinearSVCModel),
    DecisionTreeClassification(DecisionTreeClassificationModel),
    RandomForestClassification(RandomForestClassificationModel),
    GBTClassification(GBTClassificationModel),
    NaiveBayes(NaiveBayesModel),
    FMClassification(FMClassificationModel),
    MultilayerPerceptronClassification(MultilayerPerceptronClassificationModel),
    Other(Box<dyn Model>),
}

impl SubModel {
    /// The typed submodel of `model`, which the classifier of a OneVsRest fit returned.
    fn of(model: Box<dyn Model>) -> Self {
        if let Some(m) = model.downcast_ref::<LogisticRegressionModel>() {
            return Self::LogisticRegression(m.clone());
        }
        if let Some(m) = model.downcast_ref::<LinearSVCModel>() {
            return Self::LinearSVC(m.clone());
        }
        if let Some(m) = model.downcast_ref::<DecisionTreeClassificationModel>() {
            return Self::DecisionTreeClassification(m.clone());
        }
        if let Some(m) = model.downcast_ref::<RandomForestClassificationModel>() {
            return Self::RandomForestClassification(m.clone());
        }
        if let Some(m) = model.downcast_ref::<GBTClassificationModel>() {
            return Self::GBTClassification(m.clone());
        }
        if let Some(m) = model.downcast_ref::<NaiveBayesModel>() {
            return Self::NaiveBayes(m.clone());
        }
        if let Some(m) = model.downcast_ref::<FMClassificationModel>() {
            return Self::FMClassification(m.clone());
        }
        if let Some(m) = model.downcast_ref::<MultilayerPerceptronClassificationModel>() {
            return Self::MultilayerPerceptronClassification(m.clone());
        }
        Self::Other(model)
    }
}

impl OneVsRestModel {
    /// A model of the binary `models`, one per class in the order of the class index, as PySpark's
    /// `OneVsRestModel(models)` constructs one: of a new uid, no set params and no classifier. It
    /// transforms data of the session `session`, of which the models are.
    pub fn new(session: &SparkSession, models: Vec<Box<dyn Model>>) -> Self {
        Self {
            operator: MlOperator::new(
                "org.apache.spark.ml.classification.OneVsRestModel",
                OperatorType::Model,
            ),
            params: Params::new(),
            models,
            session_id: session.session_id().to_string(),
            classifier: None,
        }
    }

    /// Set the classifier of the model (its `classifier` param), the classifier that fitted its
    /// models, as PySpark's reader sets it (`ovaModel.set(ovaModel.classifier, classifier)`).
    pub fn set_classifier(mut self, classifier: impl Into<Classifier>) -> Self {
        self.classifier = Some(classifier.into());
        self
    }

    /// The binary submodels, one per class, in the order of the class index (`models`).
    pub fn models(&self) -> Vec<SubModel> {
        self.models
            .iter()
            .map(|model| SubModel::of(model.clone_box()))
            .collect()
    }
}

/// Python's `int(value)` of the max label `value` that PySpark's `OneVsRest._fit` reads, of which
/// it takes its class count (`int(...) + 1`), with the errors of Python's `int`, as the Python
/// values that PySpark collects of the label's type: a TypeError of a null (of no rows or only null
/// labels) and of a value of no number or string; of a float, the integer of it truncated toward
/// zero, a ValueError of NaN and an OverflowError of an infinity; of a string (and of bytes), its
/// decimal integer, of an optional sign, ASCII digits and single underscores between them, between
/// whitespace, else the ValueError of the literal (Python's `int` takes the decimal digits of other
/// scripts too); of a decimal, its integer truncated toward zero. An integer beyond the range of
/// i128 is its bound, as of any count beyond 2^63 a fit fails the same (see [`class_threads`]).
fn python_int(value: &Value) -> Result<i128> {
    let type_error = |name: &str| SparkError {
        kind: SparkErrorKind::BuiltinTypeError,
        ..SparkError::value_msg(format!(
            "int() argument must be a string, a bytes-like object or a real number, not '{name}'"
        ))
    };
    Ok(match value {
        Value::Null => return Err(type_error("NoneType")),
        Value::Bool(value) => i128::from(*value),
        Value::Byte(value) => i128::from(*value),
        Value::Short(value) => i128::from(*value),
        Value::Integer(value) => i128::from(*value),
        Value::Long(value) => i128::from(*value),
        Value::Float(value) => float_int(f64::from(*value))?,
        Value::Double(value) => float_int(*value)?,
        // Of a string, the whitespace of Unicode (C's `isspace` of ASCII, which Python's `int`
        // strips of the ASCII characters, and its `str.isspace` of the others).
        Value::String(text) => match decimal_digits(text.chars(), char::is_whitespace) {
            Some(value) => value,
            None => return Err(invalid_literal(&str_repr(text))),
        },
        // Of bytes, the whitespace of C's `isspace`.
        Value::Binary(bytes) => match decimal_digits(bytes.iter().map(|b| char::from(*b)), |c| {
            matches!(c, '\t'..='\r' | ' ')
        }) {
            Some(value) => value,
            None => return Err(invalid_literal(&bytes_repr(bytes))),
        },
        Value::Decimal { value, .. } => decimal_int(value)?,
        Value::Date(_) => return Err(type_error("datetime.date")),
        Value::Timestamp(_) | Value::TimestampNtz(_) => {
            return Err(type_error("datetime.datetime"))
        }
        Value::Time(_) => return Err(type_error("datetime.time")),
        Value::DayTimeInterval(_) => return Err(type_error("datetime.timedelta")),
        // PySpark's collect of a year-month interval raises this, before any `int`.
        Value::YearMonthInterval(_) => {
            return Err(SparkError::classed(
                SparkErrorKind::NotImplementedError,
                "NOT_IMPLEMENTED",
                &[(
                    "feature",
                    "Collecting a year-month interval value in Spark Connect",
                )],
            ))
        }
        Value::List(_) => return Err(type_error("list")),
        Value::Map(_) => return Err(type_error("dict")),
        Value::Struct(_) => return Err(type_error("Row")),
        Value::Variant { .. } => return Err(type_error("VariantVal")),
    })
}

/// `int(value)` of a Python float: truncated toward zero, and the errors of NaN and infinity.
fn float_int(value: f64) -> Result<i128> {
    if value.is_nan() {
        return Err(SparkError::builtin_value_msg(
            "cannot convert float NaN to integer",
        ));
    }
    if value.is_infinite() {
        return Err(SparkError {
            kind: SparkErrorKind::BuiltinOverflowError,
            ..SparkError::value_msg("cannot convert float infinity to integer")
        });
    }
    // `as` truncates toward zero, and saturates beyond the range.
    Ok(value as i128)
}

/// The integer of the decimal literal `chars` of Python's `int` of base 10, between the
/// whitespace of `is_space`: an optional sign, then ASCII digits with single underscores between
/// them; None of any other text. Saturated to the range of i128.
fn decimal_digits(
    chars: impl Iterator<Item = char>,
    is_space: impl Fn(char) -> bool,
) -> Option<i128> {
    let chars: Vec<char> = chars.collect();
    let start = chars.iter().position(|c| !is_space(*c))?;
    let end = chars.iter().rposition(|c| !is_space(*c))? + 1;
    let mut digits = &chars[start..end];
    let negative = digits.first() == Some(&'-');
    if matches!(digits.first(), Some('-' | '+')) {
        digits = &digits[1..];
    }
    let mut value: i128 = 0;
    let mut previous_digit = false;
    for c in digits {
        match c.to_digit(10) {
            Some(digit) if c.is_ascii_digit() => {
                value = value.saturating_mul(10).saturating_add(i128::from(digit));
                previous_digit = true;
            }
            // An underscore only between two digits.
            _ if *c == '_' && previous_digit => previous_digit = false,
            _ => return None,
        }
    }
    if !previous_digit {
        return None;
    }
    Some(if negative { -value } else { value })
}

/// `int(value)` of a Python `Decimal` of the text `text`: its integer, truncated toward zero.
fn decimal_int(text: &str) -> Result<i128> {
    let invalid = || SparkError::value_msg(format!("the decimal {text} is no number"));
    let (mantissa, exponent) = match text.find(['e', 'E']) {
        Some(at) => (
            &text[..at],
            text[at + 1..].parse::<i64>().map_err(|_| invalid())?,
        ),
        None => (text, 0),
    };
    let negative = mantissa.starts_with('-');
    let mantissa = mantissa.trim_start_matches(['-', '+']);
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits: Vec<u32> = whole
        .chars()
        .chain(fraction.chars())
        .map(|c| c.to_digit(10).ok_or_else(invalid))
        .collect::<Result<_>>()?;
    // The digits of the integer part, after the point moves by the exponent.
    let integer_digits = (whole.len() as i64).saturating_add(exponent);
    let mut value: i128 = 0;
    for index in 0..integer_digits.max(0) {
        let digit = digits.get(index as usize).copied().unwrap_or(0);
        value = value.saturating_mul(10).saturating_add(i128::from(digit));
    }
    Ok(if negative { -value } else { value })
}

/// Python's `repr` of the string `text`, of at most 200 characters, as the ValueError of `int`
/// shows it (`%.200R`): in single quotes, or in double quotes when it has a single quote and no
/// double quote, of the escapes of backslashes, quotes, tabs, newlines and returns, and of the
/// characters that do not print (of ASCII, and the controls and whitespace of Unicode).
fn str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut repr = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => repr.push_str("\\\\"),
            '\t' => repr.push_str("\\t"),
            '\n' => repr.push_str("\\n"),
            '\r' => repr.push_str("\\r"),
            c if c == quote => {
                repr.push('\\');
                repr.push(c);
            }
            ' ' => repr.push(' '),
            c if c.is_control() || c.is_whitespace() => {
                let code = u32::from(c);
                repr.push_str(&match code {
                    0..=0xff => format!("\\x{code:02x}"),
                    0x100..=0xffff => format!("\\u{code:04x}"),
                    _ => format!("\\U{code:08x}"),
                });
            }
            c => repr.push(c),
        }
    }
    repr.push(quote);
    repr.chars().take(200).collect()
}

/// Python's `repr` of the bytes `bytes`, of at most 200 characters, as the ValueError of `int`
/// shows it: `b'...'`, of the quotes and escapes of [`str_repr`], and `\xhh` of a byte that is no
/// printable ASCII.
fn bytes_repr(bytes: &[u8]) -> String {
    let quote = if bytes.contains(&b'\'') && !bytes.contains(&b'"') {
        b'"'
    } else {
        b'\''
    };
    let mut repr = String::from("b");
    repr.push(char::from(quote));
    for &b in bytes {
        match b {
            b'\\' => repr.push_str("\\\\"),
            b'\t' => repr.push_str("\\t"),
            b'\n' => repr.push_str("\\n"),
            b'\r' => repr.push_str("\\r"),
            b if b == quote => {
                repr.push('\\');
                repr.push(char::from(b));
            }
            0x20..=0x7e => repr.push(char::from(b)),
            b => repr.push_str(&format!("\\x{b:02x}")),
        }
    }
    repr.push(char::from(quote));
    repr.chars().take(200).collect()
}

/// The ValueError of Python's `int` of a literal that is no integer, of its repr `repr`.
fn invalid_literal(repr: &str) -> SparkError {
    SparkError::builtin_value_msg(format!("invalid literal for int() with base 10: {repr}"))
}

/// The threads of the fits of the classes of a fit of `num_classes` classes of the parallelism
/// `parallelism` (None of a null), as PySpark's `OneVsRest._fit` makes its tasks and its pool,
/// with their errors. Its list of the tasks of the classes, `[trainSingleClass] * numClasses`,
/// has at most an index-sized number of items (an OverflowError beyond), and runs out of memory of
/// a count beyond `i32::MAX`, which this client takes no more classes than. Its pool is
/// `ThreadPool(processes=min(parallelism, numClasses))`: Python's `min`, of the TypeError of a
/// None, and a pool of one process at least ("Number of processes must be at least 1", of a count
/// of no class too).
fn class_threads(num_classes: i128, parallelism: Option<i64>) -> Result<usize> {
    if num_classes > i128::from(i64::MAX) {
        return Err(SparkError {
            kind: SparkErrorKind::BuiltinOverflowError,
            ..SparkError::value_msg("cannot fit 'int' into an index-sized integer")
        });
    }
    if num_classes > i128::from(i32::MAX) {
        return Err(SparkError::value_msg(format!(
            "OneVsRest cannot fit {num_classes} classes: the tasks of more than {} classes do \
             not fit in memory",
            i32::MAX
        )));
    }
    let Some(parallelism) = parallelism else {
        return Err(SparkError {
            kind: SparkErrorKind::BuiltinTypeError,
            ..SparkError::value_msg("'<' not supported between instances of 'int' and 'NoneType'")
        });
    };
    let threads = i128::from(parallelism).min(num_classes);
    if threads < 1 {
        return Err(SparkError::builtin_value_msg(
            "Number of processes must be at least 1",
        ));
    }
    Ok(threads as usize)
}

ml_params! {
    OneVsRest {
        classifier -> Option<&Classifier> = |this| this.classifier.as_ref() => "classifier";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> &str = |this| this.params.string_or("featuresCol", "features");
        set_label_col(value: &str) => "labelCol", set_param_string;
        label_col -> &str = |this| this.params.string_or("labelCol", "label");
        set_parallelism(value: i32) => "parallelism", set_param_int32;
        parallelism -> i32 = |this| this.params.int_or("parallelism", 1);
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> &str = |this| this.params.string_or("predictionCol", "prediction");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> &str =
            |this| this.params.string_or("rawPredictionCol", "rawPrediction");
        set_weight_col(value: &str) => "weightCol", set_param_string;
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol");
    }
}

ml_params! {
    OneVsRestModel {
        classifier -> Option<&Classifier> = |this| this.classifier.as_ref() => "classifier";
        set_features_col(value: &str) => "featuresCol", set_param_string;
        features_col -> Option<&str> = |this| this.params.string_opt("featuresCol");
        label_col -> Option<&str> = |this| this.params.string_opt("labelCol") => "labelCol";
        set_prediction_col(value: &str) => "predictionCol", set_param_string;
        prediction_col -> Option<&str> = |this| this.params.string_opt("predictionCol");
        set_raw_prediction_col(value: &str) => "rawPredictionCol", set_param_string;
        raw_prediction_col -> Option<&str> = |this| this.params.string_opt("rawPredictionCol");
        weight_col -> Option<&str> = |this| this.params.string_opt("weightCol") => "weightCol";
    }
}

// ---------------------------------------------------------------------------------------------
// Persistence, as `OneVsRestWriter`, `OneVsRestModelWriter` and their readers of PySpark.
// ---------------------------------------------------------------------------------------------

/// The defaults of the params of a OneVsRest, as JSON texts, in the order of PySpark's
/// `_defaultParamMap` of the estimator.
const ESTIMATOR_DEFAULTS: &[(&str, &str)] = &[
    ("parallelism", "1"),
    ("predictionCol", "\"prediction\""),
    ("featuresCol", "\"features\""),
    ("labelCol", "\"label\""),
    ("rawPredictionCol", "\"rawPrediction\""),
];

/// The defaults of the params of a OneVsRestModel, as JSON texts, in the order of PySpark's
/// `_defaultParamMap` of the model: the estimator's, but for `parallelism`, which a model has not.
const MODEL_DEFAULTS: &[(&str, &str)] = &[
    ("predictionCol", "\"prediction\""),
    ("featuresCol", "\"features\""),
    ("labelCol", "\"label\""),
    ("rawPredictionCol", "\"rawPrediction\""),
];

/// The JSON text of the literal of a param, as `json.dumps` writes its value.
fn expression_json(expr: &spark_connect_proto::Expression) -> Result<String> {
    use spark_connect_proto::expression::ExprType;
    match &expr.expr_type {
        Some(ExprType::Literal(literal)) => ml_value_json(&MlValue::from_literal(literal)?),
        _ => Err(SparkError::value_msg(
            "a param of a OneVsRest is no literal value",
        )),
    }
}

/// The JSON text of the `paramMap` of a OneVsRest or its model, as `extractJsonParams` writes it
/// (without the classifier): of each of `defaults`, in its order, the set value or the default,
/// and then the set `weightCol`, which has no default.
fn param_map_json(params: &Params, defaults: &[(&str, &str)]) -> Result<String> {
    let mut fields = Vec::with_capacity(defaults.len() + 1);
    for (name, default) in defaults {
        let value = match params.get_param(name) {
            Some(expr) => expression_json(expr)?,
            None => default.to_string(),
        };
        fields.push((*name, value));
    }
    if let Some(expr) = params.get_param("weightCol") {
        fields.push(("weightCol", expression_json(expr)?));
    }
    Ok(json_object(&fields))
}

/// The JSON text of the `defaultParamMap` of a OneVsRest or its model: of `defaults`.
fn default_param_map_json(defaults: &[(&str, &str)]) -> String {
    let fields: Vec<(&str, String)> = defaults
        .iter()
        .map(|(name, value)| (*name, value.to_string()))
        .collect();
    json_object(&fields)
}

/// The save of a OneVsRest (its `models` are `None`) or of its model (of `models`), as
/// `_OneVsRestSharedReadWrite.saveImpl`: the metadata of its params, without the classifier, which
/// the classifier's own writer saves at `classifier`; a model also writes `numClasses` in its
/// metadata, and each of its models at `model_<index>`.
struct OneVsRestSave {
    class: &'static str,
    uid: String,
    params: Params,
    defaults: &'static [(&'static str, &'static str)],
    classifier: Option<Classifier>,
    models: Option<Vec<Box<dyn Model>>>,
}

impl MetaSave for OneVsRestSave {
    fn name(&self) -> String {
        self.uid.clone()
    }

    fn save_meta(
        &self,
        session: &SparkSession,
        path: &str,
        _options: &HashMap<String, String>,
    ) -> Result<()> {
        // As `validateParams`, before anything is written: the classifier and each model write.
        // An unset classifier raises PySpark's KeyError of the param, of `getClassifier`.
        let classifier = self
            .classifier
            .as_ref()
            .ok_or_else(|| classifier_unset(&self.uid))?
            .estimator()
            .write();
        let model_writers = self
            .models
            .as_ref()
            .map(|models| {
                models
                    .iter()
                    .map(|model| model.write())
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        let mut metadata = Metadata::new(
            self.class,
            &self.uid,
            &session.version()?,
            param_map_json(&self.params, self.defaults)?,
            default_param_map_json(self.defaults),
        );
        if let Some(models) = &self.models {
            metadata
                .extra
                .push(("numClasses".to_string(), models.len().to_string()));
        }
        save_metadata(session, path, &metadata.to_json())?;
        classifier
            .session(session)
            .save(&join_path(path, "classifier"))?;
        for (index, writer) in model_writers.into_iter().flatten().enumerate() {
            writer
                .session(session)
                .save(&join_path(path, &format!("model_{index}")))?;
        }
        Ok(())
    }
}

/// The typed classifier of the operator `operator` of the params `params`, which a load of the
/// classifier's own format reads: one of the native binary classifiers that OneVsRest fits.
fn typed_classifier(operator: MlOperator, params: Params) -> Result<Classifier> {
    let name = operator.name.clone();
    let classifier: Classifier = match name.as_str() {
        "org.apache.spark.ml.classification.LogisticRegression" => {
            LogisticRegression { operator, params }.into()
        }
        "org.apache.spark.ml.classification.LinearSVC" => LinearSVC { operator, params }.into(),
        "org.apache.spark.ml.classification.DecisionTreeClassifier" => {
            DecisionTreeClassifier { operator, params }.into()
        }
        "org.apache.spark.ml.classification.RandomForestClassifier" => {
            RandomForestClassifier { operator, params }.into()
        }
        "org.apache.spark.ml.classification.GBTClassifier" => {
            GBTClassifier { operator, params }.into()
        }
        "org.apache.spark.ml.classification.NaiveBayes" => NaiveBayes { operator, params }.into(),
        "org.apache.spark.ml.classification.FMClassifier" => {
            FMClassifier { operator, params }.into()
        }
        "org.apache.spark.ml.classification.MultilayerPerceptronClassifier" => {
            MultilayerPerceptronClassifier { operator, params }.into()
        }
        other => {
            return Err(SparkError::value_msg(format!(
                "the classifier {other} is no native binary classifier that OneVsRest fits"
            )))
        }
    };
    Ok(classifier)
}

/// The classifier saved at `<path>/classifier`, of its own format, as
/// `_OneVsRestSharedReadWrite.loadClassifier` loads it.
fn load_classifier(session: &SparkSession, path: &str) -> Result<Classifier> {
    match load_stage(session, &join_path(path, "classifier"))? {
        PipelineStage::Estimator(estimator) => {
            typed_classifier(estimator.operator().clone(), estimator.params().clone())
        }
        other => Err(SparkError::value_msg(format!(
            "the classifier of {path} is no estimator: {other:?}"
        ))),
    }
}

/// The params of the `paramMap` of the metadata `metadata`, set as `getAndSetParams` sets them,
/// without the classifier.
fn read_params(metadata: &serde_json::Value) -> Result<Params> {
    let map = metadata_item(metadata, "paramMap")?
        .as_object()
        .ok_or_else(|| SparkError::value_msg("the paramMap of the metadata is no object"))?;
    let mut params = Params::new();
    for (name, value) in map {
        if name != "classifier" {
            params = params.set_param_literal(name, json_to_ml_value(value).to_literal()?);
        }
    }
    Ok(params)
}

impl OneVsRest {
    /// The writer of the estimator in PySpark's Python format, as `OneVsRestWriter`.
    pub(crate) fn writer(&self) -> MlWriter {
        MlWriter::meta(Arc::new(OneVsRestSave {
            class: ONE_VS_REST_CLASS,
            uid: self.operator.uid.clone(),
            params: self.params.clone(),
            defaults: ESTIMATOR_DEFAULTS,
            classifier: self.classifier.clone(),
            models: None,
        }))
    }

    /// Load the estimator saved at `path`, as `OneVsRestReader.load`: its uid, its params and its
    /// classifier. As PySpark's reader, it loads metadata of any class (`loadMetadata` of no
    /// expected class): of PySpark's Python format, and of the JVM's class name, as a classic
    /// `JavaMLWriter` (and Scala's writer) saves a OneVsRest of a Java classifier, of the same
    /// layout.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let metadata = load_python_metadata(session, path)?;
        Ok(Self {
            operator: MlOperator::with_uid(
                "org.apache.spark.ml.classification.OneVsRest",
                metadata_str(&metadata, "uid")?,
                OperatorType::Estimator,
            ),
            params: read_params(&metadata)?,
            classifier: Some(load_classifier(session, path)?),
        })
    }
}

impl OneVsRestModel {
    /// The writer of the model in PySpark's Python format, as `OneVsRestModelWriter`.
    pub(crate) fn writer(&self) -> MlWriter {
        MlWriter::meta(Arc::new(OneVsRestSave {
            class: ONE_VS_REST_MODEL_CLASS,
            uid: self.operator.uid.clone(),
            params: self.params.clone(),
            defaults: MODEL_DEFAULTS,
            classifier: self.classifier.clone(),
            models: Some(self.models.iter().map(|model| model.clone_box()).collect()),
        }))
    }

    /// The models of the classes, as the stages that they are (`models` of PySpark's model), for
    /// the uids of a validator's nested stages.
    pub(crate) fn stage_models(&self) -> &[Box<dyn Model>] {
        &self.models
    }

    /// Load the model saved at `path`, as `OneVsRestModelReader.load`: its classifier, its
    /// `numClasses` models, and `OneVsRestModel(models)._resetUid(uid)` of the classifier and the
    /// params of its metadata. As PySpark's reader, it loads metadata of any class (`loadMetadata`
    /// of no expected class): of PySpark's Python format, and of the JVM's class name, as a
    /// classic `JavaMLWriter` (and Scala's writer) saves a OneVsRestModel of Java models, of the
    /// same layout.
    pub fn load(session: &SparkSession, path: &str) -> Result<Self> {
        let metadata = load_python_metadata(session, path)?;
        let classifier = load_classifier(session, path)?;
        let count = metadata_item(&metadata, "numClasses")?
            .as_u64()
            .ok_or_else(|| SparkError::value_msg("numClasses of the metadata is no int"))?;
        let mut models = Vec::with_capacity(count as usize);
        for index in 0..count {
            match load_stage(session, &join_path(path, &format!("model_{index}")))? {
                PipelineStage::Model(model) => models.push(model),
                other => {
                    return Err(SparkError::value_msg(format!(
                        "the model_{index} of {path} is no model: {other:?}"
                    )))
                }
            }
        }
        let mut model = Self::new(session, models).set_classifier(classifier);
        model.operator.uid = metadata_str(&metadata, "uid")?.to_string();
        model.params = read_params(&metadata)?;
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tests::offline_session;
    use crate::ml::{Estimator, ParamMap};

    #[test]
    fn the_param_maps_are_pysparks_defaults_in_their_order_then_the_set_weight() {
        assert_eq!(
            param_map_json(&Params::new(), ESTIMATOR_DEFAULTS).unwrap(),
            "{\"parallelism\":1,\"predictionCol\":\"prediction\",\"featuresCol\":\"features\",\
             \"labelCol\":\"label\",\"rawPredictionCol\":\"rawPrediction\"}"
        );
        assert_eq!(
            default_param_map_json(ESTIMATOR_DEFAULTS),
            param_map_json(&Params::new(), ESTIMATOR_DEFAULTS).unwrap()
        );
        // A set param replaces its default in its place, and a set weight comes after them all.
        let params = Params::new()
            .set_param_int32("parallelism", 3)
            .set_param_string("weightCol", "w");
        let json = param_map_json(&params, ESTIMATOR_DEFAULTS).unwrap();
        assert!(
            json.starts_with("{\"parallelism\":3,\"predictionCol\""),
            "{json}"
        );
        assert!(json.ends_with(",\"weightCol\":\"w\"}"), "{json}");
        // A null weight is written as null, and a model has no parallelism.
        let params = Params::new()
            .set_param_null("weightCol")
            .set_param_int32("parallelism", 3);
        let json = param_map_json(&params, MODEL_DEFAULTS).unwrap();
        assert_eq!(
            json,
            "{\"predictionCol\":\"prediction\",\"featuresCol\":\"features\",\
             \"labelCol\":\"label\",\"rawPredictionCol\":\"rawPrediction\",\
             \"weightCol\":null}"
        );
    }

    #[test]
    fn the_class_count_is_pythons_int_of_the_max_label() {
        // The values and the messages of Python 3.11's `int` of the same values, as PySpark's
        // `OneVsRest._fit` takes `int(max) + 1` of the max label that it collects.
        let int = |value: Value| python_int(&value).map_err(|e| (e.kind, e.to_string()));
        let decimal = |text: &str| Value::Decimal {
            value: text.into(),
            precision: None,
            scale: None,
        };
        for (value, expected) in [
            (Value::Bool(true), 1),
            (Value::Byte(-7), -7),
            (Value::Integer(3), 3),
            (Value::Long(i64::MAX), i128::from(i64::MAX)),
            (Value::Double(2.9), 2),
            (Value::Double(-2.9), -2),
            (Value::Double(-0.5), 0),
            (Value::Float(9.5), 9),
            (Value::String("10".into()), 10),
            (Value::String(" 9 ".into()), 9),
            (Value::String("+5".into()), 5),
            (Value::String("-0".into()), 0),
            (Value::String("1_000".into()), 1000),
            (Value::String("007".into()), 7),
            (Value::String("\u{a0}1\u{3000}".into()), 1),
            (Value::String("1\u{b}".into()), 1),
            (Value::Binary(b" 3 ".to_vec()), 3),
            (decimal("1.5"), 1),
            (decimal("-1.5"), -1),
            (decimal("-0.5"), 0),
            (decimal("1E+3"), 1000),
            (decimal("12.5E1"), 125),
        ] {
            assert_eq!(int(value.clone()), Ok(expected), "{value:?}");
        }
        // A float beyond i128 is its bound, of which a fit fails as of any count beyond 2^63.
        assert_eq!(int(Value::Double(1e300)), Ok(i128::MAX));
        let invalid = |repr: &str| {
            Err((
                SparkErrorKind::BuiltinValueError,
                format!("invalid literal for int() with base 10: {repr}"),
            ))
        };
        for (text, repr) in [
            ("b", "'b'"),
            ("1.5", "'1.5'"),
            ("1__0", "'1__0'"),
            ("_1", "'_1'"),
            ("1_", "'1_'"),
            ("", "''"),
            (" ", "' '"),
            ("it's", "\"it's\""),
            ("a'b\"c", "'a\\'b\"c'"),
            ("x\ny", "'x\\ny'"),
            ("tab\there", "'tab\\there'"),
            ("\\", "'\\\\'"),
            ("\u{2028}x", "'\\u2028x'"),
            ("\u{7f}", "'\\x7f'"),
            ("\u{1c}7\u{1f}", "'\\x1c7\\x1f'"),
            ("é", "'é'"),
        ] {
            assert_eq!(int(Value::String(text.into())), invalid(repr), "{text:?}");
        }
        // The repr of the message is of 200 characters at most, as `%.200R`.
        let long = int(Value::String("x".repeat(300))).unwrap_err().1;
        assert_eq!(
            long,
            format!(
                "invalid literal for int() with base 10: '{}",
                "x".repeat(199)
            )
        );
        for (bytes, repr) in [
            (&b"b"[..], "b'b'"),
            (b"it's", "b\"it's\""),
            (b"\xff1", "b'\\xff1'"),
            (b"1\x00", "b'1\\x00'"),
            (b"\x1c5", "b'\\x1c5'"),
        ] {
            assert_eq!(
                int(Value::Binary(bytes.to_vec())),
                invalid(repr),
                "{bytes:?}"
            );
        }
        assert_eq!(
            int(Value::Double(f64::NAN)),
            Err((
                SparkErrorKind::BuiltinValueError,
                "cannot convert float NaN to integer".into()
            ))
        );
        for infinity in [f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                int(Value::Double(infinity)),
                Err((
                    SparkErrorKind::BuiltinOverflowError,
                    "cannot convert float infinity to integer".into()
                ))
            );
        }
        let type_error = |name: &str| {
            Err((
                SparkErrorKind::BuiltinTypeError,
                format!(
                    "int() argument must be a string, a bytes-like object or a real number, not \
                     '{name}'"
                ),
            ))
        };
        for (value, name) in [
            (Value::Null, "NoneType"),
            (Value::Date(0), "datetime.date"),
            (Value::Timestamp(0), "datetime.datetime"),
            (Value::TimestampNtz(0), "datetime.datetime"),
            (Value::Time(0), "datetime.time"),
            (Value::DayTimeInterval(0), "datetime.timedelta"),
            (Value::List(vec![Value::Integer(1)]), "list"),
            (Value::Map(Vec::new()), "dict"),
        ] {
            assert_eq!(int(value.clone()), type_error(name), "{value:?}");
        }
    }

    #[test]
    fn the_class_threads_are_pysparks_pool_of_its_list_of_the_class_tasks() {
        let threads = |classes: i128, parallelism| {
            class_threads(classes, parallelism).map_err(|e| e.to_string())
        };
        // `ThreadPool(processes=min(parallelism, numClasses))`.
        assert_eq!(threads(3, Some(1)), Ok(1));
        assert_eq!(threads(3, Some(2)), Ok(2));
        assert_eq!(threads(3, Some(i64::MAX)), Ok(3));
        let none = Err("Number of processes must be at least 1".to_string());
        assert_eq!(threads(3, Some(0)), none);
        assert_eq!(threads(3, Some(i64::MIN)), none);
        // A max label below -1 is a count of no class, and of no process.
        assert_eq!(threads(0, Some(4)), none);
        assert_eq!(threads(-5, Some(4)), none);
        assert_eq!(
            threads(3, None),
            Err("'<' not supported between instances of 'int' and 'NoneType'".to_string())
        );
        // `[trainSingleClass] * numClasses` of more items than an index holds, before the pool.
        assert_eq!(
            threads(i128::from(i64::MAX) + 1, None),
            Err("cannot fit 'int' into an index-sized integer".to_string())
        );
        assert!(threads(i128::from(i32::MAX) + 1, Some(1))
            .unwrap_err()
            .contains("do not fit in memory"));
        assert_eq!(threads(i128::from(i32::MAX), Some(1)), Ok(1));
    }

    #[test]
    fn the_classifier_of_a_metadata_is_one_of_the_native_binary_classifiers() {
        let operator = |name: &str| {
            MlOperator::with_uid(
                name,
                "LogisticRegression_0123456789ab",
                OperatorType::Estimator,
            )
        };
        let classifier = typed_classifier(
            operator("org.apache.spark.ml.classification.LogisticRegression"),
            Params::new(),
        )
        .unwrap();
        assert!(matches!(classifier, Classifier::LogisticRegression(_)));
        assert_eq!(
            classifier.estimator().operator().uid,
            "LogisticRegression_0123456789ab"
        );
        let error = typed_classifier(
            operator("org.apache.spark.ml.regression.GBTRegressor"),
            Params::new(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("no native binary classifier"),
            "{error}"
        );
    }

    #[test]
    fn a_param_map_of_a_one_vs_rest_sets_the_params_of_its_classifier() {
        // As `OneVsRest.copy(extra)`, which copies the classifier with `extra`.
        let classifier = LinearSVC::new();
        let uid = Estimator::operator(&classifier).uid.clone();
        let mut estimator = OneVsRest::new().set_classifier(classifier);
        let map = ParamMap::new().put(&uid, "maxIter", MlValue::Int(7));
        estimator.apply_param_map(&map).unwrap();
        let Some(classifier) = estimator.classifier() else {
            panic!("a classifier");
        };
        let value = classifier.estimator().params().get_param("maxIter");
        assert!(format!("{value:?}").contains("Integer(7)"), "{value:?}");
    }

    #[test]
    fn one_vs_rest_raises_pysparks_errors_of_no_classifier_and_a_null_label_before_requests() {
        // PySpark's `_fit` reads the classifier first, whose KeyError of the param an unset one
        // raises, and then `F.col(labelCol)` of its max query, of which a None label raises the
        // AttributeError of `endswith`: both before any request, of a session of no server. The
        // other params set to a null fail where PySpark's do, after the max query (see the e2e
        // tests).
        let session = offline_session();
        let df = session.range(1).unwrap();
        let mut unset = OneVsRest::new();
        let uid = Estimator::operator(&unset).uid.clone();
        let Err(error) = unset.fit(&df) else {
            panic!("a fit of no classifier");
        };
        assert_eq!(error.kind, SparkErrorKind::KeyError);
        assert_eq!(
            error.to_string(),
            format!("Param(parent='{uid}', name='classifier', doc='base binary classifier')")
        );
        let mut estimator = OneVsRest::new().set_classifier(LinearSVC::new());
        *estimator.params_mut() = Params::new().set_param_null("labelCol");
        let Err(error) = estimator.fit(&df) else {
            panic!("a fit of a null label");
        };
        assert_eq!(error.kind, SparkErrorKind::AttributeError);
        assert_eq!(
            error.to_string(),
            "'NoneType' object has no attribute 'endswith'"
        );
    }

    #[test]
    fn one_vs_rest_defaults_and_configured_getters() {
        let default = OneVsRest::new();
        assert_eq!(default.features_col(), "features");
        assert_eq!(default.label_col(), "label");
        assert_eq!(default.prediction_col(), "prediction");
        assert_eq!(default.raw_prediction_col(), "rawPrediction");
        assert_eq!(default.weight_col(), None);
        assert_eq!(default.parallelism(), 1);
        let configured = OneVsRest::new()
            .set_features_col("input")
            .set_label_col("target")
            .set_prediction_col("pred")
            .set_raw_prediction_col("scores")
            .set_weight_col("weight")
            .set_parallelism(3);
        assert_eq!(configured.features_col(), "input");
        assert_eq!(configured.label_col(), "target");
        assert_eq!(configured.prediction_col(), "pred");
        assert_eq!(configured.raw_prediction_col(), "scores");
        assert_eq!(configured.weight_col(), Some("weight"));
        assert_eq!(configured.parallelism(), 3);
    }

    #[test]
    fn one_vs_rest_reads_its_parallelism_of_either_int_width() {
        let ovr = OneVsRest::new();
        assert_eq!(ovr.parallelism_i64(), Some(1));
        let mut ovr = ovr.set_parallelism(3);
        assert_eq!(ovr.parallelism_i64(), Some(3));
        // The Python client narrows an int beyond 32 bits to a Long, which `parallelism` wraps.
        *ovr.params_mut() = ovr
            .params()
            .clone()
            .set_param_int_narrow("parallelism", 1 << 40);
        assert_eq!(ovr.parallelism_i64(), Some(1 << 40));
        *ovr.params_mut() = ovr.params().clone().set_param_null("parallelism");
        assert_eq!(ovr.parallelism_i64(), None);
    }
}
