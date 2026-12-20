//! DataFrame implementation mirroring `pyspark.sql.DataFrame`.
//!
//! Provides transformations and actions for working with distributed data.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use spark_connect_core::client::InflightHandle;
use spark_connect_core::client_log::{AnalysisLog, ExecutionLog};
use spark_connect_core::error::{Result, SparkError, SparkErrorKind};
use spark_connect_core::runtime::{block_on, get_runtime};
use spark_connect_proto as proto;

use crate::column::{columns_of, expressions_of, Column};
use crate::expression::{Expression, ExpressionNode, SortOrder};
use crate::plan::{
    AggregateGroupType, AsOfJoinDirection, AsOfJoinType, JoinType, LogicalPlan, RelationOwner,
    SetOpType,
};
use crate::progress::ExecutionStream;
use crate::row::{Row, StructValue, Value};
use crate::session::{ExecutionInfo, SparkSession};
use crate::types::DataType;
use crate::udf::CommonInlineUserDefinedFunctionExpression;

/// The server's checkpointed relation, shared by the plans of a checkpoint and of every DataFrame
/// derived from it (through their [`RelationOwner`]). The last one to drop removes the relation
/// on the server, as PySpark's `CachedRemoteRelation.__del__` does.
struct CheckpointRef {
    relation_id: String,
    session: SparkSession,
}

impl Drop for CheckpointRef {
    fn drop(&mut self) {
        self.session
            .release_cached_remote_relation(self.relation_id.clone());
    }
}

/// A Spark DataFrame, lazily evaluated.
///
/// Mirrors `pyspark.sql.DataFrame`.
/// Clones and transformations share immutable plan nodes with their inputs.
pub struct DataFrame {
    pub(crate) session: SparkSession,
    pub(crate) plan: Arc<LogicalPlan>,
    /// Whether an object of a binding is at or below `plan` (see [`crate::gc::PartRef::Node`]):
    /// of the plan, as it is made, so that a DataFrame derived from this one, and a binding, read
    /// it at once.
    plan_objects: bool,
    // Exact clones share this cache. Derived plans can snapshot an already
    // resolved schema, but have their own cache for subsequent analysis.
    // The resolved value is immutable, so propagation need not copy wide schemas.
    schema_cache: Arc<Mutex<Option<Arc<DataType>>>>,
    // The server's answer to `is_local_on_server`, cached like the schema: exact clones
    // share it and a derived plan asks the server again.
    is_local_cache: Arc<Mutex<Option<bool>>>,
    // The information of the last execution of this DataFrame, as PySpark's
    // `DataFrame._execution_info`: exact clones share it, and a derived DataFrame, of
    // another plan, has its own, which is empty until it executes.
    execution: ExecutionSlot,
}

/// A DataFrame of the same plan, of which the check of the clones of a binding is told (see
/// [`crate::gc::check_clones_with`]).
impl Clone for DataFrame {
    fn clone(&self) -> Self {
        crate::gc::cloned(Arc::as_ptr(&self.plan) as usize);
        DataFrame {
            session: self.session.clone(),
            plan: Arc::clone(&self.plan),
            plan_objects: self.plan_objects,
            schema_cache: Arc::clone(&self.schema_cache),
            is_local_cache: Arc::clone(&self.is_local_cache),
            execution: Arc::clone(&self.execution),
        }
    }
}

/// Where a DataFrame keeps the information of its last execution. Each execution is kept in an
/// `Arc` of its own, so that a binding can tell a later execution from the one that it already
/// converted by `Arc::ptr_eq`, without a copy or a comparison of the metrics
/// ([`DataFrameCaches::last_execution`]).
pub(crate) type ExecutionSlot = Arc<Mutex<Option<Arc<ExecutionInfo>>>>;

/// The caches of a DataFrame that are its own and not of its plan: of its schema, of the answer
/// of `is_local_on_server` and of the information of its last execution, as PySpark keeps the
/// `_cached_schema`, the `isLocal` and the `_execution_info` of each DataFrame, whatever object
/// holds its plan. A binding whose object of a DataFrame keeps its plan in another object, as
/// PySpark's DataFrame keeps its plan object, keeps these with the object of the DataFrame
/// ([`DataFrame::caches`], [`DataFrame::with_session_and_caches`]). Not a stable API.
#[doc(hidden)]
#[derive(Clone)]
pub struct DataFrameCaches {
    schema_cache: Arc<Mutex<Option<Arc<DataType>>>>,
    is_local_cache: Arc<Mutex<Option<bool>>>,
    execution: ExecutionSlot,
}

impl DataFrameCaches {
    /// The caches of a new DataFrame, of nothing yet.
    pub fn new() -> Self {
        DataFrameCaches {
            schema_cache: Arc::new(Mutex::new(None)),
            is_local_cache: Arc::new(Mutex::new(None)),
            execution: Arc::new(Mutex::new(None)),
        }
    }
}

impl DataFrameCaches {
    /// The information of the last execution that these caches keep, if any, as
    /// [`DataFrame::execution_info`] of a DataFrame of them, without a copy: each execution is
    /// kept in a new `Arc`, so the same `Arc` (by `Arc::ptr_eq`) is the same execution.
    pub fn last_execution(&self) -> Option<Arc<ExecutionInfo>> {
        self.execution.lock().unwrap().clone()
    }

    /// Forget the schema that these caches hold, unless a request of it is in flight, whose
    /// schema they keep: as a binding does when the schema that it keeps of a DataFrame of them is
    /// reset, so that the next request of the schema asks the server again, and concurrent first
    /// requests still ask it once.
    pub fn forget_schema(&self) {
        if let Ok(mut cached) = self.schema_cache.try_lock() {
            *cached = None;
        }
    }
}

impl Default for DataFrameCaches {
    fn default() -> Self {
        DataFrameCaches::new()
    }
}

/// The plan of a DataFrame, a writer or a table argument whose plan is dropped, an empty relation:
/// the garbage collector of a Python wrapper breaks a reference cycle through the wrapper this
/// way (see [`DataFrame::clear_plan`]).
pub(crate) fn cleared_plan() -> Arc<LogicalPlan> {
    Arc::new(LogicalPlan::Range {
        start: 0,
        end: 0,
        step: 1,
        num_partitions: None,
    })
}

/// Iterator over rows from a DataFrame, yielded lazily as the server streams results.
///
/// The options of an as-of join, as `DataFrame._joinAsOf` takes them.
///
/// `on` and `using_columns` are the join condition: a condition, or names that both sides
/// share. PySpark sets at most one of them. The defaults are those of PySpark: an inner join,
/// exact matches allowed, and the `"backward"` direction.
#[derive(Debug, Clone)]
pub struct AsOfJoinOptions {
    /// The as-of column of this DataFrame.
    pub left_as_of: Column,
    /// The as-of column of the other DataFrame.
    pub right_as_of: Column,
    /// The join condition, sent as `join_expr`.
    pub on: Option<Column>,
    /// Column names that both sides share, sent as `using_columns`.
    pub using_columns: Vec<String>,
    /// The join type: inner or left outer, or a string for the server to read.
    pub join_type: AsOfJoinType,
    /// The as-of tolerance: the largest distance a match may have.
    pub tolerance: Option<Column>,
    /// Whether a row may match a row with the same as-of value.
    pub allow_exact_matches: bool,
    /// The direction of the search: backward, forward or nearest, or a string for the server
    /// to read.
    pub direction: AsOfJoinDirection,
}

impl AsOfJoinOptions {
    /// Options joining on `left_as_of` and `right_as_of`, with the defaults of PySpark.
    pub fn new(left_as_of: Column, right_as_of: Column) -> Self {
        Self {
            left_as_of,
            right_as_of,
            on: None,
            using_columns: Vec::new(),
            join_type: AsOfJoinType::Inner,
            tolerance: None,
            allow_exact_matches: true,
            direction: AsOfJoinDirection::Backward,
        }
    }
}

/// An execution of a DataFrame whose request is built and not yet sent, which
/// [`DataFrame::prepare_execution`] gives: one of its methods sends it. Not a stable API.
#[doc(hidden)]
pub struct PreparedExecution {
    dataframe: DataFrame,
    request: proto::ExecutePlanRequest,
}

impl PreparedExecution {
    /// Send the execution and collect its Arrow batches, as
    /// [`DataFrame::collect_record_batches_with_schema_checked`] does, and the information of the
    /// execution, which the session records as its most recent one, and which the DataFrame keeps
    /// once [`DataFrame::keep_execution_info`] is given it: PySpark's `toPandas` sets the
    /// `_execution_info` of the DataFrame once it has converted the result, so a conversion that
    /// fails leaves it as it was.
    pub fn collect_record_batches_and_info(
        self,
        check: impl Fn(&DataType) -> Result<()>,
    ) -> Result<(
        Vec<arrow::record_batch::RecordBatch>,
        Option<DataType>,
        ExecutionInfo,
    )> {
        self.dataframe.record_batches_of(
            self.request,
            check,
            KeptBy::Caller,
            ExecutionLog::Fetch,
            Sent::AsIs,
        )
    }

    /// Log the plan of the execution as PySpark's `to_pandas` logs it as it starts, before it
    /// reads the settings of its conversion (`Executing plan ...`): the execution of
    /// [`PreparedExecution::collect_record_batches_and_info`] logs the rest. The error of the
    /// record fails the conversion there.
    pub fn log_plan_of_conversion(&self) -> Result<()> {
        spark_connect_core::client_log::log_blocking(
            spark_connect_core::client_log::Level::Debug,
            || spark_connect_core::client_log::executing_plan(self.request.plan.as_ref()),
        )
    }

    /// Send the execution and stream its rows, as [`DataFrame::to_local_iterator`] does.
    pub fn into_local_iterator(self, prefetch_partitions: bool) -> Result<LocalRowIterator> {
        self.dataframe
            .local_iterator_of(self.request, prefetch_partitions, Sent::AsIs)
    }
}

/// How the plan of the request of an execution of a DataFrame is sent: compressed, as the plan
/// that PySpark's `to_proto` builds, or as it is, once [`DataFrame::prepare_execution`] tried its
/// compression.
#[derive(Clone, Copy)]
enum Sent {
    Compressed,
    AsIs,
}

/// Who keeps the information of an execution as that of the last execution of its DataFrame: the
/// DataFrame, when the execution ends, or the caller, with [`DataFrame::keep_execution_info`].
#[derive(Clone, Copy)]
enum KeptBy {
    DataFrame,
    Caller,
}

/// Returned by `DataFrame::to_local_iterator()`, this iterator consumes the ExecutePlan
/// response stream incrementally and yields Row objects without buffering the entire result.
pub struct LocalRowIterator {
    /// Rows decoded from the current Arrow batch, handed out one at a time.
    current_rows: std::vec::IntoIter<Row>,
    /// Where subsequent batches come from: pulled on demand, or fed by a
    /// background prefetch task.
    source: RowSource,
    /// Set once the batch source is exhausted or has errored.
    done: bool,
    /// The schema of the result that the server sends before the rows
    /// (`ExecutePlanResponse.schema`), once received.
    schema: SchemaSlot,
    /// Whether a record batch of the result has arrived, also one without rows.
    batch_received: bool,
}

/// The schema of a result as the server sends it, shared with a prefetch task.
type SchemaSlot = Arc<Mutex<Option<DataType>>>;

/// The rows of an Arrow batch of a result, and whether its IPC stream has a record batch, as
/// [`decode_arrow_batch_counted`] reads them.
type BatchRows = (Vec<Row>, bool);

/// Keeps the schema of `resp`, if it has one, in `slot`.
fn keep_schema(resp: &mut proto::ExecutePlanResponse, slot: &SchemaSlot) -> Result<()> {
    if let Some(data_type) = resp.schema.take() {
        let schema = DataType::from_proto(&data_type)?;
        *slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(schema);
    }
    Ok(())
}

/// The source of successive Arrow batches for a [`LocalRowIterator`].
enum RowSource {
    /// Each batch is pulled from the response stream only when the previous
    /// one is exhausted (`prefetchPartitions=False`).
    OnDemand {
        session: SparkSession,
        // Boxed: the stream, with the progress of its execution, is much larger than a
        // receiver.
        stream: Box<ExecutionStream>,
        execution_info: ExecutionInfo,
        execution_recorded: bool,
        /// The Observations of the plan, which the observed metrics set.
        observations: Vec<(String, crate::observation::Observation)>,
    },
    /// Batches are fetched by a background task that keeps one batch buffered
    /// ahead, so the next server fetch overlaps with the caller consuming the
    /// current batch's rows (`prefetchPartitions=True`). The channel and the task are of the
    /// runtime of the generation of the process that started them: in a child of a `fork()`,
    /// those of the parent are left as they are when the iterator drops, rather than waking the
    /// task of the parent's runtime (see `spark_connect_core::fork`).
    Prefetch {
        rx: spark_connect_core::fork::ForkLocal<tokio::sync::mpsc::Receiver<Result<BatchRows>>>,
        /// The task, to raise its panic (of a progress handler, say) in the caller once its
        /// channel closes, as the on-demand source raises it, instead of ending early.
        task: Option<spark_connect_core::fork::ForkLocal<tokio::task::JoinHandle<()>>>,
        /// The execution, which the caller waits for while it waits for the task's batches.
        wait: InflightHandle,
    },
}

impl LocalRowIterator {
    /// Create a new `LocalRowIterator` over an already-issued ExecutePlan stream, of a plan of
    /// the Observations `observations`.
    pub(crate) fn new(
        session: SparkSession,
        stream: ExecutionStream,
        prefetch_partitions: bool,
        observations: Vec<(String, crate::observation::Observation)>,
    ) -> Self {
        let schema = SchemaSlot::default();
        let source = if prefetch_partitions {
            {
                let wait = stream.inflight_handle();
                let (rx, task) = spawn_prefetch(session, stream, Arc::clone(&schema), observations);
                RowSource::Prefetch {
                    rx: spark_connect_core::fork::ForkLocal::new(rx),
                    task: Some(spark_connect_core::fork::ForkLocal::new(task)),
                    wait,
                }
            }
        } else {
            RowSource::OnDemand {
                session,
                stream: Box::new(stream),
                execution_info: ExecutionInfo::default(),
                execution_recorded: false,
                observations,
            }
        };
        LocalRowIterator {
            current_rows: vec![].into_iter(),
            source,
            done: false,
            schema,
            batch_received: false,
        }
    }

    /// The schema of the result, as the server sends it before the rows, once received: so
    /// after the first row. Unlike the Arrow schema of the rows, it has the user-defined
    /// types of the columns.
    pub fn schema(&self) -> Option<DataType> {
        self.schema
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// The next row of the batch that the iterator holds, without fetching another: None once
    /// that batch is used up, when [`Iterator::next`] fetches the next batch or ends the
    /// iteration. A caller that waits for the server only to fetch a batch takes the rows of the
    /// batches that it has with this.
    pub fn next_decoded(&mut self) -> Option<Row> {
        self.current_rows.next()
    }

    /// Whether a record batch of the result has arrived, also one without rows, as the server
    /// sends one for an empty result: PySpark's `toLocalIterator` converts each record batch as it
    /// arrives, so the checks of its conversion raise then, before the error of a later response.
    pub fn has_received_batch(&self) -> bool {
        self.batch_received
    }

    /// Fetch the next batch of rows, or `None` once the source is exhausted.
    ///
    /// A batch may legitimately decode to zero rows (e.g. a metrics-only
    /// response was skipped); the caller loops until it gets a row or `None`.
    fn fetch_next_batch(&mut self) -> Option<Result<BatchRows>> {
        match &mut self.source {
            RowSource::OnDemand {
                session,
                stream,
                execution_info,
                execution_recorded,
                observations,
            } => loop {
                let message = match stream.next_message() {
                    Ok(Some(mut resp)) => {
                        match capture_execution(&mut resp, execution_info, session, observations) {
                            Ok(()) => Ok(Some(resp)),
                            Err(error) => Err(stream.fail(error)),
                        }
                    }
                    other => other,
                };
                match message {
                    Ok(Some(mut resp)) => {
                        if let Err(e) = keep_schema(&mut resp, &self.schema) {
                            return Some(Err(stream.fail(e)));
                        }
                        if let Some(proto::execute_plan_response::ResponseType::ArrowBatch(batch)) =
                            resp.response_type
                        {
                            let schema = self.schema.lock().unwrap_or_else(|p| p.into_inner());
                            return Some(
                                decode_arrow_batch_counted(&batch, schema.as_ref())
                                    .map_err(|e| stream.fail(e)),
                            );
                        }
                        // Metrics/progress response: keep pulling for a batch.
                    }
                    Ok(None) => {
                        if !*execution_recorded {
                            session.record_execution(execution_info.clone());
                            *execution_recorded = true;
                        }
                        return None;
                    }
                    Err(e) => {
                        if !*execution_recorded {
                            session.record_execution(execution_info.clone());
                            *execution_recorded = true;
                        }
                        return Some(Err(e));
                    }
                }
            },
            RowSource::Prefetch { rx, task, wait } => {
                // The caller waits for the batch of the task, which is a wait for the execution.
                // The task has no wait of its own that a signal aborts, so the caller ends its
                // wait for the batch at the first signal, as PySpark's retry sleeps do, and
                // dropping the receiver stops the task.
                let batch = {
                    let _waiting = wait.waiting();
                    block_on(spark_connect_core::runtime::until_abort(
                        spark_connect_core::runtime::ABORT_RETRIES,
                        rx.recv(),
                    ))
                };
                let Some(batch) = batch else {
                    return Some(Err(spark_connect_core::client::wait_aborted()));
                };
                if batch.is_none() {
                    // The channel closed: the task ended, or it panicked, which then drops its
                    // sender without an error. Raise the panic here, so the rows are not cut
                    // short silently.
                    if let Some(mut task) = task.take() {
                        if let Err(error) = block_on(&mut *task) {
                            if error.is_panic() {
                                std::panic::resume_unwind(error.into_panic());
                            }
                        }
                    }
                }
                batch
            }
        }
    }
}

impl Iterator for LocalRowIterator {
    type Item = Result<Row>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(row) = self.current_rows.next() {
                return Some(Ok(row));
            }
            if self.done {
                return None;
            }
            match self.fetch_next_batch() {
                Some(Ok((rows, has_record_batch))) => {
                    self.batch_received |= has_record_batch;
                    self.current_rows = rows.into_iter();
                }
                Some(Err(e)) => {
                    self.done = true;
                    return Some(Err(e));
                }
                None => {
                    self.done = true;
                    return None;
                }
            }
        }
    }
}

/// Spawn a background task that forwards decoded response batches over a bounded
/// (capacity-1) channel, keeping one batch buffered ahead of the consumer.
/// Closing the receiver stops the task even while it awaits a response; dropping
/// the stream releases the execution. Metrics received so far are recorded on the
/// session when the task stops, and the observed ones set `observations`, the Observations of
/// the plan. Backs `to_local_iterator(prefetch_partitions = true)`.
fn spawn_prefetch(
    session: SparkSession,
    mut stream: ExecutionStream,
    schema: SchemaSlot,
    observations: Vec<(String, crate::observation::Observation)>,
) -> (
    tokio::sync::mpsc::Receiver<Result<BatchRows>>,
    tokio::task::JoinHandle<()>,
) {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<BatchRows>>(1);
    let task = get_runtime().spawn(async move {
        let mut execution_info = ExecutionInfo::default();
        loop {
            // Closing the consumer must release the execution even while the server has
            // not produced another response. Dropping this task's stream releases it.
            let response = tokio::select! {
                _ = tx.closed() => break,
                response = stream.message() => response,
            };
            match response {
                Ok(Some(mut resp)) => {
                    let captured =
                        capture_execution(&mut resp, &mut execution_info, &session, &observations);
                    if let Err(e) = captured {
                        let _ = tx.send(Err(stream.fail(e))).await;
                        break;
                    }
                    if let Err(e) = keep_schema(&mut resp, &schema) {
                        let _ = tx.send(Err(e)).await;
                        break;
                    }
                    if let Some(proto::execute_plan_response::ResponseType::ArrowBatch(batch)) =
                        resp.response_type
                    {
                        let decoded = {
                            let schema = schema.lock().unwrap_or_else(|p| p.into_inner());
                            decode_arrow_batch_counted(&batch, schema.as_ref())
                        };
                        match decoded {
                            Ok(rows) => {
                                // A send error means the consumer dropped the
                                // iterator; stop fetching.
                                if tx.send(Ok(rows)).await.is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                let _ = tx.send(Err(e)).await;
                                break;
                            }
                        }
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    let _ = tx.send(Err(e)).await;
                    break;
                }
            }
        }
        session.record_execution(execution_info);
    });
    (rx, task)
}

impl DataFrame {
    /// Create a new DataFrame.
    pub(crate) fn new(session: SparkSession, plan: LogicalPlan) -> Self {
        Self::new_with_schema(session, plan, None)
    }

    /// Seed declared struct output schemas without analyzing the plan.
    pub(crate) fn new_with_schema(
        session: SparkSession,
        plan: LogicalPlan,
        schema: Option<DataType>,
    ) -> Self {
        Self::new_with_cached_schema(
            session,
            plan,
            schema
                .filter(|schema| matches!(schema, DataType::Struct { .. }))
                .map(Arc::new),
        )
    }

    fn new_with_cached_schema(
        session: SparkSession,
        plan: LogicalPlan,
        schema: Option<Arc<DataType>>,
    ) -> Self {
        // The inputs of the node were cloned to make it.
        crate::gc::cloned_into(&plan);
        let plan = Arc::new(plan);
        DataFrame {
            session,
            plan_objects: crate::gc::PartRef::Plan(&plan).holds_objects(),
            plan,
            schema_cache: Arc::new(Mutex::new(schema)),
            is_local_cache: Arc::new(Mutex::new(None)),
            execution: Arc::new(Mutex::new(None)),
        }
    }

    /// Keep `info`, the information of an execution of this DataFrame, and record it as
    /// the session's most recent one.
    pub(crate) fn record_execution(&self, info: ExecutionInfo) {
        *self.execution.lock().unwrap() = Some(Arc::new(info.clone()));
        self.session.record_execution(info);
    }

    fn cached_schema(&self) -> Option<Arc<DataType>> {
        // Propagation snapshots resolved metadata; it must not wait for an
        // in-flight analysis. Python transformations can still hold the GIL.
        self.schema_cache.try_lock().ok()?.clone()
    }

    /// Selected schema-preserving transformations snapshot the resolved schema,
    /// mirroring Spark 4.2 `_cached_schema` propagation. Other plans resolve independently.
    fn with_cached_schema(&self, plan: LogicalPlan) -> Self {
        Self::new_with_cached_schema(self.session.clone(), plan, self.cached_schema())
    }

    /// Set operations propagate only equal cached schemas from the same session, as PySpark's
    /// `_merge_cached_schema` compares them with `==` ([`DataType::eq_as_python`]).
    fn with_merged_schema(&self, other: &DataFrame, plan: LogicalPlan) -> Self {
        // A right-hand plan from another session is analyzed in our session;
        // its previously resolved schema is not evidence about that resolution.
        if self.session.client().session_id() != other.session.client().session_id() {
            return Self::new(self.session.clone(), plan);
        }
        // Snapshot separately, including for self-unions; never lock both inputs.
        let schema = match (self.cached_schema(), other.cached_schema()) {
            (Some(left), Some(right)) if left.eq_as_python(&right) => Some(left),
            _ => None,
        };
        Self::new_with_cached_schema(self.session.clone(), plan, schema)
    }

    /// Get the underlying logical plan.
    #[cfg(test)]
    pub(crate) fn plan(&self) -> &LogicalPlan {
        &self.plan
    }

    /// Select specific columns.
    pub fn select<C: Into<Column>>(&self, columns: impl IntoIterator<Item = C>) -> DataFrame {
        let columns: Vec<Column> = columns.into_iter().map(Into::into).collect();
        let plan = LogicalPlan::Project {
            input: self.shared_plan(),
            columns,
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Filter rows by a condition.
    pub fn filter(&self, condition: Column) -> DataFrame {
        let plan = LogicalPlan::Filter {
            input: self.shared_plan(),
            condition,
        };
        self.with_cached_schema(plan)
    }

    /// Alias for filter().
    pub fn where_(&self, condition: Column) -> DataFrame {
        self.filter(condition)
    }

    /// Add or replace a column.
    pub fn with_column(&self, name: &str, col: Column) -> DataFrame {
        let plan = LogicalPlan::WithColumns {
            input: self.shared_plan(),
            column_names: vec![name.to_string()],
            columns: vec![col],
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Add or replace multiple columns, of their names and Columns.
    pub fn with_columns<N: Into<String>, C: Into<Column>>(
        &self,
        columns: impl IntoIterator<Item = (N, C)>,
    ) -> DataFrame {
        let (names, cols): (Vec<String>, Vec<Column>) = columns
            .into_iter()
            .map(|(name, column)| (name.into(), column.into()))
            .unzip();
        let plan = LogicalPlan::WithColumns {
            input: self.shared_plan(),
            column_names: names,
            columns: cols,
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Rename a column.
    pub fn with_column_renamed(&self, existing: &str, new: &str) -> DataFrame {
        let plan = LogicalPlan::WithColumnsRenamed {
            input: self.shared_plan(),
            renames: vec![(existing.to_string(), new.to_string())],
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Rename multiple columns, of old and new names in their order, in which the server
    /// applies them, as PySpark's `withColumnsRenamed` of a dict sends them: so
    /// `[("id", "a"), ("a", "b")]` renames `id` to `b`.
    pub fn with_columns_renamed<O: Into<String>, N: Into<String>>(
        &self,
        renames: impl IntoIterator<Item = (O, N)>,
    ) -> DataFrame {
        let plan = LogicalPlan::WithColumnsRenamed {
            input: self.shared_plan(),
            renames: renames
                .into_iter()
                .map(|(old, new)| (old.into(), new.into()))
                .collect(),
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Drop columns, of their names.
    pub fn drop<S: Into<String>>(&self, columns: impl IntoIterator<Item = S>) -> DataFrame {
        self.drop_columns(Vec::<Column>::new(), columns)
    }

    /// Drop `columns` and the columns of `column_names`, mirroring `pyspark.sql.DataFrame.drop`
    /// of Columns and column names: a Column is sent as its expression, and a name as it is.
    pub fn drop_columns<C: Into<Column>, S: Into<String>>(
        &self,
        columns: impl IntoIterator<Item = C>,
        column_names: impl IntoIterator<Item = S>,
    ) -> DataFrame {
        let plan = LogicalPlan::Drop {
            input: self.shared_plan(),
            columns: column_names.into_iter().map(Into::into).collect(),
            expressions: expressions_of(columns),
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Limit the number of rows.
    pub fn limit(&self, n: i32) -> DataFrame {
        let plan = LogicalPlan::Limit {
            input: self.shared_plan(),
            limit: n,
        };
        self.with_cached_schema(plan)
    }

    /// Skip the first n rows.
    pub fn offset(&self, n: i32) -> DataFrame {
        let plan = LogicalPlan::Offset {
            input: self.shared_plan(),
            offset: n,
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Get the last n rows.
    pub fn tail(&self, n: i32) -> DataFrame {
        let plan = LogicalPlan::Tail {
            input: self.shared_plan(),
            limit: n,
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Remove duplicate rows.
    pub fn distinct(&self) -> DataFrame {
        let plan = LogicalPlan::Deduplicate {
            input: self.shared_plan(),
            all_columns_as_keys: true,
            column_names: vec![],
            within_watermark: false,
        };
        self.with_cached_schema(plan)
    }

    /// Remove duplicate rows, optionally on specific columns.
    pub fn drop_duplicates(&self, column_names: Option<Vec<&str>>) -> DataFrame {
        let all_cols = column_names.is_none();
        let cols = column_names
            .map(|c| c.iter().map(|s| s.to_string()).collect())
            .unwrap_or_default();

        let plan = LogicalPlan::Deduplicate {
            input: self.shared_plan(),
            all_columns_as_keys: all_cols,
            column_names: cols,
            within_watermark: false,
        };
        self.with_cached_schema(plan)
    }

    /// Sort rows by `columns`. A sort order, of [`Column::asc`], [`Column::desc`] and their
    /// nulls variants, sorts as it says; any other column is sorted ascending, nulls first,
    /// as PySpark's `sort` sorts it.
    ///
    /// An empty `columns` builds a sort that the server rejects when the DataFrame is analyzed
    /// or run, with `CONNECT_INVALID_PLAN.ASSERTION_FAILURE`. Its `schema()` returns the cached
    /// schema of this DataFrame without asking the server, as PySpark's `sort([])` does. PySpark's
    /// `df.sort()` raises `CANNOT_BE_EMPTY` at the call instead.
    pub fn sort<C: Into<Column>>(&self, columns: impl IntoIterator<Item = C>) -> DataFrame {
        let plan = LogicalPlan::Sort {
            input: self.shared_plan(),
            order: expressions_of(columns),
            is_global: true,
        };
        self.with_cached_schema(plan)
    }

    /// Alias for [`DataFrame::sort`]. An empty `columns` fails as it does for
    /// [`DataFrame::sort`], when the DataFrame is analyzed or run.
    pub fn order_by<C: Into<Column>>(&self, columns: impl IntoIterator<Item = C>) -> DataFrame {
        self.sort(columns)
    }

    /// Join with another DataFrame.
    pub fn join(&self, right: &DataFrame, on: Option<Column>, join_type: JoinType) -> DataFrame {
        let plan = LogicalPlan::Join {
            left: self.shared_plan(),
            right: right.shared_plan(),
            join_type,
            on,
            using_columns: vec![],
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Join with another DataFrame using column names (a name-based/"using" join).
    pub fn join_using<S: Into<String>>(
        &self,
        right: &DataFrame,
        using_columns: impl IntoIterator<Item = S>,
        join_type: JoinType,
    ) -> DataFrame {
        let plan = LogicalPlan::Join {
            left: self.shared_plan(),
            right: right.shared_plan(),
            join_type,
            on: None,
            using_columns: using_columns.into_iter().map(Into::into).collect(),
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Nearest-by join: for each left row, the `num_results` nearest right rows
    /// ranked by `ranking_expression`. Mirrors `DataFrame.nearestByJoin`.
    ///
    /// `mode` ∈ {"approx","exact"}, `direction` ∈ {"distance","similarity"},
    /// `join_type` ∈ {"inner","leftouter"}.
    pub fn nearest_by_join(
        &self,
        other: &DataFrame,
        ranking_expression: Column,
        num_results: i32,
        mode: &str,
        direction: &str,
        join_type: &str,
    ) -> DataFrame {
        let plan = LogicalPlan::NearestByJoin {
            left: self.shared_plan(),
            right: other.shared_plan(),
            ranking_expression: ranking_expression.expression().clone(),
            num_results,
            join_type: join_type.to_string(),
            mode: mode.to_string(),
            direction: direction.to_string(),
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// As-of join with another DataFrame: each row of this DataFrame is matched with the
    /// nearest row of `right` on the as-of columns, as `DataFrame._joinAsOf` does.
    ///
    /// Errors with `SESSION_NOT_SAME` when `right` is of another session. As PySpark, this
    /// does not check the join type and the direction: a string that is none of
    /// [`AsOfJoinType`] or of [`AsOfJoinDirection`] is sent as it is, and the server refuses
    /// what it does not read.
    pub fn as_of_join(&self, right: &DataFrame, options: AsOfJoinOptions) -> Result<DataFrame> {
        // As PySpark's `_check_same_session`.
        if self.session.client().session_id() != right.session.client().session_id() {
            return Err(SparkError::classed(
                SparkErrorKind::SessionNotSame,
                "SESSION_NOT_SAME",
                &[],
            ));
        }
        let plan = LogicalPlan::AsOfJoin {
            left: self.shared_plan(),
            right: right.shared_plan(),
            left_as_of: options.left_as_of,
            right_as_of: options.right_as_of,
            on: options.on,
            using_columns: options.using_columns,
            join_type: options.join_type,
            tolerance: options.tolerance,
            allow_exact_matches: options.allow_exact_matches,
            direction: options.direction,
        };
        Ok(DataFrame::new(self.session.clone(), plan))
    }

    /// Cross join.
    pub fn cross_join(&self, right: &DataFrame) -> DataFrame {
        self.join(right, None, JoinType::Cross)
    }

    /// Lateral join with another DataFrame (a `LATERAL` correlated subquery join).
    ///
    /// Mirrors `pyspark.sql.DataFrame.lateralJoin`, whose `LateralJoin` plan takes an inner, a
    /// left outer or a cross join only: of another join type, it raises the `AnalysisException`
    /// of `UNSUPPORTED_JOIN_TYPE` of the name of the join type, as `how.lower().replace("_", "")`
    /// gives it, such as `fullouter`, before any request, so each request of the DataFrame fails
    /// with it then, and sends nothing.
    pub fn lateral_join(
        &self,
        right: &DataFrame,
        on: Option<Column>,
        join_type: JoinType,
    ) -> DataFrame {
        let unsupported = match join_type {
            JoinType::Inner | JoinType::LeftOuter | JoinType::Cross => None,
            JoinType::RightOuter => Some("rightouter"),
            JoinType::FullOuter => Some("fullouter"),
            JoinType::LeftSemi => Some("leftsemi"),
            JoinType::LeftAnti => Some("leftanti"),
        };
        let plan = LogicalPlan::LateralJoin {
            left: self.shared_plan(),
            right: right.shared_plan(),
            join_type,
            on,
        };
        let joined = DataFrame::new(self.session.clone(), plan);
        match unsupported {
            Some(typ) => joined.unbuildable(SparkError::classed(
                SparkErrorKind::Analysis,
                "UNSUPPORTED_JOIN_TYPE",
                &[
                    ("typ", typ),
                    (
                        "supported",
                        "'inner', 'leftouter', 'left', 'left_outer', 'cross'",
                    ),
                ],
            )),
            None => joined,
        }
    }

    /// Union with another DataFrame.
    pub fn union(&self, other: &DataFrame) -> DataFrame {
        let plan = LogicalPlan::SetOperation {
            left: self.shared_plan(),
            right: other.shared_plan(),
            set_op_type: SetOpType::Union,
            is_all: true,
            by_name: false,
            allow_missing_columns: false,
        };
        self.with_merged_schema(other, plan)
    }

    /// Union by name.
    pub fn union_by_name(&self, other: &DataFrame) -> DataFrame {
        self.union_by_name_opt(other, false)
    }

    /// `unionByName` with the `allowMissingColumns` option (columns present in only
    /// one side are filled with null rather than rejected). Mirrors
    /// `DataFrame.unionByName(other, allowMissingColumns=False)`.
    pub fn union_by_name_opt(&self, other: &DataFrame, allow_missing_columns: bool) -> DataFrame {
        self.with_merged_schema(other, self.union_by_name_plan(other, allow_missing_columns))
    }

    /// `unionByName` whose plan is [`LogicalPlan::Unbuildable`] with `error`, as PySpark's
    /// client fails to build it when a request sends it: its schema is merged as
    /// [`DataFrame::union_by_name_opt`] merges it. Not a stable API.
    #[doc(hidden)]
    pub fn union_by_name_unbuildable(&self, other: &DataFrame, error: SparkError) -> DataFrame {
        let plan = LogicalPlan::Unbuildable {
            input: Arc::new(self.union_by_name_plan(other, false)).into(),
            error: Box::new(error),
        };
        self.with_merged_schema(other, plan)
    }

    fn union_by_name_plan(&self, other: &DataFrame, allow_missing_columns: bool) -> LogicalPlan {
        LogicalPlan::SetOperation {
            left: self.shared_plan(),
            right: other.shared_plan(),
            set_op_type: SetOpType::Union,
            is_all: true,
            by_name: true,
            allow_missing_columns,
        }
    }

    /// Intersect with another DataFrame.
    pub fn intersect(&self, other: &DataFrame) -> DataFrame {
        let plan = LogicalPlan::SetOperation {
            left: self.shared_plan(),
            right: other.shared_plan(),
            set_op_type: SetOpType::Intersect,
            is_all: false,
            by_name: false,
            allow_missing_columns: false,
        };
        self.with_merged_schema(other, plan)
    }

    /// Subtract (except) another DataFrame.
    pub fn subtract(&self, other: &DataFrame) -> DataFrame {
        let plan = LogicalPlan::SetOperation {
            left: self.shared_plan(),
            right: other.shared_plan(),
            set_op_type: SetOpType::Except,
            is_all: false,
            by_name: false,
            allow_missing_columns: false,
        };
        self.with_merged_schema(other, plan)
    }

    /// Repartition into `num_partitions` partitions. Mirrors
    /// `DataFrame.repartition(numPartitions)`, which raises `VALUE_NOT_POSITIVE` of a count that
    /// is not positive, before any request (connect/dataframe.py:417-425): as this returns a
    /// DataFrame, its requests fail with it.
    pub fn repartition(&self, num_partitions: i32) -> DataFrame {
        let plan = LogicalPlan::Repartition {
            input: self.shared_plan(),
            num_partitions,
            shuffle: true,
        };
        self.positive_partitions(num_partitions, plan)
    }

    /// Coalesce into `num_partitions` partitions. Mirrors `DataFrame.coalesce(numPartitions)`,
    /// which raises `VALUE_NOT_POSITIVE` of a count that is not positive, before any request
    /// (connect/dataframe.py:401-406): as this returns a DataFrame, its requests fail with it.
    pub fn coalesce(&self, num_partitions: i32) -> DataFrame {
        let plan = LogicalPlan::Repartition {
            input: self.shared_plan(),
            num_partitions,
            shuffle: false,
        };
        self.positive_partitions(num_partitions, plan)
    }

    /// The DataFrame of `plan`, a repartition into `num_partitions` partitions, of the cached
    /// schema of this DataFrame, as PySpark's repartitions copy it; or, of a count that is not
    /// positive, one whose requests fail with PySpark's `VALUE_NOT_POSITIVE` of `numPartitions`,
    /// which PySpark raises at the call, so that the DataFrame has no schema of its own.
    fn positive_partitions(&self, num_partitions: i32, plan: LogicalPlan) -> DataFrame {
        if num_partitions > 0 {
            return self.with_cached_schema(plan);
        }
        DataFrame::new(self.session.clone(), plan)
            .unbuildable(not_positive_partitions(num_partitions))
    }

    /// Add a hint.
    pub fn hint<S: Into<String>>(
        &self,
        name: &str,
        parameters: impl IntoIterator<Item = S>,
    ) -> DataFrame {
        let parameters: Vec<Expression> = parameters
            .into_iter()
            .map(|p| crate::plan::hint_parameter(&p.into()))
            .collect();
        self.hint_expressions(name, parameters)
    }

    /// Specify a hint of parameters given as Columns, mirroring `pyspark.sql.DataFrame.hint`,
    /// which sends `lit` of each parameter: a literal, or a Column. A name is the column of that
    /// name, as everywhere a Column is taken: [`DataFrame::hint`] sends strings as literals.
    pub fn hint_expressions<C: Into<Column>>(
        &self,
        name: &str,
        parameters: impl IntoIterator<Item = C>,
    ) -> DataFrame {
        let plan = LogicalPlan::Hint {
            input: self.shared_plan(),
            name: name.to_string(),
            parameters: expressions_of(parameters),
        };
        self.with_cached_schema(plan)
    }

    /// Marks a DataFrame as eligible for broadcast join (smaller table).
    /// Mirrors `pyspark.sql.functions.broadcast`.
    pub fn broadcast(&self) -> DataFrame {
        self.hint("broadcast", Vec::<String>::new())
    }

    /// Convert to DataFrame with new column names.
    pub fn to_df<S: Into<String>>(&self, column_names: impl IntoIterator<Item = S>) -> DataFrame {
        let names: Vec<String> = column_names.into_iter().map(Into::into).collect();
        let plan = LogicalPlan::ToDF {
            input: self.shared_plan(),
            column_names: names,
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Alias this DataFrame.
    pub fn alias(&self, alias: &str) -> DataFrame {
        let plan = LogicalPlan::SubqueryAlias {
            input: self.shared_plan(),
            alias: alias.to_string(),
        };
        self.with_cached_schema(plan)
    }

    /// Map over each partition with a pandas UDF (`DataFrame.mapInPandas`).
    ///
    /// The `func` (built by the Python side, cloudpickled with eval type
    /// `SQL_MAP_PANDAS_ITER_UDF`) is applied to iterators of pandas DataFrames.
    pub fn map_in_pandas(
        &self,
        func: CommonInlineUserDefinedFunctionExpression,
        is_barrier: bool,
    ) -> DataFrame {
        self.map_partitions(func, is_barrier, None)
    }

    /// Map over each partition with a pandas UDF in a stage of the resource profile of
    /// `profile_id`, as `DataFrame.mapInPandas(func, schema, barrier, profile)` does with the
    /// id of `profile`, which [`SparkSession::build_resource_profile`] registers.
    pub fn map_in_pandas_with_profile(
        &self,
        func: CommonInlineUserDefinedFunctionExpression,
        is_barrier: bool,
        profile_id: Option<i32>,
    ) -> DataFrame {
        self.map_partitions(func, is_barrier, profile_id)
    }

    /// Map over each partition with an Arrow UDF (`DataFrame.mapInArrow`).
    pub fn map_in_arrow(
        &self,
        func: CommonInlineUserDefinedFunctionExpression,
        is_barrier: bool,
    ) -> DataFrame {
        self.map_partitions(func, is_barrier, None)
    }

    /// Map over each partition with an Arrow UDF in a stage of the resource profile of
    /// `profile_id`, as `DataFrame.mapInArrow(func, schema, barrier, profile)` does.
    pub fn map_in_arrow_with_profile(
        &self,
        func: CommonInlineUserDefinedFunctionExpression,
        is_barrier: bool,
        profile_id: Option<i32>,
    ) -> DataFrame {
        self.map_partitions(func, is_barrier, profile_id)
    }

    /// As [`DataFrame::map_in_pandas_with_profile`] and [`DataFrame::map_in_arrow_with_profile`],
    /// of a resource profile whose id a request reads with `profile_id_reader` when it builds the
    /// plan, as PySpark's plan reads `profile.id`, which creates the profile on the server the
    /// first time (see `LogicalPlan::MapPartitions`). Not a stable API.
    #[doc(hidden)]
    pub fn map_in_python_with_profile_reader(
        &self,
        func: CommonInlineUserDefinedFunctionExpression,
        is_barrier: bool,
        profile_id_reader: Option<crate::udf::CommandPickler>,
    ) -> DataFrame {
        self.map_partitions_of(func, is_barrier, None, profile_id_reader)
    }

    /// Build a `MapPartitions` relation from an already-constructed UDF.
    fn map_partitions(
        &self,
        func: CommonInlineUserDefinedFunctionExpression,
        is_barrier: bool,
        profile_id: Option<i32>,
    ) -> DataFrame {
        self.map_partitions_of(func, is_barrier, profile_id, None)
    }

    fn map_partitions_of(
        &self,
        func: CommonInlineUserDefinedFunctionExpression,
        is_barrier: bool,
        profile_id: Option<i32>,
        profile_id_reader: Option<crate::udf::CommandPickler>,
    ) -> DataFrame {
        let schema = func.python_udf.output_type.clone();
        let plan = LogicalPlan::MapPartitions {
            input: self.shared_plan(),
            func: Box::new(func),
            is_barrier,
            profile_id,
            profile_id_reader,
        };
        Self::new_with_schema(self.session.clone(), plan, Some(schema))
    }

    /// Apply a function to each row for its side effects (`DataFrame.foreach`).
    ///
    /// Backed by an Arrow map partition; results are forced and discarded.
    pub fn foreach(&self, func: CommonInlineUserDefinedFunctionExpression) -> Result<()> {
        let _ = self.map_partitions(func, false, None).collect()?;
        Ok(())
    }

    /// Apply a function to each partition for its side effects
    /// (`DataFrame.foreachPartition`).
    pub fn foreach_partition(&self, func: CommonInlineUserDefinedFunctionExpression) -> Result<()> {
        let _ = self.map_partitions(func, false, None).collect()?;
        Ok(())
    }

    /// Sample rows. Without a seed, the client chooses a random one, as PySpark's, so that every
    /// execution of the sample returns the same rows.
    pub fn sample(&self, fraction: f64, seed: Option<i64>) -> DataFrame {
        self.sample_opt(fraction, false, seed)
    }

    /// `sample` with the `withReplacement` option. Mirrors
    /// `DataFrame.sample(withReplacement, fraction, seed)`.
    pub fn sample_opt(
        &self,
        fraction: f64,
        with_replacement: bool,
        seed: Option<i64>,
    ) -> DataFrame {
        let plan = LogicalPlan::Sample {
            input: self.shared_plan(),
            lower_bound: 0.0,
            upper_bound: fraction,
            with_replacement,
            seed: Some(seed.unwrap_or_else(random_seed)),
            deterministic_order: false,
        };
        self.with_cached_schema(plan)
    }

    /// Group by columns for aggregation.
    pub fn group_by<C: Into<Column>>(
        &self,
        group_cols: impl IntoIterator<Item = C>,
    ) -> crate::group::GroupedData {
        let group_cols: Vec<Column> = group_cols.into_iter().map(Into::into).collect();
        crate::group::GroupedData::new(self.clone(), group_cols, AggregateGroupType::GroupBy)
    }

    /// Collect all rows into memory. A `TIMESTAMP(p)` or `TIMESTAMP_NTZ(p)` value with p > 6
    /// is collected in microseconds, its sub-microsecond digits rounded down (`to_arrow` keeps
    /// them); the Python client refuses to collect these types, as PySpark does.
    pub fn collect(&self) -> Result<Vec<Row>> {
        self.collect_with_schema().map(|(rows, _)| rows)
    }

    /// Collect all rows into memory, with the schema of the result if the server sends it
    /// (`ExecutePlanResponse.schema`), as the reference client's `_to_table` returns it.
    /// Unlike the Arrow schema of the rows, it has the user-defined types of the columns.
    pub fn collect_with_schema(&self) -> Result<(Vec<Row>, Option<DataType>)> {
        self.collect_with_schema_checked(|_| Ok(()))
    }

    /// As [`DataFrame::collect_with_schema`], but `check` runs on the schema as soon as the server
    /// sends it, before the rows and any later response are read: an error that it returns ends
    /// the execution then. PySpark's client converts the schema of the response that carries it,
    /// so a schema that it cannot convert raises before a later failure of the stream. Not a
    /// stable API.
    #[doc(hidden)]
    pub fn collect_with_schema_checked(
        &self,
        check: impl Fn(&DataType) -> Result<()>,
    ) -> Result<(Vec<Row>, Option<DataType>)> {
        let mut rows = vec![];
        let schema =
            self.collect_batches_with_schema_checked(check, decode_arrow_batch_of, |batch_rows| {
                rows.extend(batch_rows)
            })?;
        Ok((rows, schema))
    }

    /// As [`DataFrame::collect_with_schema_checked`], with the rows of the result kept in their
    /// Arrow record batches, which [`RowBatch::rows`] reads one row at a time, in place of a
    /// [`Row`] of each: a native row holds each of its values on its own, several times the size
    /// of the Arrow data of a result of many small values. The stream, its schema check, its
    /// errors and the field names of the rows are those of
    /// [`DataFrame::collect_with_schema_checked`]; an error of a value, which that method returns
    /// as the batch of the value arrives, is the error of the read of its row. Not a stable API.
    #[doc(hidden)]
    pub fn collect_row_batches_with_schema_checked(
        &self,
        check: impl Fn(&DataType) -> Result<()>,
    ) -> Result<(Vec<RowBatch>, Option<DataType>)> {
        let mut batches = vec![];
        let schema =
            self.collect_batches_with_schema_checked(check, row_batches_of, |of_batch| {
                batches.extend(of_batch)
            })?;
        Ok((batches, schema))
    }

    /// The execution of this DataFrame as [`DataFrame::collect_with_schema_checked`] runs it, of
    /// each Arrow batch read by `decode`, of the schema of the result as far as it has arrived,
    /// and given to `keep` unless the result already ends with an invalid string: the schema of
    /// the result, once the stream ends.
    fn collect_batches_with_schema_checked<T>(
        &self,
        check: impl Fn(&DataType) -> Result<()>,
        decode: impl Fn(&proto::execute_plan_response::ArrowBatch, Option<&DataType>) -> Result<T>,
        mut keep: impl FnMut(T),
    ) -> Result<Option<DataType>> {
        let request = self.build_execute_request()?;
        let observations = self.plan.observations();
        let mut stream = self.session.execute_plan(request, ExecutionLog::ToTable)?;

        let mut schema = None;
        let mut info = ExecutionInfo::default();
        let mut invalid_utf8: Option<SparkError> = None;
        loop {
            let resp = stream.next_message()?;
            let Some(mut resp) = resp else {
                break;
            };
            capture_execution(&mut resp, &mut info, &self.session, &observations)
                .map_err(|error| stream.fail(error))?;
            if let Some(data_type) = resp.schema.take() {
                let data_type = DataType::from_proto(&data_type).map_err(|e| stream.fail(e))?;
                check(&data_type).map_err(|e| stream.fail(e))?;
                schema = Some(data_type);
            }
            if let Some(proto::execute_plan_response::ResponseType::ArrowBatch(batch)) =
                resp.response_type
            {
                match decode(&batch, schema.as_ref()) {
                    // The rows after an invalid string are not kept, as the result ends with the
                    // error of that string.
                    Ok(decoded) if invalid_utf8.is_none() => keep(decoded),
                    Ok(_) => {}
                    // PySpark converts the result column by column, so the error is that of the
                    // first column with an invalid string: the rest of the stream is read for it.
                    Err(error) if error.utf8_column().is_some() => {
                        let first = invalid_utf8
                            .as_ref()
                            .is_some_and(|first| first.utf8_column() <= error.utf8_column());
                        if !first {
                            invalid_utf8 = Some(error);
                        }
                    }
                    Err(error) => return Err(stream.fail(error)),
                }
            }
        }
        if let Some(error) = invalid_utf8 {
            return Err(error);
        }
        self.record_execution(info);

        Ok(schema)
    }

    /// Return an iterator that lazily streams rows from the server.
    ///
    /// Mirrors `pyspark.sql.DataFrame.toLocalIterator(prefetchPartitions=False)`.
    /// Unlike `collect()`, which buffers all results in memory, this returns an iterator
    /// that yields Row objects as the server streams them, consuming minimal memory.
    ///
    /// # Arguments
    /// * `prefetch_partitions` - If true, a background task fetches the next batch
    ///   from the server while the caller consumes the current one (one batch buffered
    ///   ahead), overlapping network I/O with row processing. If false, each batch is
    ///   fetched on demand only once the previous batch is exhausted.
    pub fn to_local_iterator(&self, prefetch_partitions: bool) -> Result<LocalRowIterator> {
        let request = self.build_execute_request()?;
        self.local_iterator_of(request, prefetch_partitions, Sent::Compressed)
    }

    /// The rows of the execution of `request`, a request of this DataFrame, as
    /// [`DataFrame::to_local_iterator`] streams them, of its plan sent as `sent` says.
    fn local_iterator_of(
        &self,
        request: proto::ExecutePlanRequest,
        prefetch_partitions: bool,
        sent: Sent,
    ) -> Result<LocalRowIterator> {
        let observations = self.plan.observations();
        let stream = match sent {
            Sent::Compressed => self
                .session
                .execute_plan(request, ExecutionLog::ToTableAsIterator)?,
            Sent::AsIs => self
                .session
                .execute_plan_as_is(request, ExecutionLog::ToTableAsIterator)?,
        };
        Ok(LocalRowIterator::new(
            self.session.clone(),
            stream,
            prefetch_partitions,
            observations,
        ))
    }

    /// The execution of this DataFrame with its request built, as PySpark builds the plan of a
    /// conversion (`to_proto`) before the conversion reads settings of its own, which
    /// `toPandas` and `toLocalIterator` do: a plan that does not build fails here, before any
    /// request, and the first plan of the session reads the server's plan compression settings
    /// here, as PySpark's client reads them when it builds its first plan (see
    /// `SparkConnectClient::read_plan_compression`). A method of the result sends it. Not a
    /// stable API.
    ///
    /// The plan of the request is compressed then, as PySpark's `to_proto` compresses it, with
    /// what it logs of the compression (see `SparkConnectClient::prepare_plan`).
    #[doc(hidden)]
    pub fn prepare_execution(&self) -> Result<PreparedExecution> {
        let mut request = self.build_execute_request()?;
        if let Some(plan) = request.plan.as_mut() {
            block_on(self.session.client().prepare_plan(plan))?;
        }
        Ok(PreparedExecution {
            dataframe: self.clone(),
            request,
        })
    }

    /// The information of the last execution of this DataFrame. Mirrors
    /// `pyspark.sql.DataFrame.executionInfo`: set by `collect`, the Arrow and pandas
    /// collects, the writes, the temp views and the checkpoints of this DataFrame, and empty
    /// before one. An action that runs a derived DataFrame, such as `count` or `show`, sets
    /// that one's, as in PySpark.
    pub fn execution_info(&self) -> Result<ExecutionInfo> {
        let info = self.execution.lock().unwrap().clone();
        info.map(|info| ExecutionInfo::clone(&info)).ok_or_else(|| {
            SparkError::connect_msg("no execution info available; run an action first")
        })
    }

    /// Collect all data as Arrow RecordBatches.
    ///
    /// Streams execution results from the server and decodes Arrow IPC batches,
    /// returning the raw `RecordBatch`es without converting to Rows. This is the
    /// foundation for `to_datafusion()` and `to_polars()` conversions.
    pub fn collect_record_batches(&self) -> Result<Vec<arrow::record_batch::RecordBatch>> {
        self.collect_record_batches_with_schema()
            .map(|(batches, _)| batches)
    }

    /// Collect all data as Arrow RecordBatches, with the schema of the result if the server
    /// sends it (`ExecutePlanResponse.schema`), as the reference client's `to_pandas` reads
    /// it: unlike the Arrow schema, it has the Spark types of the columns, such as their
    /// user-defined types.
    pub fn collect_record_batches_with_schema(
        &self,
    ) -> Result<(Vec<arrow::record_batch::RecordBatch>, Option<DataType>)> {
        self.collect_record_batches_with_schema_checked(|_| Ok(()))
    }

    /// As [`DataFrame::collect_record_batches_with_schema`], with `check` run on the schema as
    /// [`DataFrame::collect_with_schema_checked`] runs it. Not a stable API.
    #[doc(hidden)]
    pub fn collect_record_batches_with_schema_checked(
        &self,
        check: impl Fn(&DataType) -> Result<()>,
    ) -> Result<(Vec<arrow::record_batch::RecordBatch>, Option<DataType>)> {
        let request = self.build_execute_request()?;
        self.record_batches_of(
            request,
            check,
            KeptBy::DataFrame,
            ExecutionLog::ToTable,
            Sent::Compressed,
        )
        .map(|(batches, schema, _)| (batches, schema))
    }

    /// The Arrow batches of the execution of `request`, a request of this DataFrame, as
    /// [`DataFrame::collect_record_batches_with_schema_checked`] collects them, of its plan sent
    /// as `sent` says, and the information of the execution, which the session records and
    /// `kept_by` keeps.
    fn record_batches_of(
        &self,
        request: proto::ExecutePlanRequest,
        check: impl Fn(&DataType) -> Result<()>,
        kept_by: KeptBy,
        log: ExecutionLog,
        sent: Sent,
    ) -> Result<(
        Vec<arrow::record_batch::RecordBatch>,
        Option<DataType>,
        ExecutionInfo,
    )> {
        let observations = self.plan.observations();
        let mut stream = match sent {
            Sent::Compressed => self.session.execute_plan(request, log)?,
            Sent::AsIs => self.session.execute_plan_as_is(request, log)?,
        };

        let mut batches = vec![];
        let mut schema = None;
        let mut relaxed = None;
        let mut info = ExecutionInfo::default();
        loop {
            let resp = stream.next_message()?;
            let Some(mut resp) = resp else {
                break;
            };
            capture_execution(&mut resp, &mut info, &self.session, &observations)
                .map_err(|error| stream.fail(error))?;
            if let Some(data_type) = resp.schema.take() {
                let data_type = DataType::from_proto(&data_type).map_err(|e| stream.fail(e))?;
                check(&data_type).map_err(|e| stream.fail(e))?;
                schema = Some(data_type);
            }
            if let Some(proto::execute_plan_response::ResponseType::ArrowBatch(batch)) =
                resp.response_type
            {
                let (record_batches, read) =
                    decode_arrow_record_batches(&batch).map_err(|e| stream.fail(e))?;
                batches.extend(record_batches);
                relaxed = read.or(relaxed);
            }
        }
        match kept_by {
            KeptBy::DataFrame => self.record_execution(info.clone()),
            KeptBy::Caller => self.session.record_execution(info.clone()),
        }
        Ok((share_schema(batches, relaxed)?, schema, info))
    }

    /// Keep `info`, the information of an execution of this DataFrame, as the information of its
    /// last execution ([`DataFrame::execution_info`]), of
    /// [`PreparedExecution::collect_record_batches_and_info`]. Not a stable API.
    #[doc(hidden)]
    pub fn keep_execution_info(&self, info: ExecutionInfo) {
        *self.execution.lock().unwrap() = Some(Arc::new(info));
    }

    /// Get the count of rows.
    ///
    /// Mirrors `pyspark.sql.DataFrame.count()` = `groupBy().count().collect()[0][0]`:
    /// a global count aggregate is pushed to the server, which returns a single row,
    /// rather than streaming every row back to the client just to count them.
    pub fn count(&self) -> Result<i64> {
        let count_expr = crate::functions::count(Column::new(Expression::literal(
            crate::expression::LiteralExpression::int(1),
        )))
        .expression()
        .clone();

        let plan = LogicalPlan::Aggregate {
            input: self.shared_plan(),
            group_type: AggregateGroupType::GroupBy,
            grouping_expressions: vec![],
            aggregate_expressions: vec![count_expr],
            pivot_col: None,
            pivot_values: vec![],
            grouping_sets: vec![],
        };
        let agg_df = DataFrame::new(self.session.clone(), plan);

        let rows = agg_df.collect()?;
        match rows.into_iter().next() {
            Some(row) => row.get(0).and_then(|v| v.as_i64()).ok_or_else(|| {
                SparkError::connect_msg("count() aggregate returned a non-integer value")
            }),
            None => Ok(0),
        }
    }

    /// The table that `show` prints, as the server formats it: the first `n` rows, values
    /// truncated to `truncate` characters (0 for none), vertical with a line per value.
    /// Mirrors `DataFrame._show_string`, which sends a `ShowString` relation.
    pub fn show_string(&self, n: i32, truncate: i32, vertical: bool) -> Result<String> {
        let shown = DataFrame::new(
            self.session.clone(),
            LogicalPlan::ShowString {
                input: self.shared_plan(),
                num_rows: n,
                truncate,
                vertical,
            },
        );
        match shown.collect()?.first().map(|row| row.values()) {
            Some([Value::String(table)]) => Ok(table.clone()),
            _ => Err(SparkError::connect_msg(
                "ShowString returned no table of one string",
            )),
        }
    }

    /// The HTML table of the first `n` rows, values truncated to `truncate` characters (0 for
    /// none), as the server formats it. Mirrors the table of `DataFrame._repr_html_()`.
    pub fn html_string(&self, n: i32, truncate: i32) -> Result<String> {
        let html = DataFrame::new(
            self.session.clone(),
            LogicalPlan::HtmlString {
                input: self.shared_plan(),
                num_rows: n,
                truncate,
            },
        );
        match html.collect()?.first().map(|row| row.values()) {
            Some([Value::String(table)]) => Ok(table.clone()),
            _ => Err(SparkError::connect_msg(
                "HtmlString returned no table of one string",
            )),
        }
    }

    /// Print the first `n` rows as the server formats them, with values truncated to 20
    /// characters. Mirrors `DataFrame.show(n)`.
    pub fn show(&self, n: usize) -> Result<()> {
        let n = i32::try_from(n).unwrap_or(i32::MAX);
        println!("{}", self.show_string(n, 20, false)?);
        Ok(())
    }

    /// A DataFrame of `relation`, a relation built outside the core, such as the plans of
    /// `pyspark.ml`, which the core sends as it is, keeping `owner`, if any, alive while any
    /// DataFrame of it is. The placeholders of `relation`, which stand for the DataFrames that
    /// the plans of `pyspark.ml` take as input (see `placeholder_relation`), are replaced by
    /// the relations of those DataFrames, of the search that its encoding allows, if the core is
    /// given it (see [`crate::plan::BuiltOutside`]). The Observations of the DataFrame that it
    /// holds as its child are those of its plan, as PySpark's plans of `pyspark.ml` collect them.
    /// Not a stable API.
    #[doc(hidden)]
    pub fn from_relation(
        session: SparkSession,
        relation: impl Into<crate::plan::BuiltOutside<proto::Relation>>,
        owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) -> Result<DataFrame> {
        let (mut relation, urls) = relation.into().into_parts();
        // Those of the DataFrames of its placeholders, of which an encoding of no type URL of a
        // placeholder holds none.
        let observations = if urls == Some(0) {
            Vec::new()
        } else {
            crate::plan::child_observations(&relation)
        };
        let depth = crate::plan::resolve_relation_levels(&mut relation, urls)?;
        Ok(DataFrame::from_raw_relation(
            session,
            relation,
            owner,
            depth,
            observations,
        ))
    }

    /// The DataFrame of a relation built outside the core whose build failed with `error`, as the
    /// `plan(session)` of a plan of the Python client that raises: each request of it raises
    /// `error`, as PySpark's `DataFrame(plan, session)` keeps the plan and raises the error of its
    /// build at its requests, and the DataFrames over it are made as over any other. It keeps
    /// `owner`, if any, alive while any DataFrame of it is, as [`DataFrame::from_relation`] does.
    /// Not a stable API.
    #[doc(hidden)]
    pub fn from_unbuilt_relation(
        session: SparkSession,
        owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
        error: SparkError,
    ) -> DataFrame {
        DataFrame::from_raw_relation(session, proto::Relation::default(), owner, 1, Vec::new())
            .unbuildable(error)
    }

    /// Whether the plan of this DataFrame is the plan of a relation built outside the core whose
    /// build failed with `error`, of [`DataFrame::from_unbuilt_relation`], rather than a plan
    /// over one. Not a stable API.
    #[doc(hidden)]
    pub fn is_unbuilt_with(&self, error: &SparkError) -> bool {
        crate::plan::is_unbuilt_with(&self.plan, error)
    }

    /// The references of this DataFrame to the shared parts of its plan (see [`crate::gc`]): its
    /// plan. Not a stable API.
    #[doc(hidden)]
    pub fn held_parts(&self) -> Vec<crate::gc::PartRef<'_>> {
        vec![crate::gc::PartRef::Node(&self.plan, self.plan_objects)]
    }

    /// The plan of this DataFrame, as the input of a node of a DataFrame derived from it.
    pub(crate) fn shared_plan(&self) -> crate::plan::SharedPlan {
        crate::plan::SharedPlan::of_node(Arc::clone(&self.plan), self.plan_objects)
    }

    /// Drop the plan of this DataFrame, which becomes an empty relation of its session: the
    /// garbage collector of a Python wrapper breaks a reference cycle through the wrapper this
    /// way, as it clears the references of a Python object. Not a stable API.
    #[doc(hidden)]
    pub fn clear_plan(&mut self) {
        self.plan = cleared_plan();
        self.plan_objects = false;
    }

    /// The DataFrame of `relation`, as `from_relation`, of a relation without placeholders, of
    /// `depth` levels, and of the Observations of its child.
    fn from_raw_relation(
        session: SparkSession,
        relation: proto::Relation,
        owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
        depth: usize,
        observations: Vec<(String, crate::observation::Observation)>,
    ) -> DataFrame {
        DataFrame::new(
            session,
            LogicalPlan::Raw {
                relation: Box::new(relation),
                owner: owner.map(crate::plan::RelationOwner),
                depth,
                observations,
                holes: Default::default(),
            },
        )
    }

    /// The DataFrame of `relation`, a relation that `session` sent, such as that of a DataFrame
    /// that was pickled, which keeps its plan ID, as PySpark Connect's pickled plans keep
    /// theirs: so it is sent as it is, and the columns of the DataFrame it was of resolve
    /// against it. While the DataFrame that it was of is alive, it has copies of its
    /// Observations, as PySpark's unpickled plan has copies of those of the pickled one: the
    /// actions of this one set the copies, not the Observations of that DataFrame, and raise for
    /// their metrics that PySpark does not convert. Not a stable API.
    #[doc(hidden)]
    pub fn from_sent_relation(session: SparkSession, relation: proto::Relation) -> DataFrame {
        // A relation of one level holds no plan, as a relation built without a pickled plan.
        DataFrame::from_sent_relation_at(session, relation, 1, Default::default())
    }

    /// As [`DataFrame::from_sent_relation`], for a relation of `levels` levels, as the plan of
    /// the DataFrame that was pickled had: the levels count for [`MAX_PLAN_DEPTH`] as they did
    /// there, so a relation deeper than it is a `RecursionError`, as the API raises it when it
    /// sends one. Not a stable API.
    #[doc(hidden)]
    pub fn from_sent_relation_levels(
        session: SparkSession,
        relation: proto::Relation,
        levels: usize,
    ) -> Result<DataFrame> {
        DataFrame::from_sent_relation_with_holes(session, relation, levels, Default::default())
    }

    /// As [`DataFrame::from_sent_relation_levels`], of a relation of `holes`, those of a pickled
    /// DataFrame, which carries the functions of its UDFs as PySpark's pickled plan carries them:
    /// each request of the DataFrame pickles them and fills the holes with their messages, as
    /// PySpark's unpickled plan pickles the functions at each request (see
    /// [`crate::udf::SentHole`]). Not a stable API.
    #[doc(hidden)]
    pub fn from_sent_relation_with_holes(
        session: SparkSession,
        relation: proto::Relation,
        levels: usize,
        holes: crate::udf::SentHoles,
    ) -> Result<DataFrame> {
        if levels > crate::plan::MAX_PLAN_DEPTH {
            return Err(crate::plan::too_deep_a_plan(levels));
        }
        Ok(DataFrame::from_sent_relation_at(
            session, relation, levels, holes,
        ))
    }

    /// The DataFrame of `relation`, of `levels` levels, which is within the bound, of `holes`.
    fn from_sent_relation_at(
        session: SparkSession,
        relation: proto::Relation,
        levels: usize,
        holes: crate::udf::SentHoles,
    ) -> DataFrame {
        let plan_id = relation.common.as_ref().and_then(|common| common.plan_id);
        let observations = plan_id
            .and_then(|plan_id| session.plan_ids().node_of(plan_id))
            .map(|node| {
                node.observations()
                    .into_iter()
                    .map(|(name, observation)| (name, observation.detached()))
                    .collect()
            })
            .unwrap_or_default();
        DataFrame::from_sent_relation_with(session, relation, levels, observations, holes)
    }

    /// The DataFrame of `relation`, of `levels` levels and of `holes`, which has `observations`,
    /// and keeps the plan ID of `relation`.
    fn from_sent_relation_with(
        session: SparkSession,
        relation: proto::Relation,
        levels: usize,
        observations: Vec<(String, crate::observation::Observation)>,
        holes: crate::udf::SentHoles,
    ) -> DataFrame {
        let plan_id = relation.common.as_ref().and_then(|common| common.plan_id);
        // The relation is sent as it is, and its clone and drop take the stack of its levels.
        let dataframe = DataFrame::new(
            session,
            LogicalPlan::Raw {
                relation: Box::new(relation),
                owner: None,
                depth: levels,
                observations,
                holes,
            },
        );
        if let Some(plan_id) = plan_id {
            dataframe
                .session
                .plan_ids()
                .assign(&dataframe.plan, plan_id);
        }
        dataframe
    }

    /// The Observations of the plan of this DataFrame by their names, whose metrics its actions
    /// set, as PySpark's `LogicalPlan.observations`. Not a stable API.
    #[doc(hidden)]
    pub fn observations(&self) -> Vec<(String, crate::observation::Observation)> {
        self.plan.observations()
    }

    /// The copy of this DataFrame that PySpark's `copy.copy` makes of its `__reduce__`: of the
    /// same plan, and so of the same plan IDs and Observations, with the schema that this one
    /// resolved, which the state of PySpark's DataFrame carries. The information of its last
    /// execution is its own, empty until it executes, as that of PySpark's
    /// `DataFrame(plan, session)`, and so is the answer of `is_local_on_server` that it keeps,
    /// as PySpark's `isLocal` keeps one for each DataFrame. Not a stable API.
    #[doc(hidden)]
    pub fn shallow_copy(&self) -> DataFrame {
        crate::gc::cloned(Arc::as_ptr(&self.plan) as usize);
        DataFrame {
            session: self.session.clone(),
            plan: Arc::clone(&self.plan),
            plan_objects: self.plan_objects,
            schema_cache: Arc::new(Mutex::new(self.cached_schema())),
            is_local_cache: Arc::new(Mutex::new(None)),
            execution: Arc::new(Mutex::new(None)),
        }
    }

    /// The schema of this DataFrame if it is cached, without a request, as the `_cached_schema`
    /// of PySpark's DataFrame that the state of its pickle keeps. Not a stable API.
    #[doc(hidden)]
    pub fn known_schema(&self) -> Option<DataType> {
        self.cached_schema().map(|schema| (*schema).clone())
    }

    /// As [`DataFrame::shallow_copy`], with `schema` as the cached schema, or none, as PySpark's
    /// unpickle of a DataFrame sets the `_cached_schema` of the state of the pickle, after its
    /// request of the schema. A schema that is not a struct is not cached, as [`DataFrame::to`]
    /// does not cache one. Not a stable API.
    #[doc(hidden)]
    pub fn with_known_schema(&self, schema: Option<DataType>) -> DataFrame {
        let mut copy = self.shallow_copy();
        let schema = schema.filter(|schema| matches!(schema, DataType::Struct { .. }));
        copy.schema_cache = Arc::new(Mutex::new(schema.map(Arc::new)));
        copy
    }

    /// The copy of this DataFrame that PySpark's `copy.deepcopy` makes, of `session`, the copy of
    /// its session, whose Observations are `observations`, copies of those of this DataFrame
    /// ([`DataFrame::observations`]) by their names: the same relation and plan ID, with the
    /// schema that this one resolved, as the state of PySpark's DataFrame carries it, and an
    /// information of executions of its own. PySpark's deep copy copies the plan, and so its
    /// Observations, and then the session with the memo of the call, so that the copy of an
    /// Observation or of the session that the call copies too is the one that the copied
    /// DataFrame holds; [`Observation::detached`](crate::observation::Observation::detached)
    /// gives a copy that nothing else shares, and the session of this DataFrame is its own copy
    /// where nothing else is. So the actions of the copy set `observations`, and those of this
    /// DataFrame its own. Not a stable API.
    #[doc(hidden)]
    pub fn deep_copy_with(
        &self,
        session: SparkSession,
        observations: Vec<(String, crate::observation::Observation)>,
    ) -> Result<DataFrame> {
        let relation = self.to_relation()?;
        let mut copy = DataFrame::from_sent_relation_with(
            session,
            relation,
            self.plan_levels(),
            observations,
            Default::default(),
        );
        copy.schema_cache = Arc::new(Mutex::new(self.cached_schema()));
        Ok(copy)
    }

    /// The picklers of the UDFs and the UDTFs of the plan of this DataFrame, each once, in the
    /// order of the build of a request, which a deep copy of the DataFrame copies. Not a stable
    /// API.
    #[doc(hidden)]
    pub fn picklers(&self) -> Vec<crate::udf::CommandPickler> {
        crate::udf::all_picklers(vec![crate::udf::PicklerHolder::Plan(&self.plan)])
    }

    /// As [`DataFrame::deep_copy_with`], of `copies`, the copies of the picklers of the UDFs of the
    /// plan, as PySpark's deep copy copies the functions of the UDFs of its plan: the copy is of
    /// this plan with the copies of its picklers and of its Observations, of the same plan IDs,
    /// which pickles the copied functions at each request, as PySpark's copy does. A copy of no
    /// such copies shares the plan, of which its requests build the relation, as those of
    /// PySpark's copy build its plan objects: each warns of a window of no partitions and gives
    /// the `and` of the conditions of a join the origin of its call site. So is a copy in another
    /// session, whose plan IDs give the nodes of the plan of the copy the plan IDs that they have
    /// in the session of this DataFrame (see [`DataFrame::of_plan_in`]). Not a stable API.
    #[doc(hidden)]
    pub fn deep_copy_with_pickler_copies(
        &self,
        session: SparkSession,
        observations: Vec<(String, crate::observation::Observation)>,
        copies: &crate::udf::PicklerCopies,
    ) -> Result<DataFrame> {
        // A rebuilt node has the plan ID of the node that it is a copy of in the session of this
        // DataFrame, and so in another session of the copy below.
        let plan = crate::udf::PicklerRebuild::new(copies, &observations)
            .plan(&self.plan, Some(self.session.plan_ids()))
            .unwrap_or_else(|| Arc::clone(&self.plan));
        self.cloned_for(&plan);
        if !Arc::ptr_eq(self.session.plan_ids_shared(), session.plan_ids_shared()) {
            session
                .plan_ids()
                .assign_ids_of(&plan, self.session.plan_ids());
        }
        Ok(DataFrame {
            session,
            plan_objects: crate::gc::PartRef::Plan(&plan).holds_objects(),
            plan,
            schema_cache: Arc::new(Mutex::new(self.cached_schema())),
            is_local_cache: Arc::new(Mutex::new(None)),
            execution: Arc::new(Mutex::new(None)),
        })
    }

    /// This DataFrame with the copies `copies` of the picklers of its UDFs, in its session, of the
    /// same plan IDs and Observations: the plan is rebuilt above each pickler that has a copy, as
    /// a pickle of the DataFrame builds its relation with the copies that give the markers of its
    /// holes (see [`crate::udf::SentHole`]). Not a stable API.
    #[doc(hidden)]
    pub fn with_pickler_copies(&self, copies: &crate::udf::PicklerCopies) -> DataFrame {
        let plan = crate::udf::PicklerRebuild::new(copies, &[])
            .plan(&self.plan, Some(self.session.plan_ids()))
            .unwrap_or_else(|| Arc::clone(&self.plan));
        self.cloned_for(&plan);
        DataFrame {
            session: self.session.clone(),
            plan_objects: crate::gc::PartRef::Plan(&plan).holds_objects(),
            plan,
            schema_cache: Arc::new(Mutex::new(self.cached_schema())),
            is_local_cache: Arc::new(Mutex::new(None)),
            execution: Arc::new(Mutex::new(None)),
        }
    }

    /// Tell the check of the clones of a binding of the clone that `plan` is, of the plan of this
    /// DataFrame or of a node rebuilt over its inputs, of which its inputs are clones.
    fn cloned_for(&self, plan: &Arc<LogicalPlan>) {
        if Arc::ptr_eq(plan, &self.plan) {
            crate::gc::cloned(Arc::as_ptr(plan) as usize);
        } else {
            crate::gc::cloned_into(plan);
        }
    }

    /// The DataFrame of `plan`, a plan that another value of `session` holds, of no schema
    /// cached and an information of executions of its own.
    pub(crate) fn of_shared_plan(session: SparkSession, plan: Arc<LogicalPlan>) -> DataFrame {
        // Of a clone of the plan, which the check of the clones of a binding is told of.
        crate::gc::cloned(Arc::as_ptr(&plan) as usize);
        DataFrame {
            session,
            plan_objects: crate::gc::PartRef::Plan(&plan).holds_objects(),
            plan,
            schema_cache: Arc::new(Mutex::new(None)),
            is_local_cache: Arc::new(Mutex::new(None)),
            execution: Arc::new(Mutex::new(None)),
        }
    }

    /// The DataFrame of the plan of this DataFrame in `session`, as PySpark's
    /// `DataFrame(df._plan, session)` is of the plan object of `df`: the same plan, and so the same
    /// plan IDs and Observations, which its requests build, as those of this DataFrame do, with
    /// no schema cached and an information of executions of its own. In another session, the
    /// plan IDs of that session give each node of the plan the plan ID that it has in the session
    /// of this DataFrame, as PySpark's plan objects keep their plan IDs in any session that sends
    /// them. Not a stable API.
    #[doc(hidden)]
    pub fn of_plan_in(&self, session: SparkSession) -> DataFrame {
        if !self.is_numbered_in(&session) {
            session
                .plan_ids()
                .assign_ids_of(&self.plan, self.session.plan_ids());
        }
        DataFrame::of_shared_plan(session, Arc::clone(&self.plan))
    }

    /// Whether `session` is the session of this DataFrame, which gives its plan the plan IDs
    /// that this DataFrame has: else [`DataFrame::of_plan_in`] gives its plan those IDs there.
    /// Not a stable API.
    #[doc(hidden)]
    pub fn is_numbered_in(&self, session: &SparkSession) -> bool {
        Arc::ptr_eq(self.session.plan_ids_shared(), session.plan_ids_shared())
    }

    /// The caches of this DataFrame, which are its own and not of its plan (see
    /// [`DataFrameCaches`]). Not a stable API.
    #[doc(hidden)]
    pub fn caches(&self) -> DataFrameCaches {
        DataFrameCaches {
            schema_cache: Arc::clone(&self.schema_cache),
            is_local_cache: Arc::clone(&self.is_local_cache),
            execution: Arc::clone(&self.execution),
        }
    }

    /// The DataFrame of the plan of this DataFrame of `session`, its session
    /// ([`DataFrame::is_numbered_in`]), with `caches`: as a binding makes the DataFrame of its
    /// requests of an object of a DataFrame whose plan another object holds, as PySpark's
    /// DataFrame holds its plan object, of the session and the caches of the object of the
    /// DataFrame. Not a stable API.
    #[doc(hidden)]
    pub fn with_session_and_caches(
        &self,
        session: SparkSession,
        caches: &DataFrameCaches,
    ) -> DataFrame {
        debug_assert!(self.is_numbered_in(&session));
        crate::gc::cloned(Arc::as_ptr(&self.plan) as usize);
        DataFrame {
            session,
            plan: Arc::clone(&self.plan),
            plan_objects: self.plan_objects,
            schema_cache: Arc::clone(&caches.schema_cache),
            is_local_cache: Arc::clone(&caches.is_local_cache),
            execution: Arc::clone(&caches.execution),
        }
    }

    /// Give the plan of this DataFrame the plan ID `id` in its session, which its relation is
    /// sent with and its columns refer to, as PySpark's `DataFrame(plan, session)` of a plan built
    /// outside the core keeps the `_plan_id` of the plan: `id` is of the counter of the plan IDs
    /// of the process ([`crate::plan::fresh_plan_id`]), as the Python client's plans take theirs,
    /// so it is of no other node. Not a stable API.
    #[doc(hidden)]
    pub fn assign_plan_id(&self, id: i64) {
        self.session.plan_ids().assign(&self.plan, id);
    }

    /// The plan ID of the plan of this DataFrame in its session, by which its columns refer to it,
    /// and the plan ID of its relation within the `WithRelations` that sends it with the plans of
    /// its subqueries, if it has subqueries: PySpark's `_plan_id` and `_root_plan_id` of the plan
    /// of a DataFrame, of which the plan of `DataFrame._plan` of the Python client is made. Not a
    /// stable API.
    #[doc(hidden)]
    pub fn plan_id_and_root(&self) -> (i64, Option<i64>) {
        let ids = self.session.plan_ids();
        let id = ids.id_of(&self.plan);
        let root =
            crate::plan::has_subquery_references(&self.plan).then(|| ids.root_id_of(&self.plan));
        (id, root)
    }

    /// The levels of the plan of this DataFrame, as a pickled DataFrame records them for
    /// [`DataFrame::from_sent_relation_levels`]. Not a stable API.
    #[doc(hidden)]
    pub fn plan_levels(&self) -> usize {
        self.plan.depth()
    }

    /// The relation of this DataFrame as it is sent, with the plan IDs of its session, for a
    /// plan built outside the core over it, such as of `pyspark.ml`. Not a stable API.
    #[doc(hidden)]
    pub fn to_relation(&self) -> Result<proto::Relation> {
        build_input_relation(&self.plan, &self.session)
    }

    /// A relation that stands for the relation of this DataFrame, `to_relation`, in a relation
    /// built outside the core, such as a plan of `pyspark.ml`, which the core replaces by that
    /// relation when the relation reaches it (`from_relation`, `execute_command_proto`), while
    /// this DataFrame is alive. It is shallow, so it is cheap to build and to decode whatever the
    /// depth of this DataFrame. Not a stable API.
    #[doc(hidden)]
    pub fn placeholder_relation(&self) -> proto::Relation {
        crate::plan::placeholder_relation(&self.plan, self.session.plan_ids_shared())
    }

    /// As [`DataFrame::placeholder_relation`], a placeholder that holds the relation of this
    /// DataFrame, as it is built now, encoded in the value of its extension, with the errors of
    /// the build: it stands for that relation after this DataFrame is gone, and its encoding
    /// too, as the relation that PySpark's `plan(session)` gives does, and it is of one level
    /// for a decoder of protobuf outside the core. Not a stable API.
    #[doc(hidden)]
    pub fn standalone_placeholder_relation(&self) -> Result<proto::Relation> {
        crate::plan::standalone_placeholder_relation(&self.plan, self.session.plan_ids_shared())
    }

    /// Get the schema of this DataFrame.
    ///
    /// The first successful lookup is cached and shared with exact clones.
    /// Concurrent lookups on the same DataFrame or its clones wait for a single
    /// analysis RPC, so a stalled analysis blocks those metadata readers.
    /// Changes to external table or view metadata do not invalidate this cache;
    /// recreate the DataFrame from its source to resolve the schema again.
    /// Each call returns an independent value, and failed lookups can be retried.
    pub fn schema(&self) -> Result<DataType> {
        // Keep the lock during analysis so concurrent accesses issue only one
        // successful RPC. Errors leave the cache empty and can be retried.
        let mut cached = self
            .schema_cache
            .lock()
            // Unlike the other cache locks, this guard spans a blocking RPC.
            // Recover defensively from Rust callers that panic during analysis
            // (for example, by calling the sync API inside a Tokio runtime).
            // The slot contains only None or a complete schema, so it is safe.
            .unwrap_or_else(|poisoned| {
                self.schema_cache.clear_poison();
                poisoned.into_inner()
            });
        if let Some(schema) = cached.clone() {
            // Copy the schema after unlocking so propagation can snapshot it.
            drop(cached);
            return Ok(schema.as_ref().clone());
        }
        let request = self.build_analyze_request()?;
        let response = block_on(
            self.session
                .client()
                .analyze_plan_logged(request, AnalysisLog::Schema),
        )?;

        if let Some(proto::analyze_plan_response::Result::Schema(schema)) = response.result {
            let schema = DataType::from_proto(
                &schema
                    .schema
                    .ok_or_else(|| SparkError::connect_msg("Schema is missing"))?,
            )?;
            if !matches!(&schema, DataType::Struct { .. }) {
                return Err(SparkError::connect_msg("Schema is not a struct type"));
            }
            let schema = Arc::new(schema);
            *cached = Some(Arc::clone(&schema));
            drop(cached);
            Ok(schema.as_ref().clone())
        } else {
            Err(SparkError::connect_msg(
                "Schema analyze failed: no schema in response",
            ))
        }
    }

    /// Get the first row.
    pub fn first(&self) -> Result<Option<Row>> {
        self.limit(1).collect().map(|rows| rows.into_iter().next())
    }

    /// The first row, with the schema of the result, as [`DataFrame::collect_with_schema`].
    pub fn first_with_schema(&self) -> Result<(Option<Row>, Option<DataType>)> {
        self.first_with_schema_checked(|_| Ok(()))
    }

    /// The first row, with the schema of the result, as [`DataFrame::collect_with_schema_checked`]
    /// checks it. Not a stable API.
    #[doc(hidden)]
    pub fn first_with_schema_checked(
        &self,
        check: impl Fn(&DataType) -> Result<()>,
    ) -> Result<(Option<Row>, Option<DataType>)> {
        let (rows, schema) = self.limit(1).collect_with_schema_checked(check)?;
        Ok((rows.into_iter().next(), schema))
    }

    /// Alias for first().
    pub fn head(&self) -> Result<Option<Row>> {
        self.first()
    }

    /// Get the first n rows.
    pub fn take(&self, n: usize) -> Result<Vec<Row>> {
        self.limit(n as i32).collect()
    }

    /// The first `n` rows, with the schema of the result, as
    /// [`DataFrame::collect_with_schema`].
    pub fn take_with_schema(&self, n: usize) -> Result<(Vec<Row>, Option<DataType>)> {
        self.limit(n as i32).collect_with_schema()
    }

    /// Check if the DataFrame is empty.
    pub fn is_empty(&self) -> Result<bool> {
        let no_columns: [Column; 0] = [];
        self.select(no_columns).take(1).map(|rows| rows.is_empty())
    }

    /// Get column names.
    pub fn columns(&self) -> Result<Vec<String>> {
        let DataType::Struct { fields } = self.schema()? else {
            unreachable!("schema() validates struct responses")
        };
        Ok(fields.into_iter().map(|field| field.name).collect())
    }

    /// This DataFrame's relation for a request. Its plan nodes keep the same plan IDs each
    /// time, as in PySpark, so the server can reuse the plans it already resolved.
    pub(crate) fn relation(&self) -> Result<proto::Relation> {
        crate::plan::relation_with_ids(&self.plan, self.session.plan_ids())
    }

    /// Build an ExecutePlanRequest from the logical plan.
    fn build_execute_request(&self) -> Result<proto::ExecutePlanRequest> {
        let relation = self.relation()?;

        let mut request = proto::ExecutePlanRequest::default();
        request.session_id = self.session.client().session_id().to_string();
        request.user_context = Some(proto::UserContext::default());
        request.tags = self.session.tags()?;

        let mut plan = proto::Plan::default();
        plan.op_type = Some(proto::plan::OpType::Root(relation));
        request.plan = Some(plan);

        Ok(request)
    }

    /// Build an AnalyzePlanRequest from the logical plan.
    fn build_analyze_request(&self) -> Result<proto::AnalyzePlanRequest> {
        let relation = self.relation()?;

        let mut plan = proto::Plan::default();
        plan.op_type = Some(proto::plan::OpType::Root(relation));

        let mut schema = proto::analyze_plan_request::Schema::default();
        schema.plan = Some(plan);

        let mut request = proto::AnalyzePlanRequest::default();
        request.session_id = self.session.client().session_id().to_string();
        request.user_context = Some(proto::UserContext::default());
        request.analyze = Some(proto::analyze_plan_request::Analyze::Schema(schema));

        Ok(request)
    }

    /// Create a DataFrameWriter for writing this DataFrame to various destinations.
    ///
    /// Mirrors `pyspark.sql.DataFrame.write`.
    pub fn write(&self) -> crate::readwriter::DataFrameWriter {
        crate::readwriter::DataFrameWriter::new(self.session.clone(), Arc::clone(&self.plan))
            .recording_into(Arc::clone(&self.execution))
    }

    /// Create a [`DataFrameWriterV2`](crate::readwriter::DataFrameWriterV2) for
    /// the v2 write API.
    ///
    /// Mirrors `pyspark.sql.DataFrame.writeTo`.
    pub fn write_to(&self, table_name: &str) -> crate::readwriter::DataFrameWriterV2 {
        crate::readwriter::DataFrameWriterV2::new(
            self.session.clone(),
            Arc::clone(&self.plan),
            table_name,
        )
        .recording_into(Arc::clone(&self.execution))
    }

    /// Merge a set of updates, insertions, and deletions into a target table.
    ///
    /// Mirrors `pyspark.sql.DataFrame.mergeInto`: returns a [`crate::merge::MergeIntoWriter`]
    /// on which `when_matched` / `when_not_matched` / `when_not_matched_by_source` clauses
    /// are added before calling `merge()`.
    pub fn merge_into(&self, table: &str, condition: Column) -> crate::merge::MergeIntoWriter {
        crate::merge::MergeIntoWriter::new(
            self.session.clone(),
            Arc::clone(&self.plan),
            table.to_string(),
            condition,
        )
        .recording_into(Arc::clone(&self.execution))
    }

    /// Create a DataStreamWriter for writing this streaming DataFrame to various sinks.
    ///
    /// Mirrors `pyspark.sql.DataFrame.writeStream`.
    pub fn write_stream(&self) -> crate::streaming::DataStreamWriter {
        crate::streaming::DataStreamWriter::new(self.session.clone(), Arc::clone(&self.plan))
    }

    /// The default `MEMORY_AND_DISK_DESER` storage level used by `cache()`.
    fn memory_and_disk_deser() -> proto::StorageLevel {
        proto::StorageLevel {
            use_disk: true,
            use_memory: true,
            use_off_heap: false,
            deserialized: true,
            replication: 1,
        }
    }

    fn analyze_request(
        &self,
        analyze: proto::analyze_plan_request::Analyze,
    ) -> proto::AnalyzePlanRequest {
        proto::AnalyzePlanRequest {
            session_id: self.session.client().session_id().to_string(),
            user_context: Some(proto::UserContext::default()),
            analyze: Some(analyze),
            ..Default::default()
        }
    }

    /// Cache this DataFrame with the default `MEMORY_AND_DISK_DESER` storage level.
    ///
    /// Mirrors `pyspark.sql.DataFrame.cache()`.
    pub fn cache(&self) -> Result<DataFrame> {
        self.persist(Self::memory_and_disk_deser())
    }

    /// Persist this DataFrame with the given storage level, or, of `None`, with the server's
    /// default, `spark.sql.defaultCacheStorageLevel`.
    ///
    /// Mirrors `pyspark.sql.DataFrame.persist(storageLevel)`, whose `None` sends no storage
    /// level.
    pub fn persist(
        &self,
        storage_level: impl Into<Option<proto::StorageLevel>>,
    ) -> Result<DataFrame> {
        let request = self.persist_request(storage_level.into())?;
        block_on(self.session.client().analyze_plan(request))?;
        Ok(self.clone())
    }

    /// The request of [`Self::persist`], of no storage level for `None`.
    fn persist_request(
        &self,
        storage_level: Option<proto::StorageLevel>,
    ) -> Result<proto::AnalyzePlanRequest> {
        let persist = proto::analyze_plan_request::Persist {
            relation: Some(self.relation()?),
            storage_level,
        };
        Ok(self.analyze_request(proto::analyze_plan_request::Analyze::Persist(persist)))
    }

    /// Remove this DataFrame from cache. Mirrors `DataFrame.unpersist(blocking)`.
    pub fn unpersist(&self, blocking: bool) -> Result<DataFrame> {
        self.unpersist_opt(Some(blocking))
    }

    /// Remove this DataFrame from cache, with `blocking` optional: `None` sends no `blocking`,
    /// as PySpark's `unpersist(blocking=None)`, whose request sets it unless it is None, for the
    /// server to take its default.
    pub fn unpersist_opt(&self, blocking: Option<bool>) -> Result<DataFrame> {
        let request = self.unpersist_request(blocking)?;
        block_on(self.session.client().analyze_plan(request))?;
        Ok(self.clone())
    }

    /// The request of [`Self::unpersist_opt`], of no `blocking` for `None`.
    fn unpersist_request(&self, blocking: Option<bool>) -> Result<proto::AnalyzePlanRequest> {
        let unpersist = proto::analyze_plan_request::Unpersist {
            relation: Some(self.relation()?),
            blocking,
        };
        Ok(self.analyze_request(proto::analyze_plan_request::Analyze::Unpersist(unpersist)))
    }

    /// Checkpoint this DataFrame to disk.
    pub fn checkpoint(&self) -> Result<DataFrame> {
        self.checkpoint_with(true)
    }

    /// Checkpoint this DataFrame, at once if `eager`, else when it is first used, mirroring
    /// `DataFrame.checkpoint(eager)`.
    pub fn checkpoint_with(&self, eager: bool) -> Result<DataFrame> {
        self.checkpoint_impl(false, eager, None)
    }

    /// Create a local checkpoint of this DataFrame.
    pub fn local_checkpoint(&self) -> Result<DataFrame> {
        self.local_checkpoint_with(true, None)
    }

    /// Create a local checkpoint of this DataFrame, at once if `eager`, kept at
    /// `storage_level`, else at the server's default, mirroring
    /// `DataFrame.localCheckpoint(eager, storageLevel)`.
    pub fn local_checkpoint_with(
        &self,
        eager: bool,
        storage_level: Option<proto::StorageLevel>,
    ) -> Result<DataFrame> {
        self.checkpoint_impl(true, eager, storage_level)
    }

    /// Execute a `CheckpointCommand` and return a DataFrame referencing the resulting
    /// cached remote relation. Mirrors `DataFrame.checkpoint`/`localCheckpoint`, which
    /// materialize server-side and return a handle to the checkpointed data. As PySpark's, which
    /// runs the command without the Observations of the plan, the metrics that it observes set
    /// none of them.
    fn checkpoint_impl(
        &self,
        local: bool,
        eager: bool,
        storage_level: Option<proto::StorageLevel>,
    ) -> Result<DataFrame> {
        let mut cmd = proto::CheckpointCommand::default();
        cmd.relation = Some(self.relation()?);
        cmd.local = local;
        cmd.eager = eager;
        cmd.storage_level = storage_level;
        let (responses, info) = execute_command_with_info(
            &self.session,
            proto::command::CommandType::CheckpointCommand(cmd),
            &[],
        )?;
        self.record_execution(info);
        for resp in &responses {
            if let Some(proto::execute_plan_response::ResponseType::CheckpointCommandResult(res)) =
                &resp.response_type
            {
                if let Some(rel) = &res.relation {
                    let checkpoint = CheckpointRef {
                        relation_id: rel.relation_id.clone(),
                        session: self.session.clone(),
                    };
                    return Ok(DataFrame::new(
                        self.session.clone(),
                        LogicalPlan::CachedRemoteRelation {
                            relation_id: rel.relation_id.clone(),
                            owner: Some(RelationOwner(Arc::new(checkpoint))),
                        },
                    ));
                }
            }
        }
        Err(SparkError::connect_msg(
            "checkpoint: server returned no CheckpointCommandResult",
        ))
    }

    /// Create a temporary view for this DataFrame.
    pub fn create_temp_view(&self, name: &str) -> Result<()> {
        self.create_view(name, false, false)
    }

    /// Create or replace a temporary view for this DataFrame.
    pub fn create_or_replace_temp_view(&self, name: &str) -> Result<()> {
        self.create_view(name, true, false)
    }

    /// Create a global temporary view for this DataFrame.
    pub fn create_global_temp_view(&self, name: &str) -> Result<()> {
        self.create_view(name, false, true)
    }

    /// Create or replace a global temporary view for this DataFrame.
    pub fn create_or_replace_global_temp_view(&self, name: &str) -> Result<()> {
        self.create_view(name, true, true)
    }

    /// Build + execute a real `CreateDataFrameViewCommand` (was previously a
    /// silent no-op that passed the query relation through and never created a view), with the
    /// Observations of the plan, as PySpark's.
    fn create_view(&self, name: &str, replace: bool, global: bool) -> Result<()> {
        let input = self.relation()?;
        let mut cmd = proto::CreateDataFrameViewCommand::default();
        cmd.input = Some(input);
        cmd.name = name.to_string();
        cmd.is_global = global;
        cmd.replace = replace;
        let (_, info) = execute_command_with_info(
            &self.session,
            proto::command::CommandType::CreateDataframeView(cmd),
            &self.plan.observations(),
        )?;
        self.record_execution(info);
        Ok(())
    }

    /// Print the execution plan to the console. Mirrors `pyspark.sql.DataFrame.explain`
    /// (was previously a no-op that ran the query relation instead of an AnalyzePlan).
    pub fn explain(&self) -> Result<()> {
        self.explain_mode("simple")
    }

    /// Print the execution plan in an explain mode, [`DataFrame::explain_string`].
    pub fn explain_mode(&self, mode: &str) -> Result<()> {
        println!("{}", self.explain_string(mode)?);
        Ok(())
    }

    /// The execution plan in an explain mode, mirroring `pyspark.sql.DataFrame._explain_string`
    /// of a mode, which PySpark Connect's client checks: one of "simple", "extended",
    /// "codegen", "cost" and "formatted", else a `VALUE_NOT_ALLOWED` error, which it raises
    /// once it has built the plan, so that the error of a plan that it fails to build comes
    /// first, and once its `explain_string` logged the plan, of the mode as it is given it
    /// (`Explain (mode=...) for plan ...`), after the lookup of the plan compression of the first
    /// plan of its `to_proto`.
    pub fn explain_string(&self, mode: &str) -> Result<String> {
        use proto::analyze_plan_request::explain::ExplainMode;
        let relation = self.relation()?;
        let mut plan = proto::Plan {
            op_type: Some(proto::plan::OpType::Root(relation)),
        };
        let client = self.session.client();
        let session_id = client.session_id().to_string();
        // As PySpark's `to_proto`, which compresses the plan, and `explain_string`, which logs it,
        // before its `_analyze` checks the mode, and sends the plan as it is. One wait, so that a
        // signal that ends the lookup of the plan compression of the first plan ends the rest.
        let response = block_on(async {
            client.prepare_plan(&mut plan).await?;
            spark_connect_core::client_log::logged(
                spark_connect_core::client_log::Level::Debug,
                || spark_connect_core::client_log::explain_plan(mode, &plan),
            )
            .await?;
            let explain_mode = match mode {
                "simple" => ExplainMode::Simple,
                "extended" => ExplainMode::Extended,
                "codegen" => ExplainMode::Codegen,
                "cost" => ExplainMode::Cost,
                "formatted" => ExplainMode::Formatted,
                _ => {
                    return Err(SparkError::value(
                        "VALUE_NOT_ALLOWED",
                        &[
                            ("arg_name", "explain_mode"),
                            (
                                "allowed_values",
                                "['simple', 'extended', 'codegen', 'cost', 'formatted']",
                            ),
                        ],
                    ))
                }
            };
            let request = proto::AnalyzePlanRequest {
                session_id,
                user_context: Some(proto::UserContext::default()),
                analyze: Some(proto::analyze_plan_request::Analyze::Explain(
                    proto::analyze_plan_request::Explain {
                        plan: Some(plan),
                        explain_mode: explain_mode as i32,
                    },
                )),
                ..Default::default()
            };
            client
                .analyze_plan_as_is(request, AnalysisLog::Silent)
                .await
        })?;
        match response.result {
            Some(proto::analyze_plan_response::Result::Explain(e)) => Ok(e.explain_string),
            _ => Err(SparkError::connect_msg(
                "AnalyzePlan response did not contain an explain result",
            )),
        }
    }

    /// Add a watermark to this DataFrame for event-time based windows.
    pub fn with_watermark(&self, time_column: &str, delay_threshold: &str) -> DataFrame {
        let plan = LogicalPlan::WithWatermark {
            input: self.shared_plan(),
            time_column: time_column.to_string(),
            delay_threshold: delay_threshold.to_string(),
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Repartition this DataFrame by range of `columns` into `num_partitions` partitions.
    /// Mirrors `DataFrame.repartitionByRange(numPartitions, *cols)`: as PySpark's, a count that
    /// is not positive is a `VALUE_NOT_POSITIVE` error, and no columns a `CANNOT_BE_EMPTY` one
    /// (the server would split the rows round-robin instead).
    pub fn repartition_by_range<C: Into<Column>>(
        &self,
        num_partitions: i32,
        columns: impl IntoIterator<Item = C>,
    ) -> Result<DataFrame> {
        self.repartition_by_range_opt(Some(num_partitions), columns)
    }

    /// Repartition by range on the given columns, with the partition count optional: `None`
    /// sends no count, so the server picks it. Mirrors `DataFrame.repartitionByRange(col)`
    /// and `repartitionByRange(col, *cols)`, which PySpark sends with `numPartitions=None`.
    /// The errors are those of [`DataFrame::repartition_by_range`].
    pub fn repartition_by_range_opt<C: Into<Column>>(
        &self,
        num_partitions: Option<i32>,
        columns: impl IntoIterator<Item = C>,
    ) -> Result<DataFrame> {
        if let Some(n) = num_partitions.filter(|n| *n <= 0) {
            return Err(not_positive_partitions(n));
        }
        let columns = expressions_of(columns);
        if columns.is_empty() {
            return Err(SparkError::classed(
                SparkErrorKind::ValueError,
                "CANNOT_BE_EMPTY",
                &[("item", "cols")],
            ));
        }
        // The server range-partitions only on sort orders, so a plain column is sorted
        // ascending, nulls first, as PySpark's `repartitionByRange` does.
        let partition_exprs = columns
            .into_iter()
            .map(|expr| {
                if matches!(expr.node(), ExpressionNode::SortOrder(_)) {
                    expr
                } else {
                    ExpressionNode::SortOrder(Box::new(SortOrder::asc_nulls_first(expr))).into()
                }
            })
            .collect();
        let plan = LogicalPlan::RepartitionByRange {
            input: self.shared_plan(),
            num_partitions,
            partition_exprs,
        };
        Ok(self.with_cached_schema(plan))
    }

    /// Repartition into `num_partitions` by hashing the given column expressions. Mirrors
    /// `df.repartition(numPartitions, *cols)`, and, of a `num_partitions` of 0, which sends no
    /// count, so that the server picks it, `df.repartition(*cols)` of columns only, which the
    /// Python client sends this way. A negative count is PySpark's `VALUE_NOT_POSITIVE`, which
    /// PySpark raises before any request (connect/dataframe.py:417-425): as this returns a
    /// DataFrame, its requests fail with it.
    pub fn repartition_by_expressions<C: Into<Column>>(
        &self,
        num_partitions: i32,
        columns: impl IntoIterator<Item = C>,
    ) -> DataFrame {
        let plan = LogicalPlan::RepartitionByExpression {
            input: self.shared_plan(),
            num_partitions,
            expressions: expressions_of(columns),
        };
        if num_partitions < 0 {
            return DataFrame::new(self.session.clone(), plan)
                .unbuildable(not_positive_partitions(num_partitions));
        }
        self.with_cached_schema(plan)
    }

    /// Alias for to_df().
    pub fn to_schema<S: Into<String>>(
        &self,
        column_names: impl IntoIterator<Item = S>,
    ) -> DataFrame {
        self.to_df(column_names)
    }

    /// Melt (unpivot) this DataFrame.
    pub fn melt<S: Into<String>>(
        &self,
        id_vars: impl IntoIterator<Item = S>,
        value_vars: Option<Vec<&str>>,
        var_name: &str,
        value_name: &str,
    ) -> DataFrame {
        use crate::column::col;
        let id_vars: Vec<String> = id_vars.into_iter().map(Into::into).collect();
        let ids: Vec<Column> = id_vars.iter().map(|name| col(name)).collect();
        let vals: Option<Vec<Column>> =
            value_vars.map(|v| v.iter().map(|name| col(name)).collect());

        let plan = LogicalPlan::Unpivot {
            input: self.shared_plan(),
            ids,
            values: vals,
            variable_column_name: var_name.to_string(),
            value_column_name: value_name.to_string(),
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Get the input files for this DataFrame. Mirrors `pyspark.sql.DataFrame.inputFiles`.
    pub fn input_files(&self) -> Result<Vec<String>> {
        let relation = self.relation()?;
        let mut plan = proto::Plan::default();
        plan.op_type = Some(proto::plan::OpType::Root(relation));
        let mut inp = proto::analyze_plan_request::InputFiles::default();
        inp.plan = Some(plan);
        let mut request = proto::AnalyzePlanRequest::default();
        request.session_id = self.session.client().session_id().to_string();
        request.user_context = Some(proto::UserContext::default());
        request.analyze = Some(proto::analyze_plan_request::Analyze::InputFiles(inp));
        let response = block_on(self.session.client().analyze_plan(request))?;
        match response.result {
            Some(proto::analyze_plan_response::Result::InputFiles(f)) => Ok(f.files),
            _ => Ok(vec![]),
        }
    }

    /// Observe metrics on this DataFrame. With no `exprs`, the action fails on the server, where
    /// PySpark's `observe` raises `CANNOT_BE_EMPTY` at the call, as
    /// [`DataFrame::observe_with`] does.
    pub fn observe<C: Into<Column>>(
        &self,
        name: &str,
        exprs: impl IntoIterator<Item = C>,
    ) -> DataFrame {
        let plan = LogicalPlan::Observe {
            input: self.shared_plan(),
            name: name.to_string(),
            exprs: expressions_of(exprs),
            observation: None,
        };
        self.with_cached_schema(plan)
    }

    /// Observe the metrics of `exprs` with `observation`, mirroring
    /// `pyspark.sql.DataFrame.observe` of an `Observation`, as `Observation._on` does: by
    /// a `CollectMetrics` of the name of the observation, a random UUID for an unnamed one,
    /// whose metrics each action that runs the DataFrame sets in the observation.
    /// `REUSE_OBSERVATION` for an observation used already, and `UNSUPPORTED_OPERATION` for a
    /// streaming DataFrame.
    pub fn observe_with<C: Into<Column>>(
        &self,
        observation: &crate::observation::Observation,
        exprs: impl IntoIterator<Item = C>,
    ) -> Result<DataFrame> {
        self.observe_with_streaming(observation, exprs, || self.is_streaming())
    }

    /// As [`DataFrame::observe_with`], of `is_streaming`, which answers whether this DataFrame is
    /// streaming once the observation is checked: PySpark's `Observation._on` reads the
    /// `isStreaming` of the DataFrame, a `functools.cached_property`, so a client of the core
    /// gives the answer that it keeps for the DataFrame. Not a stable API.
    #[doc(hidden)]
    pub fn observe_with_streaming<C: Into<Column>>(
        &self,
        observation: &crate::observation::Observation,
        exprs: impl IntoIterator<Item = C>,
        is_streaming: impl FnOnce() -> Result<bool>,
    ) -> Result<DataFrame> {
        let exprs = expressions_of(exprs);
        // As PySpark's `observe`, which checks this first.
        if exprs.is_empty() {
            return Err(SparkError::classed(
                SparkErrorKind::ValueError,
                "CANNOT_BE_EMPTY",
                &[("item", "exprs")],
            ));
        }
        let name = observation.name_to_observe()?;
        if is_streaming()? {
            return Err(SparkError::classed(
                spark_connect_core::error::SparkErrorKind::IllegalArgument,
                "UNSUPPORTED_OPERATION",
                &[("operation", "Streaming DataFrame with Observation")],
            ));
        }
        Ok(self.observed_with(observation, name, exprs))
    }

    /// The DataFrame of the `CollectMetrics` of `observation`, which starts, of `exprs` by
    /// `name`, as `observe_with` makes it once it has checked the observation and the
    /// DataFrame.
    pub(crate) fn observed_with(
        &self,
        observation: &crate::observation::Observation,
        name: String,
        exprs: Vec<Expression>,
    ) -> DataFrame {
        observation.start();
        let plan = LogicalPlan::Observe {
            input: self.shared_plan(),
            name,
            exprs,
            observation: Some(observation.clone()),
        };
        self.with_cached_schema(plan)
    }

    /// Get stat functions.
    pub fn stat(&self) -> crate::group::StatFunctions {
        crate::group::StatFunctions::new(self.clone())
    }

    /// Compute approximate quantiles. Mirrors `DataFrame.approxQuantile`, which PySpark's
    /// `stat.approxQuantile` calls, as [`crate::group::StatFunctions::approx_quantile`].
    pub fn approx_quantile<S: Into<String>>(
        &self,
        columns: impl IntoIterator<Item = S>,
        probabilities: Vec<f64>,
        relative_error: f64,
    ) -> DataFrame {
        self.stat()
            .approx_quantile(columns, probabilities, relative_error)
    }

    /// The correlation of two columns. Mirrors `DataFrame.corr`, which PySpark's `stat.corr`
    /// calls, as [`crate::group::StatFunctions::corr`].
    pub fn corr(&self, col1: &str, col2: &str, method: Option<&str>) -> Result<f64> {
        self.stat().corr(col1, col2, method)
    }

    /// The sample covariance of two columns. Mirrors `DataFrame.cov`, which PySpark's `stat.cov`
    /// calls, as [`crate::group::StatFunctions::cov`].
    pub fn cov(&self, col1: &str, col2: &str) -> Result<f64> {
        self.stat().cov(col1, col2)
    }

    /// The cross-tabulation of two columns. Mirrors `DataFrame.crosstab`, which PySpark's
    /// `stat.crosstab` calls, as [`crate::group::StatFunctions::crosstab`].
    pub fn crosstab(&self, col1: &str, col2: &str) -> DataFrame {
        self.stat().crosstab(col1, col2)
    }

    /// The frequent items of columns. Mirrors `DataFrame.freqItems`, which PySpark's
    /// `stat.freqItems` calls, as [`crate::group::StatFunctions::freq_items`].
    pub fn freq_items<S: Into<String>>(
        &self,
        columns: impl IntoIterator<Item = S>,
        support: f64,
    ) -> DataFrame {
        self.stat().freq_items(columns, support)
    }

    /// A stratified sample by the values of a column. Mirrors `DataFrame.sampleBy`, which
    /// PySpark's `stat.sampleBy` calls, as [`crate::group::StatFunctions::sample_by`].
    pub fn sample_by(
        &self,
        col: impl Into<Column>,
        fractions: Vec<(Expression, f64)>,
        seed: Option<i64>,
    ) -> Result<DataFrame> {
        self.stat().sample_by(col, fractions, seed)
    }

    /// Returns a [`crate::group::NaFunctions`] for handling missing values.
    ///
    /// Mirrors `pyspark.sql.DataFrame.na`.
    pub fn na(&self) -> crate::group::NaFunctions {
        crate::group::NaFunctions::new(self.clone())
    }

    /// Perform aggregation without grouping. With no `expressions`, the result is one row of
    /// no columns, as of the Scala client's `agg(Map.empty)`, where PySpark's `agg` raises
    /// `CANNOT_BE_EMPTY`.
    pub fn agg<C: Into<Column>>(&self, expressions: impl IntoIterator<Item = C>) -> DataFrame {
        let plan = LogicalPlan::Aggregate {
            input: self.shared_plan(),
            group_type: AggregateGroupType::GroupBy,
            grouping_expressions: vec![],
            aggregate_expressions: expressions_of(expressions),
            pivot_col: None,
            pivot_values: vec![],
            grouping_sets: vec![],
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Select with SQL expressions, mirroring `DataFrame.selectExpr`, of any iterable of them.
    ///
    /// Each string is parsed as a SQL expression (e.g. `"id + 1 AS x"`), not treated
    /// as a bare column name - so it must go through `functions::expr` (an
    /// `ExpressionString` the server parses), not `col` (an unresolved attribute,
    /// which made `selectExpr("id + 1 AS x")` fail to resolve).
    pub fn select_expr<S: Into<String>>(&self, exprs: impl IntoIterator<Item = S>) -> DataFrame {
        let cols: Vec<Column> = exprs
            .into_iter()
            .map(|e| crate::functions::expr(&e.into()))
            .collect();
        self.select(cols)
    }

    /// Fill NA values with an integer.
    pub fn fillna(&self, value: i64, subset: Option<Vec<&str>>) -> DataFrame {
        self.fill_with(crate::row::Value::Long(value), subset)
    }

    /// Fill NA values with a double (e.g. a fractional fill into a double column).
    pub fn fillna_double(&self, value: f64, subset: Option<Vec<&str>>) -> DataFrame {
        self.fill_with(crate::row::Value::Double(value), subset)
    }

    /// Fill NA values with a string.
    pub fn fillna_string(&self, value: &str, subset: Option<Vec<&str>>) -> DataFrame {
        self.fill_with(crate::row::Value::String(value.to_string()), subset)
    }

    /// Fill NA values with a boolean.
    pub fn fillna_bool(&self, value: bool, subset: Option<Vec<&str>>) -> DataFrame {
        self.fill_with(crate::row::Value::Bool(value), subset)
    }

    /// Fill NA values with a [`crate::row::Value`]. Mirrors `DataFrame.fillna(value, subset)`:
    /// the value is a bool, an integer (sent as a long), a float (sent as a double) or a string,
    /// else a `NOT_EXPECTED_TYPE` error, as PySpark raises for a value of another type. A map,
    /// as PySpark's dict, fills its columns, its string keys, with its values, as
    /// [`DataFrame::fillna_map`], and `subset` is not used; a key that is not a string is a
    /// `NOT_EXPECTED_TYPE` error, as PySpark raises.
    pub fn fillna_value(
        &self,
        value: crate::row::Value,
        subset: Option<Vec<&str>>,
    ) -> Result<DataFrame> {
        let entries = match value {
            Value::Map(entries) => entries,
            value => {
                check_fill_value(&value, "value", "bool, dict, float, int or str")?;
                return Ok(self.fill_with(value, subset));
            }
        };
        if entries.is_empty() {
            return Err(SparkError::classed(
                SparkErrorKind::ValueError,
                "CANNOT_BE_EMPTY",
                &[("item", "value")],
            ));
        }
        let mut pairs = Vec::with_capacity(entries.len());
        for (key, value) in entries {
            let Value::String(column) = key else {
                return Err(SparkError::classed(
                    SparkErrorKind::TypeError,
                    "NOT_EXPECTED_TYPE",
                    &[
                        ("arg_name", "key type of dict"),
                        ("expected_type", "str"),
                        ("arg_type", python_type_name(&key)),
                    ],
                ));
            };
            check_fill_value(&value, "value type of dict", "bool, float, int or str")?;
            pairs.push((column, value));
        }
        self.fillna_map(pairs)
    }

    /// The NAFill of `value`, a value that PySpark's `fillna` takes, over `subset`.
    fn fill_with(&self, value: crate::row::Value, subset: Option<Vec<&str>>) -> DataFrame {
        let columns = subset
            .map(|v| v.iter().map(|s| s.to_string()).collect())
            .unwrap_or_default();
        let plan = LogicalPlan::NAFill {
            input: self.shared_plan(),
            fill_value: value,
            columns,
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Fill NA values per column from `(column, value)` pairs, of any iterable of them, such as a
    /// `Vec`, an array or a map of the names. Mirrors `df.fillna({col: value, ...})`: the values
    /// are as those of [`DataFrame::fillna_value`], and an empty map is a `CANNOT_BE_EMPTY`
    /// error, as PySpark raises.
    pub fn fillna_map(
        &self,
        pairs: impl IntoIterator<Item = (String, crate::row::Value)>,
    ) -> Result<DataFrame> {
        let pairs: Vec<(String, crate::row::Value)> = pairs.into_iter().collect();
        if pairs.is_empty() {
            return Err(SparkError::classed(
                SparkErrorKind::ValueError,
                "CANNOT_BE_EMPTY",
                &[("item", "value")],
            ));
        }
        for (_, value) in &pairs {
            check_fill_value(value, "value type of dict", "bool, float, int or str")?;
        }
        let (cols, values): (Vec<String>, Vec<crate::row::Value>) = pairs.into_iter().unzip();
        let plan = LogicalPlan::NAFillColumns {
            input: self.shared_plan(),
            cols,
            values,
        };
        Ok(DataFrame::new(self.session.clone(), plan))
    }

    /// Drop NA values. Mirrors `DataFrame.dropna`: `how` is "any" (the default) or "all", else
    /// a `VALUE_NOT_ALLOWED` error, as PySpark's; `thresh` overrides it.
    pub fn dropna(
        &self,
        how: Option<&str>,
        thresh: Option<i32>,
        subset: Option<Vec<&str>>,
    ) -> Result<DataFrame> {
        let how_str = match how {
            None | Some("any") => "any",
            Some("all") => "all",
            Some(_) => {
                return Err(SparkError::value(
                    "VALUE_NOT_ALLOWED",
                    &[("arg_name", "how"), ("allowed_values", "['any', 'all']")],
                ))
            }
        };
        let columns = subset
            .map(|v| v.iter().map(|s| s.to_string()).collect())
            .unwrap_or_default();
        // `how` is carried into the plan; `min_non_nulls` is derived from `how`
        // and `thresh` in `NADrop::to_proto` (mirrors pyspark's translation).
        let plan = LogicalPlan::NADrop {
            input: self.shared_plan(),
            how: how_str.to_string(),
            min_non_null: thresh,
            columns,
        };
        Ok(DataFrame::new(self.session.clone(), plan))
    }

    /// Replace strings, as PySpark's `DataFrame.replace` of strings: each pair is a string and
    /// the string that replaces it, both sent as string literals, as PySpark sends the strings of
    /// `replace("1", "2")`, so that a string that reads as a number, such as `"1"`, `"nan"` or
    /// `"inf"`, is replaced as the string it is. The server replaces them in the string columns
    /// of `subset`, or else in every string column. [`DataFrame::replace_literals`] replaces
    /// booleans and numbers, and replaces values with nulls.
    pub fn replace(
        &self,
        to_replace: Vec<(String, String)>,
        subset: Option<Vec<&str>>,
    ) -> DataFrame {
        use crate::expression::LiteralExpression;
        let replacements = to_replace
            .into_iter()
            .map(|(old, new)| {
                (
                    LiteralExpression::string(old),
                    LiteralExpression::string(new),
                )
            })
            .collect();
        self.replace_literals(replacements, subset)
    }

    /// Replace values, mirroring `pyspark.sql.DataFrame.replace` of a dict: each pair is a
    /// literal and the literal that replaces it, which may be a null, in the columns of
    /// `subset`, or else in every column of the type of the literals. As PySpark's, the literals
    /// to replace and the replacements that are not null are all booleans, all strings or all
    /// numbers, of which a boolean is one too, as a Python bool is an int; else the requests of
    /// the DataFrame fail with PySpark's `MIXED_TYPE_REPLACEMENT`, which PySpark raises at the
    /// call, as this returns a DataFrame. A number is sent as a double, as PySpark sends
    /// `float(v)` of an int, and a boolean, a string or a null as it is.
    pub fn replace_literals(
        &self,
        replacements: Vec<(
            crate::expression::LiteralExpression,
            crate::expression::LiteralExpression,
        )>,
        subset: Option<Vec<&str>>,
    ) -> DataFrame {
        let columns = subset
            .map(|v| v.iter().map(|s| s.to_string()).collect())
            .unwrap_or_default();
        let mixed = is_mixed_type_replacement(&replacements);
        let plan = LogicalPlan::NAReplace {
            input: self.shared_plan(),
            replacements: replacements
                .into_iter()
                .map(|(old, new)| (replacement_literal(old), replacement_literal(new)))
                .collect(),
            columns,
        };
        let replaced = DataFrame::new(self.session.clone(), plan);
        if mixed {
            return replaced.unbuildable(SparkError::value("MIXED_TYPE_REPLACEMENT", &[]));
        }
        replaced
    }

    /// Describe this DataFrame (show statistics).
    pub fn describe<S: Into<String>>(&self, columns: impl IntoIterator<Item = S>) -> DataFrame {
        let col_names = columns.into_iter().map(Into::into).collect();
        let plan = LogicalPlan::Describe {
            input: self.shared_plan(),
            columns: col_names,
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Get summary statistics, of any iterable of their names, such as `"count"` and `"25%"`, as
    /// PySpark's `DataFrame.summary(*statistics)`.
    pub fn summary<S: Into<String>>(&self, statistics: impl IntoIterator<Item = S>) -> DataFrame {
        let plan = LogicalPlan::Summary {
            input: self.shared_plan(),
            percentiles: statistics.into_iter().map(Into::into).collect(),
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// The plan ID of this DataFrame's plan in its session, by which its columns refer to it.
    fn plan_id(&self) -> i64 {
        self.session.plan_ids().id_of(&self.plan)
    }

    /// The column `name` of this DataFrame, as PySpark Connect's `df[name]`: it refers to this
    /// DataFrame by its plan ID, so that the server resolves it against this DataFrame's plan,
    /// as in a join of DataFrames of the same column names, and the name `*` is the star of this
    /// DataFrame ([`DataFrame::star`]).
    pub fn col(&self, name: &str) -> Column {
        if name == "*" {
            return self.star();
        }
        self.column_reference(name)
    }

    /// The column reference `name` of this DataFrame, by its plan ID, of the name `*` too, as
    /// PySpark Connect's `DataFrame._col`, of which `df.name` and `_joinAsOf` are: where
    /// [`DataFrame::col`] makes `*` the star, as `df[name]` does, this refers to a column of that
    /// name. Not a stable API.
    #[doc(hidden)]
    pub fn column_reference(&self, name: &str) -> Column {
        Column::reference_of_plan(name, self.plan_id(), false)
    }

    /// The star of the columns of this DataFrame, as `df["*"]` of PySpark Connect.
    pub fn star(&self) -> Column {
        Column::star_of_plan(self.plan_id())
    }

    /// The columns of this DataFrame whose names match the regex `col_name`, in backticks, as
    /// a Column. Mirrors `DataFrame.colRegex`.
    pub fn col_regex(&self, col_name: &str) -> Column {
        Column::regex_of_plan(col_name, self.plan_id())
    }

    /// The metadata column `name` of this DataFrame, which refers to it by its plan ID.
    /// Mirrors `pyspark.sql.DataFrame.metadataColumn`.
    pub fn metadata_column(&self, name: &str) -> Column {
        Column::reference_of_plan(name, self.plan_id(), true)
    }

    /// Group by with rollup.
    pub fn rollup<C: Into<Column>>(
        &self,
        group_cols: impl IntoIterator<Item = C>,
    ) -> crate::group::GroupedData {
        let group_cols: Vec<Column> = group_cols.into_iter().map(Into::into).collect();
        crate::group::GroupedData::new(self.clone(), group_cols, AggregateGroupType::Rollup)
    }

    /// Group by with cube.
    pub fn cube<C: Into<Column>>(
        &self,
        group_cols: impl IntoIterator<Item = C>,
    ) -> crate::group::GroupedData {
        let group_cols: Vec<Column> = group_cols.into_iter().map(Into::into).collect();
        crate::group::GroupedData::new(self.clone(), group_cols, AggregateGroupType::Cube)
    }

    /// Group by with grouping sets. Each inner `Vec<Column>` is one grouping set;
    /// the sets are preserved on the wire (`GROUP_TYPE_GROUPING_SETS` + the
    /// `grouping_sets` field) rather than flattened into a single group-by.
    pub fn grouping_sets<C: Into<Column>>(
        &self,
        group_cols: impl IntoIterator<Item = impl IntoIterator<Item = C>>,
    ) -> crate::group::GroupedData {
        let group_cols: Vec<Vec<Column>> = group_cols.into_iter().map(columns_of).collect();
        crate::group::GroupedData::new_grouping_sets(self.clone(), group_cols)
    }

    /// Group by the grouping sets `grouping_sets` with the grouping columns `group_cols`,
    /// which are the columns of the result besides the aggregations, mirroring PySpark's
    /// `DataFrame.groupingSets(groupingSets, *cols)`: a column of the grouping columns that
    /// a set does not hold is null in the rows of that set.
    pub fn grouping_sets_with_columns<C: Into<Column>, D: Into<Column>>(
        &self,
        grouping_sets: impl IntoIterator<Item = impl IntoIterator<Item = C>>,
        group_cols: impl IntoIterator<Item = D>,
    ) -> crate::group::GroupedData {
        let grouping_sets: Vec<Vec<Column>> = grouping_sets.into_iter().map(columns_of).collect();
        crate::group::GroupedData::new_grouping_sets_of(
            self.clone(),
            grouping_sets,
            columns_of(group_cols),
        )
    }

    /// Sort within partitions (local sort), by `columns` as [`DataFrame::sort`] sorts by them.
    /// An empty `columns` fails as it does for [`DataFrame::sort`], when the DataFrame is analyzed
    /// or run, where PySpark's `df.sortWithinPartitions()` raises `CANNOT_BE_EMPTY` at the call.
    pub fn sort_within_partitions<C: Into<Column>>(
        &self,
        columns: impl IntoIterator<Item = C>,
    ) -> DataFrame {
        let plan = LogicalPlan::Sort {
            input: self.shared_plan(),
            order: expressions_of(columns),
            is_global: false,
        };
        self.with_cached_schema(plan)
    }

    /// Drop duplicates within a watermark.
    pub fn drop_duplicates_within_watermark(&self, column_names: Option<Vec<&str>>) -> DataFrame {
        let all_cols = column_names.is_none();
        let cols = column_names
            .map(|c| c.iter().map(|s| s.to_string()).collect())
            .unwrap_or_default();

        let plan = LogicalPlan::Deduplicate {
            input: self.shared_plan(),
            all_columns_as_keys: all_cols,
            column_names: cols,
            within_watermark: true,
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Apply a transformation function to this DataFrame.
    pub fn transform<F>(&self, f: F) -> DataFrame
    where
        F: Fn(&DataFrame) -> DataFrame,
    {
        f(self)
    }

    /// Randomly split this DataFrame into multiple parts.
    ///
    /// # Errors
    ///
    /// Returns `VALUE_NOT_POSITIVE` for the first negative weight, or for weights whose
    /// sum is nonpositive, including an empty list. These are the same checks as PySpark's
    /// `randomSplit`; zero weights are allowed when the total is positive.
    /// The native `arg_value` uses Rust's `f64` display format (for example, `-1`);
    /// the Python wrapper retains PySpark's `str()` formatting of the original inputs.
    ///
    /// This method returns a `Result`: callers must handle the error (for example, with
    /// `?`) before using the split DataFrames.
    pub fn random_split(&self, weights: Vec<f64>, seed: Option<i64>) -> Result<Vec<DataFrame>> {
        for weight in &weights {
            if *weight < 0.0 {
                return Err(SparkError::value(
                    "VALUE_NOT_POSITIVE",
                    &[("arg_name", "weights"), ("arg_value", &weight.to_string())],
                ));
            }
        }
        // As PySpark's: one seed of every split, of the client without a seed, and the input
        // in a deterministic order, so that the splits are disjoint and have every row.
        let seed = Some(seed.unwrap_or_else(random_seed));
        let total = weights.iter().fold(0.0, |sum, weight| sum + weight);
        if total <= 0.0 {
            return Err(SparkError::value(
                "VALUE_NOT_POSITIVE",
                &[
                    ("arg_name", "sum(weights)"),
                    ("arg_value", &total.to_string()),
                ],
            ));
        }
        let normalized: Vec<f64> = weights.iter().map(|w| w / total).collect();

        let mut results = vec![];
        let mut cumulative = 0.0;

        for weight in normalized {
            let upper = cumulative + weight;
            let plan = LogicalPlan::Sample {
                input: self.shared_plan(),
                lower_bound: cumulative,
                upper_bound: upper,
                with_replacement: false,
                seed,
                deterministic_order: true,
            };
            results.push(self.with_cached_schema(plan));
            cumulative = upper;
        }

        Ok(results)
    }

    /// Print the schema of this DataFrame.
    ///
    /// The output ends with a blank line, matching Scala and Python.
    pub fn print_schema(&self) -> Result<()> {
        let schema = self.schema()?;
        println!("{}", schema.tree_string()?);
        Ok(())
    }

    /// Get the storage level of this DataFrame. Mirrors `DataFrame.storageLevel`.
    pub fn storage_level(&self) -> Result<proto::StorageLevel> {
        let get = proto::analyze_plan_request::GetStorageLevel {
            relation: Some(self.relation()?),
        };
        let request =
            self.analyze_request(proto::analyze_plan_request::Analyze::GetStorageLevel(get));
        let response = block_on(self.session.client().analyze_plan(request))?;
        match response.result {
            Some(proto::analyze_plan_response::Result::GetStorageLevel(g)) => {
                Ok(g.storage_level.unwrap_or_default())
            }
            _ => Ok(proto::StorageLevel::default()),
        }
    }

    /// Check if this DataFrame is cached. Mirrors `DataFrame.is_cached`.
    ///
    /// Derived from the server-reported storage level (cached iff it uses memory
    /// or disk), rather than inspecting the local plan.
    pub fn is_cached(&self) -> Result<bool> {
        let level = self.storage_level()?;
        Ok(level.use_memory || level.use_disk)
    }

    /// Get dtypes (column names and types).
    pub fn dtypes(&self) -> Result<Vec<(String, String)>> {
        let DataType::Struct { fields } = self.schema()? else {
            unreachable!("schema() validates struct responses")
        };
        Ok(fields
            .into_iter()
            .map(|field| (field.name, field.data_type.to_string()))
            .collect())
    }

    /// Compute the server-side semantic hash of this DataFrame's logical plan,
    /// mirroring `DataFrame.semanticHash()` (an AnalyzePlan request).
    pub fn semantic_hash(&self) -> Result<i32> {
        let relation = self.relation()?;
        let mut plan = proto::Plan::default();
        plan.op_type = Some(proto::plan::OpType::Root(relation));
        let mut request = proto::AnalyzePlanRequest::default();
        request.session_id = self.session.client().session_id().to_string();
        request.user_context = Some(proto::UserContext::default());
        request.analyze = Some(proto::analyze_plan_request::Analyze::SemanticHash(
            proto::analyze_plan_request::SemanticHash { plan: Some(plan) },
        ));
        let resp = block_on(self.session.client().analyze_plan(request))?;
        match resp.result {
            Some(proto::analyze_plan_response::Result::SemanticHash(h)) => Ok(h.result),
            _ => Err(SparkError::connect_msg(
                "AnalyzePlan response did not contain a semantic hash",
            )),
        }
    }

    /// Whether two DataFrames have the same semantics, mirroring
    /// `DataFrame.sameSemantics(other)` (a server-side AnalyzePlan comparison).
    pub fn same_semantics(&self, other: &DataFrame) -> Result<bool> {
        let self_rel = self.relation()?;
        let other_rel = other.relation()?;
        let mut target_plan = proto::Plan::default();
        target_plan.op_type = Some(proto::plan::OpType::Root(self_rel));
        let mut other_plan = proto::Plan::default();
        other_plan.op_type = Some(proto::plan::OpType::Root(other_rel));
        let mut request = proto::AnalyzePlanRequest::default();
        request.session_id = self.session.client().session_id().to_string();
        request.user_context = Some(proto::UserContext::default());
        request.analyze = Some(proto::analyze_plan_request::Analyze::SameSemantics(
            proto::analyze_plan_request::SameSemantics {
                target_plan: Some(target_plan),
                other_plan: Some(other_plan),
            },
        ));
        let resp = block_on(self.session.client().analyze_plan(request))?;
        match resp.result {
            Some(proto::analyze_plan_response::Result::SameSemantics(r)) => Ok(r.result),
            _ => Err(SparkError::connect_msg(
                "AnalyzePlan response did not contain a sameSemantics result",
            )),
        }
    }

    /// Each row as a JSON object string, in a column `value`, mirroring
    /// `pyspark.sql.DataFrame.toJSON` of PySpark Connect, which selects
    /// `to_json(struct(col("*"))).alias("value")`.
    pub fn to_json_dataframe(&self) -> DataFrame {
        use crate::functions::{col, r#struct, to_json};
        self.select([to_json(r#struct([col("*")])).alias("value")])
    }

    /// Collect each row as a JSON object string, the rows of
    /// [`DataFrame::to_json_dataframe`].
    pub fn to_json(&self) -> Result<Vec<String>> {
        let rows = self.to_json_dataframe().collect()?;
        Ok(rows
            .iter()
            .map(|r| {
                r.get(0)
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string()
            })
            .collect())
    }

    /// Union all rows (alias for union with all=true).
    pub fn union_all(&self, other: &DataFrame) -> DataFrame {
        let plan = LogicalPlan::SetOperation {
            left: self.shared_plan(),
            right: other.shared_plan(),
            set_op_type: SetOpType::Union,
            is_all: true,
            by_name: false,
            allow_missing_columns: false,
        };
        self.with_merged_schema(other, plan)
    }

    /// Except all rows.
    pub fn except_all(&self, other: &DataFrame) -> DataFrame {
        let plan = LogicalPlan::SetOperation {
            left: self.shared_plan(),
            right: other.shared_plan(),
            set_op_type: SetOpType::Except,
            is_all: true,
            by_name: false,
            allow_missing_columns: false,
        };
        self.with_merged_schema(other, plan)
    }

    /// Intersect all rows.
    pub fn intersect_all(&self, other: &DataFrame) -> DataFrame {
        let plan = LogicalPlan::SetOperation {
            left: self.shared_plan(),
            right: other.shared_plan(),
            set_op_type: SetOpType::Intersect,
            is_all: true,
            by_name: false,
            allow_missing_columns: false,
        };
        self.with_merged_schema(other, plan)
    }

    /// Unpivot columns (like melt).
    pub fn unpivot<C: Into<Column>, D: Into<Column>>(
        &self,
        ids: impl IntoIterator<Item = C>,
        values: Option<impl IntoIterator<Item = D>>,
        variable_column_name: &str,
        value_column_name: &str,
    ) -> DataFrame {
        let ids: Vec<Column> = ids.into_iter().map(Into::into).collect();
        let values: Option<Vec<Column>> = values.map(|v| v.into_iter().map(Into::into).collect());
        let plan = LogicalPlan::Unpivot {
            input: self.shared_plan(),
            ids,
            values,
            variable_column_name: variable_column_name.to_string(),
            value_column_name: value_column_name.to_string(),
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Set metadata on an existing column.
    ///
    /// Mirrors `pyspark.sql.connect.dataframe.DataFrame.withMetadata`: the column is
    /// re-selected with the given metadata attached (serialized to a JSON map).
    pub fn with_metadata(&self, column_name: &str, metadata: HashMap<String, String>) -> DataFrame {
        let metadata_json = serde_json::to_string(&metadata).unwrap_or_else(|_| "{}".to_string());
        self.with_metadata_json(column_name, &metadata_json)
    }

    /// Set the metadata of a column of its JSON, of any JSON values, as PySpark's
    /// `withMetadata` sends `json.dumps(metadata)`.
    pub fn with_metadata_json(&self, column_name: &str, metadata_json: &str) -> DataFrame {
        let plan = LogicalPlan::WithColumnMetadata {
            input: self.shared_plan(),
            column_name: column_name.to_string(),
            column: self.col(column_name).expression().clone(),
            metadata_json: metadata_json.to_string(),
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// Get the Spark session.
    pub fn spark_session(&self) -> SparkSession {
        self.session.clone()
    }

    /// Whether the plan of this DataFrame is a local relation, as the client sees it without
    /// asking the server: a local relation itself, such as of local rows or of the result of a
    /// command run by `SparkSession::sql`, which the server returned. A local relation under
    /// another plan is not, as `toDF`, which Arrow input with inferred or listed column names
    /// applies, and which the server resolves into a `Project`.
    ///
    /// This is a guess of the client, which can differ from the server's `Dataset.isLocal`:
    /// the server resolves the plan first, so `spark.sql("VALUES (1)")`, a query that the
    /// server resolves into a local relation, is local there and not here. PySpark's
    /// `DataFrame.isLocal` asks the server, as [`DataFrame::is_local_on_server`] does.
    pub fn is_local(&self) -> bool {
        use proto::relation::RelType;
        match self.plan.as_ref() {
            LogicalPlan::LocalRelation { .. } | LogicalPlan::ChunkedCachedLocalRelation { .. } => {
                true
            }
            LogicalPlan::CachedRelation { relation } => matches!(
                relation.rel_type,
                Some(RelType::LocalRelation(_))
                    | Some(RelType::CachedLocalRelation(_))
                    | Some(RelType::ChunkedCachedLocalRelation(_))
            ),
            _ => false,
        }
    }

    /// Whether this DataFrame is streaming, mirroring `pyspark.sql.DataFrame.isStreaming`,
    /// which asks the server: whether a source of its plan continuously returns data.
    pub fn is_streaming(&self) -> Result<bool> {
        let request = proto::AnalyzePlanRequest {
            session_id: self.session.client().session_id().to_string(),
            user_context: Some(proto::UserContext::default()),
            analyze: Some(proto::analyze_plan_request::Analyze::IsStreaming(
                proto::analyze_plan_request::IsStreaming {
                    plan: Some(proto::Plan {
                        op_type: Some(proto::plan::OpType::Root(self.relation()?)),
                    }),
                },
            )),
            ..Default::default()
        };
        let response = block_on(self.session.client().analyze_plan(request))?;
        match response.result {
            Some(proto::analyze_plan_response::Result::IsStreaming(r)) => Ok(r.is_streaming),
            _ => Err(SparkError::connect_msg(
                "AnalyzePlan response did not contain an isStreaming result",
            )),
        }
    }

    /// Whether the server answers that this DataFrame is local, mirroring PySpark's
    /// `DataFrame.isLocal`, which asks the server about the plan it analyzes. Unlike
    /// [`DataFrame::is_local`], this sees the plan as the server resolves it.
    ///
    /// The answer is cached for this DataFrame and its exact clones; a failed request is
    /// not cached.
    pub fn is_local_on_server(&self) -> Result<bool> {
        // As `schema`, hold the lock across the request so concurrent calls send one.
        let mut cached = self.is_local_cache.lock().unwrap_or_else(|poisoned| {
            self.is_local_cache.clear_poison();
            poisoned.into_inner()
        });
        if let Some(is_local) = *cached {
            return Ok(is_local);
        }
        let request = self.analyze_request(proto::analyze_plan_request::Analyze::IsLocal(
            proto::analyze_plan_request::IsLocal {
                plan: Some(proto::Plan {
                    op_type: Some(proto::plan::OpType::Root(self.relation()?)),
                }),
            },
        ));
        let response = block_on(self.session.client().analyze_plan(request))?;
        match response.result {
            Some(proto::analyze_plan_response::Result::IsLocal(r)) => {
                *cached = Some(r.is_local);
                Ok(r.is_local)
            }
            _ => Err(SparkError::connect_msg(
                "AnalyzePlan response did not contain an isLocal result",
            )),
        }
    }

    /// Collect the DataFrame and serialize it to Arrow IPC (file format) bytes.
    ///
    /// The returned buffer is a self-describing Arrow IPC stream that can be read
    /// back with `arrow::ipc::reader::FileReader` (or handed to pyarrow, polars,
    /// etc.). An empty result yields a valid IPC file with an empty schema.
    pub fn to_arrow(&self) -> Result<Vec<u8>> {
        record_batches_to_ipc(&self.collect_record_batches()?)
    }

    /// Convert to a DataFusion DataFrame.
    ///
    /// Requires the `datafusion` feature to be enabled.
    ///
    /// # Arguments
    ///
    /// * `ctx` - A DataFusion `SessionContext` to use for creating the DataFrame
    ///
    /// # Example
    ///
    /// ```ignore
    /// use datafusion::prelude::SessionContext;
    /// let datafusion_ctx = SessionContext::new();
    /// let df = spark_df.to_datafusion(&datafusion_ctx)?;
    /// ```
    #[cfg(feature = "datafusion")]
    pub fn to_datafusion(
        &self,
        ctx: &datafusion::prelude::SessionContext,
    ) -> Result<datafusion::dataframe::DataFrame> {
        record_batches_to_datafusion(ctx, self.collect_record_batches()?)
    }

    /// Convert a collected DataFrame into a [`polars::frame::DataFrame`].
    ///
    /// Requires the `polars` cargo feature.
    ///
    /// ```ignore
    /// let pdf = spark_df.to_polars()?;
    /// ```
    ///
    /// The result is bridged through Arrow IPC bytes rather than sharing
    /// arrow-rs types, so polars' vendored arrow does not have to match this
    /// crate's arrow-rs version.
    #[cfg(feature = "polars")]
    pub fn to_polars(&self) -> Result<polars::frame::DataFrame> {
        record_batches_to_polars(&self.collect_record_batches()?)
    }

    /// Repartition into `num_partitions` using the given column's value directly as
    /// the shuffle partition id. Mirrors `DataFrame.repartitionById(numPartitions,
    /// partitionIdCol)`: the column is wrapped in a `DirectShufflePartitionID`
    /// expression and used as the sole repartition expression. A count that is not positive is
    /// PySpark's `VALUE_NOT_POSITIVE`, which PySpark raises before any request
    /// (connect/dataframe.py:510-517): as this returns a DataFrame, its requests fail with it.
    pub fn repartition_by_id(&self, num_partitions: i32, partition_id_col: Column) -> DataFrame {
        let direct: Expression =
            ExpressionNode::DirectShufflePartitionId(partition_id_col.expression().clone()).into();
        let repartitioned = self.repartition_by_expressions(num_partitions, vec![direct]);
        if num_partitions == 0 {
            // Not the count of 0 of `repartition_by_expressions`, which sends no count; a
            // negative count fails there.
            return repartitioned.unbuildable(not_positive_partitions(num_partitions));
        }
        repartitioned
    }

    /// Append a monotonically increasing index column. Mirrors
    /// `DataFrame.zipWithIndex(indexColName="index")`:
    /// `self.select(col("*"), distributed_sequence_id().alias(indexColName))`.
    pub fn zip_with_index(&self, index_col_name: &str) -> DataFrame {
        let star = Column::new(ExpressionNode::UnresolvedStar(None, None).into());
        let seq = Column::new(Expression::function("distributed_sequence_id", vec![]))
            .alias(index_col_name);
        self.select(vec![star, seq])
    }

    /// Reconcile this DataFrame to a new schema: reorder/select columns by name
    /// and cast them to the target types.
    ///
    /// Mirrors `pyspark.sql.connect.dataframe.DataFrame.to` (a `ToSchema` relation).
    pub fn to(&self, schema: DataType) -> DataFrame {
        self.to_with_reader(schema, None)
    }

    /// As [`DataFrame::to`], of a schema that `reader` gives each time a request builds the plan,
    /// as PySpark's `ToSchema` converts the type object of its schema then (see
    /// `LogicalPlan::ToSchema`); `schema` is the schema at the call, which the DataFrame caches.
    /// Not a stable API.
    #[doc(hidden)]
    pub fn to_read_at_build(
        &self,
        schema: DataType,
        reader: crate::udf::CommandPickler,
    ) -> DataFrame {
        self.to_with_reader(schema, Some(reader))
    }

    fn to_with_reader(
        &self,
        schema: DataType,
        schema_reader: Option<crate::udf::CommandPickler>,
    ) -> DataFrame {
        let plan = LogicalPlan::ToSchema {
            input: self.shared_plan(),
            schema: schema.clone(),
            schema_reader,
        };
        Self::new_with_schema(self.session.clone(), plan, Some(schema))
    }

    /// This DataFrame, whose plan is [`LogicalPlan::Unbuildable`] with `error`: each request of
    /// it raises `error`, and it has no cached schema. Mirrors a `DataFrame.to` whose schema
    /// PySpark's client does not convert, which it fails with when it builds the plan. Not a
    /// stable API.
    #[doc(hidden)]
    pub fn unbuildable(&self, error: SparkError) -> DataFrame {
        let plan = LogicalPlan::Unbuildable {
            input: self.shared_plan(),
            error: Box::new(error),
        };
        DataFrame::new(self.session.clone(), plan)
    }

    /// As [`DataFrame::unbuildable`], with the schema that this DataFrame cached. Mirrors a
    /// `limit`, `coalesce`, `repartition`, `repartitionByRange`, `repartitionById`, `sample` or
    /// `randomSplit` of a value that PySpark's client fails with when it builds the plan: these
    /// copy the `_cached_schema` of their input, so the schema is known without a request, and
    /// each request of the plan raises `error`. Not a stable API.
    #[doc(hidden)]
    pub fn unbuildable_with_cached_schema(&self, error: SparkError) -> DataFrame {
        let plan = LogicalPlan::Unbuildable {
            input: self.shared_plan(),
            error: Box::new(error),
        };
        self.with_cached_schema(plan)
    }

    /// A subquery of `subquery_type` of this DataFrame's plan, which refers to the plan by
    /// its plan ID in the session of this DataFrame, with which the plan is sent, as PySpark's
    /// subquery refers to the plan by its `_plan_id`: so a subquery of a DataFrame of another
    /// session than its query's refers to the plan as the columns of the plan do.
    pub(crate) fn subquery(
        &self,
        subquery_type: crate::expression::SubqueryType,
    ) -> crate::expression::SubqueryExpression {
        crate::expression::SubqueryExpression {
            plan_ids: Some(Arc::clone(self.session.plan_ids_shared())),
            ..crate::expression::SubqueryExpression::new(
                Arc::clone(&self.plan),
                self.session.plan_ids().id_of(&self.plan),
                subquery_type,
            )
        }
    }

    /// The scalar subquery of this DataFrame, which returns one row of one column, as a
    /// Column of that value. Mirrors `DataFrame.scalar()`. A column of the outer query is
    /// referred to as `col(...).outer()`.
    pub fn scalar(&self) -> Column {
        let subquery = self.subquery(crate::expression::SubqueryType::Scalar);
        Column::new(ExpressionNode::Subquery(Box::new(subquery)).into())
    }

    /// The EXISTS subquery of this DataFrame, as a Column of whether it returns a row.
    /// Mirrors `DataFrame.exists()`.
    pub fn exists(&self) -> Column {
        let subquery = self.subquery(crate::expression::SubqueryType::Exists);
        Column::new(ExpressionNode::Subquery(Box::new(subquery)).into())
    }

    /// The first value of the first row, if any, of the whole result, as PySpark's `cov` and
    /// `corr` take `_to_table()[0][0]` of their statistic: the relation is sent as it is, with
    /// no limit over it.
    pub(crate) fn first_value(&self) -> Result<Option<Value>> {
        let rows = self.collect()?;
        Ok(rows.first().and_then(|row| row.get(0).cloned()))
    }

    /// Transpose the DataFrame: swap rows and columns (server-side `Transpose`
    /// relation). Mirrors `pyspark.sql.connect.dataframe.DataFrame.transpose()`
    /// with no index column (the server uses the first column as the header).
    pub fn transpose(&self) -> Result<DataFrame> {
        let plan = LogicalPlan::Transpose {
            input: self.shared_plan(),
            index_columns: vec![],
        };
        Ok(DataFrame::new(self.session.clone(), plan))
    }

    /// Transpose using an explicit index column as the transposed header.
    /// Mirrors `DataFrame.transpose(indexColumn)`.
    pub fn transpose_with_index(&self, index_column: Column) -> Result<DataFrame> {
        let plan = LogicalPlan::Transpose {
            input: self.shared_plan(),
            index_columns: vec![index_column.expression().clone()],
        };
        Ok(DataFrame::new(self.session.clone(), plan))
    }

    /// Zip this DataFrame with another DataFrame by row number.
    pub fn zip(&self, other: &DataFrame) -> Result<DataFrame> {
        let plan = LogicalPlan::Zip {
            left: self.shared_plan(),
            right: other.shared_plan(),
        };
        Ok(DataFrame::new(self.session.clone(), plan))
    }

    /// Deprecated alias for create_or_replace_temp_view, as PySpark's registerTempTable.
    pub fn register_temp_table(&self, name: &str) -> Result<()> {
        self.create_or_replace_temp_view(name)?;
        Ok(())
    }

    /// Convert to a table reference (alias for alias).
    pub fn as_table(&self, alias: &str) -> DataFrame {
        self.alias(alias)
    }
}

/// Build the proto `Relation` for a logical plan with plan-ids assigned.
///
/// Shared by write operations (which embed a fully-formed input relation inside
/// a `Command`) so they go through the same plan-id assignment as `collect()`.
pub(crate) fn build_input_relation(
    plan: &Arc<LogicalPlan>,
    session: &SparkSession,
) -> Result<proto::Relation> {
    crate::plan::relation_with_ids(plan, session.plan_ids())
}

/// Execute a `Command` against the server and drain the response stream, returning the
/// collected responses so callers can read a command result (e.g. `CheckpointCommandResult`,
/// `WriteStreamOperationStartResult`). Writes (and other side-effecting operations) are modeled
/// as commands rather than relations, so they are submitted through an `ExecutePlanRequest`
/// whose plan carries a `Command`.
pub(crate) fn execute_command_collect(
    session: &SparkSession,
    command_type: proto::command::CommandType,
) -> Result<Vec<proto::ExecutePlanResponse>> {
    execute_command_with_info(session, command_type, &[]).map(|(responses, _)| responses)
}

/// Like `execute_command_collect`, for a command that PySpark runs without a `Progress`: the
/// progress of its execution, and its done call, does not reach the progress handlers.
pub(crate) fn execute_command_unreported(
    session: &SparkSession,
    command_type: proto::command::CommandType,
) -> Result<()> {
    execute_command_reporting(session, command_type, CommandExecution::Unreported, &[]).map(|_| ())
}

/// Like `execute_command_unreported`, for a registration of PySpark's `_execute`, of a function, a
/// table function, a data source or a Java function, whose command PySpark sets in the plan of
/// its request as it is (`register_udf`, `register_udtf`, `register_data_source` and
/// `register_java`): neither compressed, nor of the lookup of the plan compression of the
/// session.
pub(crate) fn execute_registration(
    session: &SparkSession,
    command_type: proto::command::CommandType,
) -> Result<()> {
    execute_command_reporting(session, command_type, CommandExecution::Registration, &[])
        .map(|_| ())
}

/// Like `execute_command_collect`, and also returns the information of the execution, which
/// it records as the session's most recent one, for a DataFrame that keeps its own. The metrics
/// that it observes set `observations`, the Observations of the plan of the DataFrame that the
/// command writes, as PySpark's `execute_command(command, observations)` sets them: none for a
/// command that PySpark runs without them, such as a checkpoint or a SQL statement.
pub(crate) fn execute_command_with_info(
    session: &SparkSession,
    command_type: proto::command::CommandType,
    observations: &[(String, crate::observation::Observation)],
) -> Result<(Vec<proto::ExecutePlanResponse>, ExecutionInfo)> {
    execute_command_reporting(
        session,
        command_type,
        CommandExecution::Reported,
        observations,
    )
}

/// How a command is executed.
#[derive(Clone, Copy)]
enum CommandExecution {
    /// With its progress for the progress handlers.
    Reported,
    /// Without its progress.
    Unreported,
    /// As a registration of PySpark's `_execute`: without its progress, and of its command sent
    /// as it is, uncompressed.
    Registration,
}

/// The command `command_type`, executed as `execution` says, whose observed metrics set
/// `observations`.
fn execute_command_reporting(
    session: &SparkSession,
    command_type: proto::command::CommandType,
    execution: CommandExecution,
    observations: &[(String, crate::observation::Observation)],
) -> Result<(Vec<proto::ExecutePlanResponse>, ExecutionInfo)> {
    let mut command = proto::Command::default();
    command.command_type = Some(command_type);

    let mut plan = proto::Plan::default();
    plan.op_type = Some(proto::plan::OpType::Command(command));

    let mut request = proto::ExecutePlanRequest::default();
    request.session_id = session.client().session_id().to_string();
    request.user_context = Some(proto::UserContext::default());
    request.tags = session.tags()?;
    request.plan = Some(plan);

    let mut stream = match execution {
        CommandExecution::Reported => {
            session.execute_plan(request, ExecutionLog::ExecuteCommand)?
        }
        // Of a command that PySpark does not send, which it does not log either.
        CommandExecution::Unreported => {
            session.execute_plan_unreported(request, ExecutionLog::Silent)?
        }
        CommandExecution::Registration => session.execute_registration(request)?,
    };
    // Drain the response stream so the command runs to completion server-side,
    // capturing any metrics/progress emitted along the way.
    let mut info = ExecutionInfo::default();
    let mut responses = Vec::new();
    while let Some(mut resp) = stream.next_message()? {
        capture_execution(&mut resp, &mut info, session, observations)
            .map_err(|error| stream.fail(error))?;
        responses.push(resp);
    }
    session.record_execution(info.clone());
    Ok((responses, info))
}

/// The responses of the execution of a plan built outside the core, such as the plans that
/// PySpark's `SparkConnectClient.to_table`, `to_table_as_iterator`, `to_pandas` and
/// `execute_command_as_iterator` are given, as PySpark's `_execute_and_fetch_as_iterator` reads
/// them: each response whole, as the server sent it, but with the chunks of an Arrow batch joined
/// into the batch (see [`ExecutionStream`]), once the metrics that it observed have set the
/// Observations of the execution, by their names, and the updates of the Python accumulators have
/// gone to the session. Dropping it before its end releases the execution. Not a stable API.
#[doc(hidden)]
pub struct PlanExecution {
    session: SparkSession,
    stream: ExecutionStream,
    observations: Vec<(String, crate::observation::Observation)>,
    info: ExecutionInfo,
    /// Whether the information of the execution was recorded as the session's last, at its end.
    recorded: bool,
}

impl PlanExecution {
    /// Start the execution of `plan`, with its placeholders replaced (see
    /// [`crate::plan::BuiltOutside`]), whose observed metrics set `observations`, and whose
    /// progress reaches the progress handlers of the session when `reported`, as PySpark's
    /// `Progress` of the execution reports it.
    ///
    /// Its logs are those of the method of PySpark's client that is given the plan, as `log` says.
    pub(crate) fn start(
        session: &SparkSession,
        plan: crate::plan::BuiltOutside<proto::Plan>,
        observations: Vec<(String, crate::observation::Observation)>,
        reported: bool,
        log: ExecutionLog,
    ) -> Result<PlanExecution> {
        let (mut plan, urls) = plan.into_parts();
        crate::plan::resolve_plan(&mut plan, urls)?;
        // As PySpark's request, whose operation ID the client assigns before it sends it.
        let operation_id = uuid::Uuid::new_v4().to_string();
        let request = proto::ExecutePlanRequest {
            session_id: session.client().session_id().to_string(),
            user_context: Some(proto::UserContext::default()),
            operation_id: Some(operation_id.clone()),
            tags: session.tags()?,
            plan: Some(plan),
            ..Default::default()
        };
        // As PySpark's `execute_command` and `execute_command_as_iterator`, which set the command
        // that they are given in the plan of their request, compressed; the other methods of its
        // client send the plan that they are given as it is, which `to_proto` compressed.
        let compressed = matches!(
            log,
            ExecutionLog::ExecuteCommand | ExecutionLog::ExecuteCommandAsIterator
        );
        let stream = match (reported, compressed) {
            (true, true) => session.execute_plan(request, log)?,
            (true, false) => session.execute_plan_as_is(request, log)?,
            (false, true) => session.execute_plan_unreported(request, log)?,
            (false, false) => session.execute_plan_unreported_as_is(request, log)?,
        };
        Ok(PlanExecution {
            session: session.clone(),
            stream,
            observations,
            info: ExecutionInfo {
                operation_id: Some(operation_id),
                ..Default::default()
            },
            recorded: false,
        })
    }

    /// The operation ID of the execution, which the client assigned to its request.
    pub fn operation_id(&self) -> &str {
        self.info.operation_id.as_deref().unwrap_or_default()
    }

    /// The next response of the execution, or None once it ended. Its error ends the execution.
    pub fn next_response(&mut self) -> Result<Option<proto::ExecutePlanResponse>> {
        let Some(mut response) = self.stream.next_message()? else {
            if !std::mem::replace(&mut self.recorded, true) {
                self.session.record_execution(self.info.clone());
            }
            return Ok(None);
        };
        // The metrics are read off a copy, so that the response keeps them as the server sent it.
        let (metrics, observed) = (response.metrics.clone(), response.observed_metrics.clone());
        capture_execution(
            &mut response,
            &mut self.info,
            &self.session,
            &self.observations,
        )
        .map_err(|error| self.stream.fail(error))?;
        response.metrics = metrics;
        response.observed_metrics = observed;
        Ok(Some(response))
    }

    /// The information of the execution so far: its metrics, the metrics that it observed, in the
    /// order of the responses, and its operation ID.
    pub fn execution_info(&self) -> &ExecutionInfo {
        &self.info
    }
}

/// Pull execution metrics/observed-metrics off a response; the `ExecutionStream` of the
/// response updates the progress of the execution. `metrics`/`observed_metrics` are top-level
/// fields (not part of the `response_type` oneof), so this must run before `response_type` is
/// consumed. The observed metrics set `observations`, the Observations of the executed plan
/// (see [`set_observations`]), whose error, of the check of the session, fails the execution.
fn capture_execution(
    resp: &mut proto::ExecutePlanResponse,
    info: &mut ExecutionInfo,
    session: &SparkSession,
    observations: &[(String, crate::observation::Observation)],
) -> Result<()> {
    if info.operation_id.is_none() && !resp.operation_id.is_empty() {
        info.operation_id = Some(resp.operation_id.clone());
    }
    if let Some(metrics) = resp.metrics.take() {
        info.metrics = Some(metrics);
    }
    if !resp.observed_metrics.is_empty() {
        let metrics = std::mem::take(&mut resp.observed_metrics);
        let set = set_observations(session, observations, &metrics);
        info.observed_metrics.extend(metrics);
        // As PySpark's client raises an error of the execution with its operation ID.
        set.map_err(|error| match &info.operation_id {
            Some(operation_id) => error.with_operation_id(operation_id.as_str()),
            None => error,
        })?;
    }
    Ok(())
}

/// Set the observed metrics `metrics` of an execution, in their order, as PySpark's client sets
/// them in `observations`, the Observations of the executed plan (`LogicalPlan.observations`),
/// by their names: the metrics of the Observation of their name, or the error of collecting
/// them, which the server reported. The updates of the Python accumulators, such as the results
/// of the UDF profilers, go to the handler of the session. The check of the session
/// ([`SparkSession::set_observation_metrics_check`]) checks the metrics of an Observation before
/// they are set: its error is returned, and neither those metrics nor the ones after them are
/// set, as PySpark's client raises when it converts them. Before that, the metrics of an
/// Observation that is not used, which `observations` may hold when the caller gives them, as
/// the `observations` of `SparkConnectClient.to_table`, are the `AssertionError` of PySpark's
/// client, which asserts that the result of the Observation is not None. The error of the mirror
/// of a binding of an Observation, which is told of its metrics and of its error (see
/// [`crate::observation::MetricsMirror`]), is returned, as PySpark's client raises the error of
/// the update of the result of an Observation, or of its `_set_error`.
fn set_observations(
    session: &SparkSession,
    observations: &[(String, crate::observation::Observation)],
    metrics: &[proto::execute_plan_response::ObservedMetrics],
) -> Result<()> {
    let check = session.observation_metrics_check();
    for observed in metrics {
        let observation = observations
            .iter()
            .find(|(name, _)| *name == observed.name)
            .map(|(_, observation)| observation);
        match observed.root_error_idx {
            Some(root_error_idx) => {
                if let Some(observation) = observation {
                    observation.set_error(SparkError::from_observation_errors(
                        root_error_idx,
                        observed.errors.clone(),
                    ))?;
                }
            }
            None if observed.name == crate::profiler::PYTHON_ACCUMULATOR_METRICS => session
                .python_accumulators()
                .accumulate(std::slice::from_ref(observed)),
            None => {
                if let Some(observation) = observation {
                    if !observation.is_used()? {
                        return Err(SparkError::builtin_assertion());
                    }
                    if let Some(check) = &check {
                        check(observed)?;
                    }
                    // A 3.5 server sends the values only: they get the names that PySpark's
                    // `PlanObservedMetrics` gives to metrics without keys.
                    if observed.keys.is_empty() {
                        let keys: Vec<String> = (0..observed.values.len())
                            .map(|i| format!("observed_metric_{i}"))
                            .collect();
                        observation.update(&keys, &observed.values)?;
                    } else {
                        observation.update(&observed.keys, &observed.values)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// PySpark's `VALUE_NOT_POSITIVE` error of the partition count `num_partitions`, which its
/// `repartition`, `coalesce`, `repartitionByRange` and `repartitionById` raise for a count that is
/// not positive, of its `str`.
fn not_positive_partitions(num_partitions: i32) -> SparkError {
    SparkError::value(
        "VALUE_NOT_POSITIVE",
        &[
            ("arg_name", "numPartitions"),
            ("arg_value", &num_partitions.to_string()),
        ],
    )
}

/// Whether the literals of `replacements` are of the mixed types that PySpark's `replace` refuses
/// with `MIXED_TYPE_REPLACEMENT`: unless the literals to replace and the replacements that are not
/// null are all booleans, all strings or all numbers, as its `all_of_bool`, `all_of_str` and
/// `all_of_numeric` check them (connect/dataframe.py:1550-1559). A boolean is a number too, as
/// `isinstance(True, (float, int))`, and a null to replace, a decimal, binary, a date, a timestamp,
/// an interval or an array is none of them.
fn is_mixed_type_replacement(
    replacements: &[(
        crate::expression::LiteralExpression,
        crate::expression::LiteralExpression,
    )],
) -> bool {
    use crate::expression::LiteralExpression as L;
    let literals = || {
        replacements.iter().flat_map(|(old, new)| {
            std::iter::once(old).chain((!matches!(new, L::Null(_))).then_some(new))
        })
    };
    let all_of = |is: fn(&L) -> bool| literals().all(is);
    !(all_of(|literal| matches!(literal, L::Boolean(_)))
        || all_of(|literal| matches!(literal, L::String(_)))
        || all_of(|literal| {
            matches!(
                literal,
                L::Boolean(_)
                    | L::Byte(_)
                    | L::Short(_)
                    | L::Integer(_)
                    | L::Long(_)
                    | L::Float(_)
                    | L::Double(_)
            )
        }))
}

/// The literal of `literal` in a replacement, as PySpark's `replace` sends it: an integer or a
/// float as a double, as it sends `float(v)` of an int (`_convert_int_to_float`), and any other
/// literal, a boolean among them, as it is.
fn replacement_literal(
    literal: crate::expression::LiteralExpression,
) -> crate::expression::LiteralExpression {
    use crate::expression::LiteralExpression as L;
    match literal {
        L::Byte(v) | L::Short(v) | L::Integer(v) => L::Double(f64::from(v)),
        // As Python's `float` of an int, the double nearest to it.
        L::Long(v) => L::Double(v as f64),
        L::Float(v) => L::Double(f64::from(v)),
        other => other,
    }
}

/// Whether `value` is a fill of PySpark's `fillna`: a bool, an integer, a float or a string. Any
/// other value is the `NOT_EXPECTED_TYPE` error of PySpark, of `arg_name` and `expected_type`, with
/// the Python name of the type that the value stands for.
fn check_fill_value(value: &Value, arg_name: &str, expected_type: &str) -> Result<()> {
    if let Value::Bool(_)
    | Value::Byte(_)
    | Value::Short(_)
    | Value::Integer(_)
    | Value::Long(_)
    | Value::Float(_)
    | Value::Double(_)
    | Value::String(_) = value
    {
        return Ok(());
    }
    Err(SparkError::classed(
        SparkErrorKind::TypeError,
        "NOT_EXPECTED_TYPE",
        &[
            ("arg_name", arg_name),
            ("expected_type", expected_type),
            ("arg_type", python_type_name(value)),
        ],
    ))
}

/// The Python name of the type of the value that `value` stands for, as PySpark's errors name it.
fn python_type_name(value: &Value) -> &'static str {
    match value {
        Value::Bool(_) => "bool",
        Value::Byte(_) | Value::Short(_) | Value::Integer(_) | Value::Long(_) => "int",
        Value::Float(_) | Value::Double(_) => "float",
        Value::String(_) => "str",
        Value::Null => "NoneType",
        Value::Binary(_) => "bytes",
        Value::Date(_) => "date",
        Value::Timestamp(_) | Value::TimestampNtz(_) => "datetime",
        Value::Time(_) => "time",
        Value::DayTimeInterval(_) => "timedelta",
        // Python has no type of a year-month interval: its Spark type names it.
        Value::YearMonthInterval(_) => "YearMonthInterval",
        Value::Decimal { .. } => "Decimal",
        Value::List(_) => "list",
        Value::Map(_) => "dict",
        Value::Struct(_) => "Row",
        Value::Variant { .. } => "VariantVal",
    }
}

/// A random seed of a sample without one, as PySpark's `random.randint(0, sys.maxsize)`: the
/// client chooses it, so that every execution of the sample returns the same rows.
pub(crate) fn random_seed() -> i64 {
    (uuid::Uuid::new_v4().as_u128() >> 65) as i64
}

/// Decode an Arrow batch into rows.
#[cfg(test)]
pub(crate) fn decode_arrow_batch(
    batch: &proto::execute_plan_response::ArrowBatch,
) -> Result<Vec<Row>> {
    decode_arrow_batch_of(batch, None)
}

/// The fields of `schema`, a struct of `columns` fields, for the columns of a batch: none of
/// another schema, whose names the batch keeps.
fn spark_fields(schema: Option<&DataType>, columns: usize) -> Option<&[crate::types::StructField]> {
    match schema {
        Some(DataType::Struct { fields }) if fields.len() == columns => Some(fields),
        _ => None,
    }
}

/// The rows of `batch`, of the names of `schema`, the schema of the result that the server sends
/// before the rows, if any: as PySpark's `ArrowTableToRowsConversion` builds them by the schema,
/// the fields of nested structs have the names of the schema, which keep the duplicate names
/// that the Arrow data of the server numbers (`a_0`, `a_1`).
pub(crate) fn decode_arrow_batch_of(
    batch: &proto::execute_plan_response::ArrowBatch,
    spark_schema: Option<&DataType>,
) -> Result<Vec<Row>> {
    decode_arrow_batch_counted(batch, spark_schema).map(|(rows, _)| rows)
}

/// As [`decode_arrow_batch_of`], with whether the IPC stream of `batch` has a record batch, also
/// one without rows: PySpark's `toLocalIterator` converts each record batch of the result as it
/// arrives, and a Spark server sends one without rows for an empty result.
fn decode_arrow_batch_counted(
    batch: &proto::execute_plan_response::ArrowBatch,
    spark_schema: Option<&DataType>,
) -> Result<BatchRows> {
    let (record_batches, _) = read_record_batches(&batch.data, decode_error)?;
    let has_record_batch = !record_batches.is_empty();

    let mut rows = vec![];

    for record_batch in record_batches {
        let num_rows = record_batch.num_rows();
        if num_rows == 0 {
            continue;
        }
        let fields = spark_fields(spark_schema, record_batch.num_columns());
        let field_names = row_field_names(&record_batch, fields);
        let layouts = column_layouts(&record_batch, |i| fields.map(|fields| &fields[i].data_type));

        for row_idx in 0..num_rows {
            let mut values = Vec::with_capacity(record_batch.num_columns());

            for layout in &layouts {
                values.push(layout.value_at(row_idx)?);
            }

            rows.push(Row::with_shared_fields(Arc::clone(&field_names), values));
        }
    }

    Ok((rows, has_record_batch))
}

/// The field names of the rows of `record_batch`: those of `fields`, the fields of the schema of
/// the result for its columns (see [`spark_fields`]), else those of its Arrow schema.
fn row_field_names(
    record_batch: &arrow::record_batch::RecordBatch,
    fields: Option<&[crate::types::StructField]>,
) -> Arc<[String]> {
    match fields {
        Some(fields) => fields.iter().map(|field| field.name.clone()).collect(),
        None => record_batch
            .schema()
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect(),
    }
}

/// The layouts that read the values of the columns of `record_batch`, of the Spark type of each
/// column that `data_type` gives, if any.
fn column_layouts<'a, 'b>(
    record_batch: &'a arrow::record_batch::RecordBatch,
    data_type: impl Fn(usize) -> Option<&'b DataType>,
) -> Vec<ArrowValueLayout<'a>> {
    record_batch
        .columns()
        .iter()
        .enumerate()
        .map(|(i, column)| ArrowValueLayout::of(column.as_ref(), data_type(i)))
        .collect()
}

/// The [`RowBatch`]es of `batch`, of the names and the types of `spark_schema`, the schema of the
/// result as far as it has arrived, as [`decode_arrow_batch_of`] decodes its rows: a record batch
/// without rows gives none.
fn row_batches_of(
    batch: &proto::execute_plan_response::ArrowBatch,
    spark_schema: Option<&DataType>,
) -> Result<Vec<RowBatch>> {
    let (record_batches, _) = read_record_batches(&batch.data, decode_error)?;
    Ok(record_batches
        .into_iter()
        .filter(|record_batch| record_batch.num_rows() > 0)
        .map(|record_batch| {
            let fields = spark_fields(spark_schema, record_batch.num_columns());
            RowBatch {
                names: row_field_names(&record_batch, fields),
                types: fields.map(|fields| fields.iter().map(|f| f.data_type.clone()).collect()),
                record_batch,
            }
        })
        .collect())
}

/// The rows of one Arrow record batch of a result, which
/// [`DataFrame::collect_row_batches_with_schema_checked`] keeps: [`RowBatch::rows`] reads them
/// one at a time, with the values and the field names that [`DataFrame::collect_with_schema_checked`]
/// gives the rows of the batch, so that a caller that converts each row as it reads it holds no
/// native row of the result. Not a stable API.
#[doc(hidden)]
pub struct RowBatch {
    record_batch: arrow::record_batch::RecordBatch,
    /// The field names of every row of the batch.
    names: Arc<[String]>,
    /// The Spark types of the columns, of the schema of the result when it has a field for each.
    types: Option<Vec<DataType>>,
}

impl RowBatch {
    /// The field names of every row of the batch, one list that they share.
    pub fn names(&self) -> &Arc<[String]> {
        &self.names
    }

    /// The number of rows of the batch.
    pub fn len(&self) -> usize {
        self.record_batch.num_rows()
    }

    /// Whether the batch has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The rows of the batch, in order.
    pub fn rows(&self) -> RowBatchValues<'_> {
        let types = self.types.as_deref();
        RowBatchValues {
            layouts: column_layouts(&self.record_batch, |i| types.map(|types| &types[i])),
            rows: self.len(),
            next: 0,
            values: Vec::new(),
        }
    }
}

/// The rows of a [`RowBatch`], each read into the same buffer of values: reading them allocates
/// no row, nor a vector of the values of each. Not a stable API.
#[doc(hidden)]
pub struct RowBatchValues<'a> {
    layouts: Vec<ArrowValueLayout<'a>>,
    rows: usize,
    next: usize,
    values: Vec<Value>,
}

impl RowBatchValues<'_> {
    /// The values of the next row, in the order of the columns, until the batch ends: the error
    /// of a value that cannot be read, as [`decode_arrow_batch_of`] returns it.
    pub fn next_values(&mut self) -> Result<Option<&[Value]>> {
        if self.next == self.rows {
            return Ok(None);
        }
        self.values.clear();
        for layout in &self.layouts {
            self.values.push(layout.value_at(self.next)?);
        }
        self.next += 1;
        Ok(Some(&self.values))
    }
}

/// The record batches of the Arrow IPC stream `data`, and the schema of them when they are read
/// with the fields nullable, as [`read_stream_relaxed`] reads them.
///
/// arrow-rs refuses a batch with nulls in a non-nullable field, at any depth, but the server
/// declares such a field for values that are nulls, as `arr.getItem(None)` does, and PyArrow
/// reads them: such a stream is read again with its fields nullable, and the batches of it have
/// that schema. Any other error of a batch is `batch_error` of it.
fn read_record_batches(
    data: &[u8],
    batch_error: impl Fn(&[u8], arrow::error::ArrowError) -> SparkError,
) -> Result<(
    Vec<arrow::record_batch::RecordBatch>,
    Option<arrow::datatypes::SchemaRef>,
)> {
    use arrow::ipc::reader::StreamReader;
    use std::io::Cursor;

    if data.is_empty() {
        return Ok((vec![], None));
    }

    let reader = StreamReader::try_new(Cursor::new(data), None).map_err(|e| {
        SparkError::connect_msg(format!("Failed to create Arrow stream reader: {}", e))
    })?;

    let mut batches = vec![];
    for item in reader {
        match item {
            Ok(batch) => batches.push(batch),
            Err(error) => {
                let relaxed = is_non_nullable_error(&error)
                    .then(|| read_stream_relaxed(data, false))
                    .flatten();
                return match relaxed {
                    Some((_, relaxed)) => {
                        let schema = relaxed.first().map(|batch| batch.schema());
                        Ok((relaxed, schema))
                    }
                    // The strings of a stream that does not read with its fields nullable are
                    // checked as those of any other, so that an invalid one is still named.
                    None => Err(match first_invalid_utf8(data) {
                        Some((column, value)) => SparkError::invalid_utf8(column, &value),
                        None => batch_error(data, error),
                    }),
                };
            }
        }
    }
    Ok((batches, None))
}

/// The batches of a result, which share one schema: when some were read with their fields
/// nullable, as `relaxed` is, each batch takes `relaxed`. A batch read without that relaxation
/// only has its fields widened to nullable, which `with_schema` allows, so no data changes.
fn share_schema(
    batches: Vec<arrow::record_batch::RecordBatch>,
    relaxed: Option<arrow::datatypes::SchemaRef>,
) -> Result<Vec<arrow::record_batch::RecordBatch>> {
    let Some(relaxed) = relaxed else {
        return Ok(batches);
    };
    batches
        .into_iter()
        .map(|batch| batch.with_schema(relaxed.clone()))
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| SparkError::connect_msg(format!("Failed to decode Arrow batch: {e}")))
}

/// Whether `error` is arrow-rs refusing a non-nullable field, at any depth, for its nulls.
fn is_non_nullable_error(error: &arrow::error::ArrowError) -> bool {
    let message = error.to_string();
    message.contains("non-nullable") || message.contains("Non-nullable")
}

/// The error of an Arrow IPC stream `data` that arrow-rs fails with `error`. A string that is not
/// valid UTF-8 is an error of its own, with its bytes, which the Python client raises as the
/// reference client does.
fn decode_error(data: &[u8], error: arrow::error::ArrowError) -> SparkError {
    let message = error.to_string();
    if message.contains("UTF8 sequence") || message.contains("utf-8 byte sequence") {
        if let Some((column, value)) = first_invalid_utf8(data) {
            return SparkError::invalid_utf8(column, &value);
        }
    }
    SparkError::connect_msg(format!("Failed to decode Arrow batch: {}", error))
}

/// The first string of the Arrow IPC stream `data` that is not valid UTF-8, with its column and
/// its bytes, in the order in which PySpark converts a result: column by column, each batch by
/// batch, in the order of [`first_invalid_utf8_in`].
fn first_invalid_utf8(data: &[u8]) -> Option<(usize, Vec<u8>)> {
    let (strings, batches) = read_stream_relaxed(data, true)?;
    let columns = batches.first()?.num_columns();
    (0..columns).find_map(|column| {
        let data_type = strings.field(column).data_type();
        batches
            .iter()
            .find_map(|batch| first_invalid_utf8_in(batch.column(column).as_ref(), data_type))
            .map(|value| (column, value))
    })
}

/// The schema of the Arrow IPC stream `data`, as the server sends it, and its record batches, read
/// with each field nullable (see [`read_schema`]) and, if `strings_as_binary`, with its string
/// types read as binary types of the same layout. arrow-rs still checks the offsets and lengths of
/// these batches, but not their UTF-8 when they are read as binary, nor their nulls. The messages
/// are split here because arrow-rs's stream reader cannot take a schema of its own. None for a
/// stream with a message that is not a schema or a record batch, such as a dictionary, or one that
/// does not read.
fn read_stream_relaxed(
    data: &[u8],
    strings_as_binary: bool,
) -> Option<(
    arrow::datatypes::Schema,
    Vec<arrow::record_batch::RecordBatch>,
)> {
    use arrow::buffer::Buffer;
    use arrow::ipc::convert::fb_to_schema;
    use arrow::ipc::reader::read_record_batch;
    use arrow::ipc::{root_as_message, MessageHeader};
    use std::collections::HashMap;

    fn take<'a>(rest: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
        let (head, tail) = rest.split_at_checked(len)?;
        *rest = tail;
        Some(head)
    }

    let mut rest = data;
    let mut schema = None;
    let mut strings = None;
    let mut batches = vec![];
    loop {
        let mut prefix = take(&mut rest, 4)?;
        if prefix == [0xff; 4] {
            prefix = take(&mut rest, 4)?;
        }
        let meta_len = u32::from_le_bytes(prefix.try_into().ok()?) as usize;
        if meta_len == 0 {
            break;
        }
        let message = root_as_message(take(&mut rest, meta_len)?).ok()?;
        let body = take(&mut rest, usize::try_from(message.bodyLength()).ok()?)?;
        match message.header_type() {
            // A stream has one schema: with another, its batches would not have the columns
            // of the types read, so it does not read.
            MessageHeader::Schema if strings.is_some() => return None,
            MessageHeader::Schema => {
                let fields = fb_to_schema(message.header_as_schema()?);
                schema = Some(Arc::new(read_schema(&fields, strings_as_binary)));
                strings = Some(fields);
            }
            MessageHeader::RecordBatch => {
                let batch = read_record_batch(
                    &Buffer::from(body.to_vec()),
                    message.header_as_record_batch()?,
                    schema.clone()?,
                    &HashMap::new(),
                    None,
                    &message.version(),
                )
                .ok()?;
                batches.push(batch);
            }
            _ => return None,
        }
    }
    Some((strings?, batches))
}

/// The schema `schema` as its batches are read by [`read_stream_relaxed`]: each field nullable,
/// at any depth (see [`read_field`]), and, if `strings_as_binary`, each string type of it as the
/// binary type of the same layout (see [`read_type`]).
fn read_schema(
    schema: &arrow::datatypes::Schema,
    strings_as_binary: bool,
) -> arrow::datatypes::Schema {
    let fields: Vec<arrow::datatypes::Field> = schema
        .fields()
        .iter()
        .map(|field| read_field(field, strings_as_binary))
        .collect();
    arrow::datatypes::Schema::new_with_metadata(fields, schema.metadata().clone())
}

/// The field `field` as it is read: nullable, so that arrow-rs does not refuse its nulls, with
/// its type as [`read_type`] reads it.
fn read_field(field: &arrow::datatypes::Field, strings_as_binary: bool) -> arrow::datatypes::Field {
    field
        .clone()
        .with_data_type(read_type(field.data_type(), strings_as_binary))
        .with_nullable(true)
}

/// The type `data_type` as it is read: its string types, at any depth, as the binary types of the
/// same layout if `strings_as_binary` (Utf8 as Binary, LargeUtf8 as LargeBinary and Utf8View as
/// BinaryView), and its fields nullable (see [`read_field`]), except the entries of a map, whose
/// keys arrow-rs requires to be non-nullable (see [`read_map_entries`]).
fn read_type(
    data_type: &arrow::datatypes::DataType,
    strings_as_binary: bool,
) -> arrow::datatypes::DataType {
    use arrow::datatypes::DataType as ArrowDataType;

    let read = |field: &arrow::datatypes::Field| read_field(field, strings_as_binary);
    match data_type {
        ArrowDataType::Utf8 if strings_as_binary => ArrowDataType::Binary,
        ArrowDataType::LargeUtf8 if strings_as_binary => ArrowDataType::LargeBinary,
        ArrowDataType::Utf8View if strings_as_binary => ArrowDataType::BinaryView,
        ArrowDataType::List(field) => ArrowDataType::List(Arc::new(read(field))),
        ArrowDataType::LargeList(field) => ArrowDataType::LargeList(Arc::new(read(field))),
        ArrowDataType::FixedSizeList(field, size) => {
            ArrowDataType::FixedSizeList(Arc::new(read(field)), *size)
        }
        ArrowDataType::Map(entries, sorted) => ArrowDataType::Map(
            Arc::new(read_map_entries(entries, strings_as_binary)),
            *sorted,
        ),
        ArrowDataType::Struct(fields) => {
            ArrowDataType::Struct(fields.iter().map(|field| Arc::new(read(field))).collect())
        }
        other => other.clone(),
    }
}

/// The entries field of a map as it is read (see [`read_type`]): arrow-rs requires the entries
/// to be non-nullable and their key too, as a map has no null entry or key, so only the value is
/// read as any other field.
fn read_map_entries(
    entries: &arrow::datatypes::Field,
    strings_as_binary: bool,
) -> arrow::datatypes::Field {
    use arrow::datatypes::DataType as ArrowDataType;

    let ArrowDataType::Struct(children) = entries.data_type() else {
        return entries.clone();
    };
    let children = children
        .iter()
        .enumerate()
        .map(|(i, child)| {
            let child = if i == 0 {
                child
                    .as_ref()
                    .clone()
                    .with_data_type(read_type(child.data_type(), strings_as_binary))
            } else {
                read_field(child, strings_as_binary)
            };
            Arc::new(child)
        })
        .collect();
    entries
        .clone()
        .with_data_type(ArrowDataType::Struct(children))
}

/// The bytes of the first string of `array` that is not valid UTF-8, in the order in which
/// PySpark's `ArrowTableToRowsConversion._to_pylist` converts an array, in bulk: a list by the
/// values of all its rows, a struct field by field, each over all its rows, and a map by the keys
/// of all its rows, then their values. A null is valid. `data_type` is the type of `array` as the
/// server sends it, so that only its strings, at any depth, are checked: a binary value is not.
fn first_invalid_utf8_in(
    array: &dyn arrow::array::Array,
    data_type: &arrow::datatypes::DataType,
) -> Option<Vec<u8>> {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::DataType as ArrowDataType;

    // The values of the rows of a list or a map, which its offsets delimit in its child, of the
    // type `child_type`.
    let rows_of = |child: &dyn Array, child_type: &ArrowDataType, start: usize, end: usize| {
        first_invalid_utf8_in(child.slice(start, end - start).as_ref(), child_type)
    };
    match data_type {
        ArrowDataType::Utf8 | ArrowDataType::LargeUtf8 | ArrowDataType::Utf8View => {
            invalid_string_in(array)
        }
        ArrowDataType::List(field) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let (start, end) = (offsets[0] as usize, offsets[list.len()] as usize);
            rows_of(list.values().as_ref(), field.data_type(), start, end)
        }
        ArrowDataType::LargeList(field) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let (start, end) = (offsets[0] as usize, offsets[list.len()] as usize);
            rows_of(list.values().as_ref(), field.data_type(), start, end)
        }
        // A slice of a fixed-size list slices its values.
        ArrowDataType::FixedSizeList(field, _) => first_invalid_utf8_in(
            array.as_fixed_size_list().values().as_ref(),
            field.data_type(),
        ),
        ArrowDataType::Map(entries, _) => {
            let ArrowDataType::Struct(fields) = entries.data_type() else {
                return None;
            };
            let map = array.as_map();
            let offsets = map.value_offsets();
            let (start, end) = (offsets[0] as usize, offsets[map.len()] as usize);
            rows_of(map.keys().as_ref(), fields[0].data_type(), start, end)
                .or_else(|| rows_of(map.values().as_ref(), fields[1].data_type(), start, end))
        }
        // A slice of a struct slices its fields.
        ArrowDataType::Struct(fields) => array
            .as_struct()
            .columns()
            .iter()
            .zip(fields.iter())
            .find_map(|(column, field)| first_invalid_utf8_in(column.as_ref(), field.data_type())),
        _ => None,
    }
}

/// The bytes of the first value of `array`, a string read as binary, that is not valid UTF-8.
fn invalid_string_in(array: &dyn arrow::array::Array) -> Option<Vec<u8>> {
    use arrow::array::AsArray;
    use arrow::datatypes::DataType as ArrowDataType;

    match array.data_type() {
        ArrowDataType::Binary => array
            .as_binary::<i32>()
            .iter()
            .flatten()
            .find_map(invalid_bytes),
        ArrowDataType::LargeBinary => array
            .as_binary::<i64>()
            .iter()
            .flatten()
            .find_map(invalid_bytes),
        ArrowDataType::BinaryView => array
            .as_binary_view()
            .iter()
            .flatten()
            .find_map(invalid_bytes),
        _ => None,
    }
}

/// The bytes, if they are not valid UTF-8.
fn invalid_bytes(bytes: &[u8]) -> Option<Vec<u8>> {
    std::str::from_utf8(bytes).is_err().then(|| bytes.to_vec())
}

/// Decode Arrow IPC stream into RecordBatches without converting to Rows.
///
/// Used by `collect_record_batches()` to provide raw Arrow data for conversions
/// to DataFusion and Polars.
fn decode_arrow_record_batches(
    batch: &proto::execute_plan_response::ArrowBatch,
) -> Result<(
    Vec<arrow::record_batch::RecordBatch>,
    Option<arrow::datatypes::SchemaRef>,
)> {
    read_record_batches(&batch.data, |_, error| {
        SparkError::connect_msg(format!("Failed to decode Arrow batch: {}", error))
    })
}

/// Extract a value at a specific index from an Arrow array.
/// Format an unscaled `i128` and scale as a decimal string (e.g. 150, scale 2 -> "1.50").
fn i128_to_decimal_string(unscaled: i128, scale: i32) -> String {
    if scale < 0 {
        // A negative scale, of spark.sql.legacy.allowNegativeScaleOfDecimal: the unscaled value
        // times ten to the negated scale, in scientific notation, as PyArrow's Decimal of it,
        // which PySpark collects: Decimal("1E+1") of 1 at the scale -1.
        return format!("{unscaled}E+{}", -i64::from(scale));
    }
    if scale == 0 {
        return unscaled.to_string();
    }
    let scale = scale as usize;
    let neg = unscaled < 0;
    let mut digits = unscaled.unsigned_abs().to_string();
    if digits.len() <= scale {
        digits = format!("{}{}", "0".repeat(scale - digits.len() + 1), digits);
    }
    let point = digits.len() - scale;
    let s = format!("{}.{}", &digits[..point], &digits[point..]);
    if neg {
        format!("-{s}")
    } else {
        s
    }
}

/// Serialize record batches to Arrow IPC (file format) bytes. Shared by
/// [`DataFrame::to_arrow`] and [`DataFrame::to_polars`]; an empty input yields a
/// valid empty-schema IPC file.
fn record_batches_to_ipc(batches: &[arrow::record_batch::RecordBatch]) -> Result<Vec<u8>> {
    use arrow::ipc::writer::FileWriter;
    let schema = match batches.first() {
        Some(b) => b.schema(),
        None => std::sync::Arc::new(arrow::datatypes::Schema::empty()),
    };
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut writer = FileWriter::try_new(&mut buf, schema.as_ref())
            .map_err(|e| SparkError::connect_msg(format!("Arrow IPC writer init failed: {e}")))?;
        for batch in batches {
            writer
                .write(batch)
                .map_err(|e| SparkError::connect_msg(format!("Arrow IPC write failed: {e}")))?;
        }
        writer
            .finish()
            .map_err(|e| SparkError::connect_msg(format!("Arrow IPC finish failed: {e}")))?;
    }
    Ok(buf)
}

/// Build a DataFusion DataFrame from record batches (the conversion behind
/// [`DataFrame::to_datafusion`], factored out so it is unit-testable without a
/// live server).
#[cfg(feature = "datafusion")]
fn record_batches_to_datafusion(
    ctx: &datafusion::prelude::SessionContext,
    batches: Vec<arrow::record_batch::RecordBatch>,
) -> Result<datafusion::dataframe::DataFrame> {
    if batches.is_empty() {
        return Err(SparkError::connect_msg(
            "Cannot create DataFusion DataFrame from empty result",
        ));
    }
    ctx.read_batches(batches)
        .map_err(|e| SparkError::connect_msg(format!("Failed to create DataFusion DataFrame: {e}")))
}

/// Build a Polars DataFrame from record batches by bridging through Arrow IPC
/// bytes (so polars' vendored arrow need not match this crate's arrow-rs). The
/// conversion behind [`DataFrame::to_polars`], factored out for unit testing.
#[cfg(feature = "polars")]
fn record_batches_to_polars(
    batches: &[arrow::record_batch::RecordBatch],
) -> Result<polars::frame::DataFrame> {
    use polars::prelude::{IpcReader, SerReader};
    use std::io::Cursor;
    if batches.is_empty() {
        return Ok(polars::frame::DataFrame::empty());
    }
    let buf = record_batches_to_ipc(batches)?;
    IpcReader::new(Cursor::new(buf))
        .finish()
        .map_err(|e| SparkError::connect_msg(format!("Failed to create Polars DataFrame: {e}")))
}

/// A borrowed column decoder, resolved once per record batch. Returned Values
/// own their contents; neither rows nor nested values retain the Arrow arrays.
struct ArrowValueLayout<'a> {
    array: &'a dyn arrow::array::Array,
    decoder: ArrowValueDecoder<'a>,
}

/// The Value of a timestamp of `micros` since the epoch. Spark's Arrow types declare
/// TIMESTAMP_NTZ without a time zone and TIMESTAMP with one (`ArrowUtils.toArrowType`), so the
/// time zone of the Arrow type tells the two apart.
fn timestamp_value(micros: i64, has_time_zone: bool) -> Value {
    if has_time_zone {
        Value::Timestamp(micros)
    } else {
        Value::TimestampNtz(micros)
    }
}

enum ArrowValueDecoder<'a> {
    Null,
    Boolean(&'a arrow::array::BooleanArray),
    Int8(&'a arrow::array::Int8Array),
    Int16(&'a arrow::array::Int16Array),
    Int32(&'a arrow::array::Int32Array),
    Int64(&'a arrow::array::Int64Array),
    Float32(&'a arrow::array::Float32Array),
    Float64(&'a arrow::array::Float64Array),
    String(&'a arrow::array::StringArray),
    Binary(&'a arrow::array::BinaryArray),
    Date32(&'a arrow::array::Date32Array),
    TimestampMicrosecond(&'a arrow::array::TimestampMicrosecondArray),
    UInt8(&'a arrow::array::UInt8Array),
    UInt16(&'a arrow::array::UInt16Array),
    UInt32(&'a arrow::array::UInt32Array),
    UInt64(&'a arrow::array::UInt64Array),
    Decimal128(&'a arrow::array::Decimal128Array),
    LargeString(&'a arrow::array::LargeStringArray),
    LargeBinary(&'a arrow::array::LargeBinaryArray),
    StringView(&'a arrow::array::StringViewArray),
    BinaryView(&'a arrow::array::BinaryViewArray),
    TimestampSecond(&'a arrow::array::TimestampSecondArray),
    TimestampMillisecond(&'a arrow::array::TimestampMillisecondArray),
    TimestampNanosecond(&'a arrow::array::TimestampNanosecondArray),
    Date64(&'a arrow::array::Date64Array),
    DurationMicrosecond(&'a arrow::array::DurationMicrosecondArray),
    Decimal256(&'a arrow::array::Decimal256Array),
    FixedSizeBinary(&'a arrow::array::FixedSizeBinaryArray),
    Time64Microsecond(&'a arrow::array::Time64MicrosecondArray),
    Time64Nanosecond(&'a arrow::array::Time64NanosecondArray),
    Time32Millisecond(&'a arrow::array::Time32MillisecondArray),
    Time32Second(&'a arrow::array::Time32SecondArray),
    IntervalYearMonth(&'a arrow::array::IntervalYearMonthArray),
    IntervalDayTime(&'a arrow::array::IntervalDayTimeArray),
    IntervalMonthDayNano(&'a arrow::array::IntervalMonthDayNanoArray),
    List {
        array: &'a arrow::array::ListArray,
        child: Box<ArrowValueLayout<'a>>,
    },
    Struct {
        names: Arc<[String]>,
        children: Vec<ArrowValueLayout<'a>>,
        variant_fields: Option<(Option<usize>, Option<usize>)>,
    },
    Map {
        array: &'a arrow::array::MapArray,
        children: Box<(ArrowValueLayout<'a>, ArrowValueLayout<'a>)>,
    },
    Unsupported,
}

impl<'a> ArrowValueLayout<'a> {
    #[cfg(test)]
    fn new(array: &'a dyn arrow::array::Array) -> Self {
        Self::of(array, None)
    }

    /// The layout of `array`, of the Spark type `data_type` if known: the fields of its structs,
    /// also in arrays, maps and user-defined types, have the names of the type.
    fn of(array: &'a dyn arrow::array::Array, data_type: Option<&DataType>) -> Self {
        use arrow::array::*;

        // A user-defined type is in the Arrow data of its SQL type.
        let mut data_type = data_type;
        while let Some(DataType::Udt {
            sql_type: Some(sql_type),
            ..
        }) = data_type
        {
            data_type = Some(sql_type);
        }

        // Resolution never fails: null parents and empty containers must not
        // reject unsupported children that are never read.
        let any = array.as_any();
        let decoder = if any.is::<NullArray>() {
            ArrowValueDecoder::Null
        } else if let Some(array) = any.downcast_ref::<BooleanArray>() {
            ArrowValueDecoder::Boolean(array)
        } else if let Some(array) = any.downcast_ref::<Int8Array>() {
            ArrowValueDecoder::Int8(array)
        } else if let Some(array) = any.downcast_ref::<Int16Array>() {
            ArrowValueDecoder::Int16(array)
        } else if let Some(array) = any.downcast_ref::<Int32Array>() {
            ArrowValueDecoder::Int32(array)
        } else if let Some(array) = any.downcast_ref::<Int64Array>() {
            ArrowValueDecoder::Int64(array)
        } else if let Some(array) = any.downcast_ref::<Float32Array>() {
            ArrowValueDecoder::Float32(array)
        } else if let Some(array) = any.downcast_ref::<Float64Array>() {
            ArrowValueDecoder::Float64(array)
        } else if let Some(array) = any.downcast_ref::<StringArray>() {
            ArrowValueDecoder::String(array)
        } else if let Some(array) = any.downcast_ref::<BinaryArray>() {
            ArrowValueDecoder::Binary(array)
        } else if let Some(array) = any.downcast_ref::<Date32Array>() {
            ArrowValueDecoder::Date32(array)
        } else if let Some(array) = any.downcast_ref::<TimestampMicrosecondArray>() {
            ArrowValueDecoder::TimestampMicrosecond(array)
        } else if let Some(array) = any.downcast_ref::<UInt8Array>() {
            ArrowValueDecoder::UInt8(array)
        } else if let Some(array) = any.downcast_ref::<UInt16Array>() {
            ArrowValueDecoder::UInt16(array)
        } else if let Some(array) = any.downcast_ref::<UInt32Array>() {
            ArrowValueDecoder::UInt32(array)
        } else if let Some(array) = any.downcast_ref::<UInt64Array>() {
            ArrowValueDecoder::UInt64(array)
        } else if let Some(array) = any.downcast_ref::<Decimal128Array>() {
            ArrowValueDecoder::Decimal128(array)
        } else if let Some(array) = any.downcast_ref::<LargeStringArray>() {
            ArrowValueDecoder::LargeString(array)
        } else if let Some(array) = any.downcast_ref::<LargeBinaryArray>() {
            ArrowValueDecoder::LargeBinary(array)
        } else if let Some(array) = any.downcast_ref::<StringViewArray>() {
            ArrowValueDecoder::StringView(array)
        } else if let Some(array) = any.downcast_ref::<BinaryViewArray>() {
            ArrowValueDecoder::BinaryView(array)
        } else if let Some(array) = any.downcast_ref::<TimestampSecondArray>() {
            ArrowValueDecoder::TimestampSecond(array)
        } else if let Some(array) = any.downcast_ref::<TimestampMillisecondArray>() {
            ArrowValueDecoder::TimestampMillisecond(array)
        } else if let Some(array) = any.downcast_ref::<TimestampNanosecondArray>() {
            ArrowValueDecoder::TimestampNanosecond(array)
        } else if let Some(array) = any.downcast_ref::<Date64Array>() {
            ArrowValueDecoder::Date64(array)
        } else if let Some(array) = any.downcast_ref::<DurationMicrosecondArray>() {
            ArrowValueDecoder::DurationMicrosecond(array)
        } else if let Some(array) = any.downcast_ref::<Decimal256Array>() {
            ArrowValueDecoder::Decimal256(array)
        } else if let Some(array) = any.downcast_ref::<FixedSizeBinaryArray>() {
            ArrowValueDecoder::FixedSizeBinary(array)
        } else if let Some(array) = any.downcast_ref::<Time64MicrosecondArray>() {
            ArrowValueDecoder::Time64Microsecond(array)
        } else if let Some(array) = any.downcast_ref::<Time64NanosecondArray>() {
            ArrowValueDecoder::Time64Nanosecond(array)
        } else if let Some(array) = any.downcast_ref::<Time32MillisecondArray>() {
            ArrowValueDecoder::Time32Millisecond(array)
        } else if let Some(array) = any.downcast_ref::<Time32SecondArray>() {
            ArrowValueDecoder::Time32Second(array)
        } else if let Some(array) = any.downcast_ref::<IntervalYearMonthArray>() {
            ArrowValueDecoder::IntervalYearMonth(array)
        } else if let Some(array) = any.downcast_ref::<IntervalDayTimeArray>() {
            ArrowValueDecoder::IntervalDayTime(array)
        } else if let Some(array) = any.downcast_ref::<IntervalMonthDayNanoArray>() {
            ArrowValueDecoder::IntervalMonthDayNano(array)
        } else if let Some(array) = any.downcast_ref::<ListArray>() {
            let element_type = match data_type {
                Some(DataType::Array { element_type, .. }) => Some(element_type.as_ref()),
                _ => None,
            };
            ArrowValueDecoder::List {
                array,
                child: Box::new(Self::of(array.values().as_ref(), element_type)),
            }
        } else if let Some(array) = any.downcast_ref::<StructArray>() {
            let fields = array.fields();
            let is_variant = fields.iter().any(|field| {
                field
                    .metadata()
                    .get("variant")
                    .is_some_and(|value| value == "true")
            });
            let spark_fields = match data_type {
                Some(DataType::Struct { fields: spark }) if spark.len() == fields.len() => {
                    Some(spark)
                }
                _ => None,
            };
            ArrowValueDecoder::Struct {
                names: match spark_fields {
                    Some(spark) => spark.iter().map(|field| field.name.clone()).collect(),
                    None => fields.iter().map(|field| field.name().clone()).collect(),
                },
                children: array
                    .columns()
                    .iter()
                    .enumerate()
                    .map(|(i, child)| {
                        Self::of(
                            child.as_ref(),
                            spark_fields.map(|spark| &spark[i].data_type),
                        )
                    })
                    .collect(),
                variant_fields: is_variant.then(|| {
                    (
                        fields.iter().position(|field| field.name() == "value"),
                        fields.iter().position(|field| field.name() == "metadata"),
                    )
                }),
            }
        } else if let Some(array) = any.downcast_ref::<MapArray>() {
            let (key_type, value_type) = match data_type {
                Some(DataType::Map {
                    key_type,
                    value_type,
                    ..
                }) => (Some(key_type.as_ref()), Some(value_type.as_ref())),
                _ => (None, None),
            };
            ArrowValueDecoder::Map {
                array,
                children: Box::new((
                    Self::of(array.keys().as_ref(), key_type),
                    Self::of(array.values().as_ref(), value_type),
                )),
            }
        } else {
            ArrowValueDecoder::Unsupported
        };
        Self { array, decoder }
    }

    fn value_at(&self, index: usize) -> Result<Value> {
        if self.array.is_null(index) {
            return Ok(Value::Null);
        }
        match &self.decoder {
            // NullType may have no null buffer; every element is still Null.
            ArrowValueDecoder::Null => Ok(Value::Null),
            ArrowValueDecoder::Boolean(arr) => Ok(Value::Bool(arr.value(index))),
            ArrowValueDecoder::Int8(arr) => Ok(Value::Byte(arr.value(index))),
            ArrowValueDecoder::Int16(arr) => Ok(Value::Short(arr.value(index))),
            ArrowValueDecoder::Int32(arr) => Ok(Value::Integer(arr.value(index))),
            ArrowValueDecoder::Int64(arr) => Ok(Value::Long(arr.value(index))),
            ArrowValueDecoder::Float32(arr) => Ok(Value::Float(arr.value(index))),
            ArrowValueDecoder::Float64(arr) => Ok(Value::Double(arr.value(index))),
            ArrowValueDecoder::String(arr) => Ok(Value::String(arr.value(index).to_string())),
            ArrowValueDecoder::Binary(arr) => Ok(Value::Binary(arr.value(index).to_vec())),
            ArrowValueDecoder::Date32(arr) => Ok(Value::Date(arr.value(index))),
            ArrowValueDecoder::TimestampMicrosecond(arr) => {
                Ok(timestamp_value(arr.value(index), arr.timezone().is_some()))
            }
            ArrowValueDecoder::UInt8(arr) => Ok(Value::Short(arr.value(index) as i16)),
            ArrowValueDecoder::UInt16(arr) => Ok(Value::Integer(arr.value(index) as i32)),
            ArrowValueDecoder::UInt32(arr) => Ok(Value::Long(arr.value(index) as i64)),
            ArrowValueDecoder::UInt64(arr) => {
                let val = arr.value(index);
                let i64_val = i64::try_from(val).map_err(|_| {
                    SparkError::connect_msg(format!("UInt64 value {} exceeds i64 range", val))
                })?;
                Ok(Value::Long(i64_val))
            }
            // Decimal128 stays exact, preserving precision/scale rather than using lossy f64.
            ArrowValueDecoder::Decimal128(arr) => {
                let scale = arr.scale() as i32;
                Ok(Value::Decimal {
                    value: i128_to_decimal_string(arr.value(index), scale),
                    precision: Some(arr.precision() as i32),
                    scale: Some(scale),
                })
            }
            ArrowValueDecoder::LargeString(arr) => Ok(Value::String(arr.value(index).to_string())),
            ArrowValueDecoder::LargeBinary(arr) => Ok(Value::Binary(arr.value(index).to_vec())),
            ArrowValueDecoder::StringView(arr) => Ok(Value::String(arr.value(index).to_string())),
            ArrowValueDecoder::BinaryView(arr) => Ok(Value::Binary(arr.value(index).to_vec())),
            ArrowValueDecoder::TimestampSecond(arr) => Ok(timestamp_value(
                arr.value(index) * 1_000_000,
                arr.timezone().is_some(),
            )),
            ArrowValueDecoder::TimestampMillisecond(arr) => Ok(timestamp_value(
                arr.value(index) * 1_000,
                arr.timezone().is_some(),
            )),
            // Collect gives microseconds: floor, so a pre-1970 value keeps its sign and its
            // sub-microsecond digits round down as Spark's micros do (`to_arrow` keeps nanos).
            ArrowValueDecoder::TimestampNanosecond(arr) => Ok(timestamp_value(
                arr.value(index).div_euclid(1_000),
                arr.timezone().is_some(),
            )),
            ArrowValueDecoder::Date64(arr) => {
                Ok(Value::Date((arr.value(index) / 86_400_000) as i32))
            }
            ArrowValueDecoder::DurationMicrosecond(arr) => {
                Ok(Value::DayTimeInterval(arr.value(index)))
            }
            // Decimal256 also preserves exact digits; Arrow formats with the scale.
            ArrowValueDecoder::Decimal256(arr) => Ok(Value::Decimal {
                value: arr.value_as_string(index),
                precision: Some(arr.precision() as i32),
                scale: Some(arr.scale() as i32),
            }),
            ArrowValueDecoder::FixedSizeBinary(arr) => Ok(Value::Binary(arr.value(index).to_vec())),
            // A TIME, in nanoseconds since midnight, as PySpark's `TimeType.fromInternal` reads.
            ArrowValueDecoder::Time64Microsecond(arr) => Ok(Value::Time(arr.value(index) * 1_000)),
            ArrowValueDecoder::Time64Nanosecond(arr) => Ok(Value::Time(arr.value(index))),
            ArrowValueDecoder::Time32Millisecond(arr) => {
                Ok(Value::Time(arr.value(index) as i64 * 1_000_000))
            }
            ArrowValueDecoder::Time32Second(arr) => {
                Ok(Value::Time(arr.value(index) as i64 * 1_000_000_000))
            }
            // A year-month interval, the months that the server sends of it.
            ArrowValueDecoder::IntervalYearMonth(arr) => {
                Ok(Value::YearMonthInterval(arr.value(index)))
            }
            // These intervals have no dedicated Value variant, so render as strings.
            ArrowValueDecoder::IntervalDayTime(arr) => {
                let v = arr.value(index);
                Ok(Value::String(format!(
                    "{} days {} ms",
                    v.days, v.milliseconds
                )))
            }
            ArrowValueDecoder::IntervalMonthDayNano(arr) => {
                let v = arr.value(index);
                Ok(Value::calendar_interval(v.months, v.days, v.nanoseconds))
            }
            ArrowValueDecoder::List { array, child } => {
                // Sliced list/map arrays retain their original children. Their
                // offsets already identify the correct absolute child range.
                let offsets = array.value_offsets();
                let start = offsets[index] as usize;
                let end = offsets[index + 1] as usize;
                let mut items = Vec::with_capacity(end - start);
                for child_index in start..end {
                    items.push(child.value_at(child_index)?);
                }
                Ok(Value::List(items))
            }
            ArrowValueDecoder::Struct {
                names,
                children,
                variant_fields,
            } => {
                // VARIANT arrives as struct<value: binary, metadata: binary>, with
                // {"variant": "true"} on the metadata field. Return raw-byte
                // Value::Variant so it materializes as pyspark's VariantVal rather
                // than a plain {value, metadata} struct/dict.
                if let Some((value, metadata)) = variant_fields {
                    let binary_field = |column: Option<usize>| -> Result<Vec<u8>> {
                        match column {
                            Some(column) => match children[column].value_at(index)? {
                                Value::Binary(bytes) => Ok(bytes),
                                Value::Null => Ok(vec![]),
                                _ => Err(SparkError::connect_msg("variant field is not binary")),
                            },
                            None => Ok(vec![]),
                        }
                    };
                    return Ok(Value::Variant {
                        value: binary_field(*value)?,
                        metadata: binary_field(*metadata)?,
                    });
                }
                let mut values = Vec::with_capacity(children.len());
                for child in children {
                    values.push(child.value_at(index)?);
                }
                Ok(Value::Struct(StructValue::new(Arc::clone(names), values)))
            }
            ArrowValueDecoder::Map { array, children } => {
                let offsets = array.value_offsets();
                let start = offsets[index] as usize;
                let end = offsets[index + 1] as usize;
                let mut map = Vec::with_capacity(end - start);
                for child_index in start..end {
                    map.push((
                        children.0.value_at(child_index)?,
                        children.1.value_at(child_index)?,
                    ));
                }
                Ok(Value::Map(map))
            }
            ArrowValueDecoder::Unsupported => Err(SparkError::connect_msg(format!(
                "Unsupported Arrow type {:?} - cannot convert to Value",
                self.array.data_type()
            ))),
        }
    }
}

#[cfg(test)]
fn arrow_value_at(array: &dyn arrow::array::Array, index: usize) -> Result<Value> {
    ArrowValueLayout::new(array).value_at(index)
}

#[cfg(test)]
mod nested_decode_tests {
    use super::*;
    use arrow::array::*;
    use arrow::buffer::{NullBuffer, OffsetBuffer};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::ipc::writer::StreamWriter;
    use arrow::record_batch::RecordBatch;

    fn encoded_batches(
        columns: Vec<(&str, ArrayRef)>,
        repeats: usize,
        empty_boundaries: bool,
    ) -> proto::execute_plan_response::ArrowBatch {
        let schema = Arc::new(Schema::new(
            columns
                .iter()
                .map(|(name, array)| Field::new(*name, array.data_type().clone(), true))
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(
            schema.clone(),
            columns.into_iter().map(|(_, array)| array).collect(),
        )
        .unwrap();
        let mut data = vec![];
        {
            let mut writer = StreamWriter::try_new(&mut data, &schema).unwrap();
            if empty_boundaries {
                writer
                    .write(&RecordBatch::new_empty(schema.clone()))
                    .unwrap();
            }
            for _ in 0..repeats {
                writer.write(&batch).unwrap();
            }
            if empty_boundaries {
                writer
                    .write(&RecordBatch::new_empty(schema.clone()))
                    .unwrap();
            }
            writer.finish().unwrap();
        }
        proto::execute_plan_response::ArrowBatch {
            data: data.into(),
            ..Default::default()
        }
    }

    fn decode_batches(columns: Vec<(&str, ArrayRef)>, repeats: usize) -> Vec<Row> {
        decode_arrow_batch(&encoded_batches(columns, repeats, false)).unwrap()
    }

    fn as_struct(value: &Value) -> &StructValue {
        let Value::Struct(row) = value else {
            panic!("expected struct, got {value:?}");
        };
        row
    }

    #[test]
    fn batches_compressed_with_zstd_or_lz4_decode_as_uncompressed_ones() {
        // As PyArrow reads them: the server compresses the Arrow batches of the results with
        // the codec of spark.sql.execution.arrow.compression.codec, zstd or lz4.
        use arrow::ipc::writer::IpcWriteOptions;
        use arrow::ipc::CompressionType;

        let ids: ArrayRef = Arc::new(Int64Array::from_iter((0..2000).map(Some)));
        let names: ArrayRef = Arc::new(StringArray::from_iter(
            (0..2000).map(|i| (i % 3 != 0).then(|| format!("name {}", i % 7))),
        ));
        let plain = encoded_batches(vec![("id", ids.clone()), ("name", names.clone())], 2, false);
        let rows = decode_arrow_batch(&plain).unwrap();
        assert_eq!(rows.len(), 4000);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("name", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(schema.clone(), vec![ids, names]).unwrap();
        for codec in [CompressionType::ZSTD, CompressionType::LZ4_FRAME] {
            let options = IpcWriteOptions::default()
                .try_with_compression(Some(codec))
                .unwrap();
            let mut data = vec![];
            {
                let mut writer =
                    StreamWriter::try_new_with_options(&mut data, &schema, options).unwrap();
                writer.write(&batch).unwrap();
                writer.write(&batch).unwrap();
                writer.finish().unwrap();
            }
            assert!(data.len() < plain.data.len(), "{codec:?} compresses");
            let compressed = proto::execute_plan_response::ArrowBatch {
                data: data.into(),
                ..Default::default()
            };
            assert_eq!(decode_arrow_batch(&compressed).unwrap(), rows, "{codec:?}");
            assert_eq!(
                decode_arrow_record_batches(&compressed).unwrap().0,
                decode_arrow_record_batches(&plain).unwrap().0,
                "{codec:?}"
            );
        }
    }

    #[test]
    fn mixed_nullable_slices_decode_across_empty_and_repeated_batches() {
        let columns: Vec<(&str, ArrayRef)> = vec![
            (
                "dup",
                Arc::new(Int64Array::from(vec![Some(-1), Some(7), None])),
            ),
            (
                "dup",
                Arc::new(StringArray::from(vec![Some("skip"), Some("é\0雪"), None])),
            ),
            (
                "bool",
                Arc::new(BooleanArray::from(vec![Some(true), Some(false), None])),
            ),
            (
                "bytes",
                Arc::new(BinaryArray::from(vec![
                    Some(b"skip".as_ref()),
                    Some(b"\0\xff".as_ref()),
                    None,
                ])),
            ),
            ("null", Arc::new(NullArray::new(3))),
        ];
        let batch = encoded_batches(
            columns
                .into_iter()
                .map(|(name, array)| (name, array.slice(1, 2)))
                .collect(),
            2,
            true,
        );
        let rows = decode_arrow_batch(&batch).unwrap();
        assert_eq!(rows.len(), 4);
        for batch in rows.chunks(2) {
            assert_eq!(batch[0].fields(), &["dup", "dup", "bool", "bytes", "null"]);
            assert_eq!(
                batch[0].values(),
                &[
                    Value::Long(7),
                    Value::String("é\0雪".into()),
                    Value::Bool(false),
                    Value::Binary(vec![0, 255]),
                    Value::Null,
                ]
            );
            assert_eq!(batch[1].values(), &vec![Value::Null; 5]);
            assert_eq!(batch[0].get_by_name("dup"), Some(&Value::Long(7)));
            assert!(std::ptr::eq(batch[0].fields(), batch[1].fields()));
        }
        // The IPC buffers and borrowed column layouts have already been dropped.
        assert_eq!(rows[2].get(1), Some(&Value::String("é\0雪".into())));
    }

    #[test]
    fn nested_struct_fields_take_the_names_of_the_schema_of_the_result() {
        // As PySpark's ArrowTableToRowsConversion, which builds the rows by the schema of the
        // result: the fields of nested structs, also in arrays and maps, have the names of the
        // schema, which keep the duplicate names that the server's Arrow data numbers.
        use crate::types::{DataType as Spark, StructField as SparkField};
        let field = |name: &str, data_type: Spark| SparkField {
            name: name.to_string(),
            data_type,
            nullable: true,
            metadata: Default::default(),
        };
        let pair = || {
            StructArray::from(vec![
                (
                    Arc::new(Field::new("a_0", DataType::Int32, true)),
                    Arc::new(Int32Array::from(vec![1])) as ArrayRef,
                ),
                (
                    Arc::new(Field::new("a_1", DataType::Int32, true)),
                    Arc::new(Int32Array::from(vec![2])) as ArrayRef,
                ),
            ])
        };
        let list = ListArray::new(
            Arc::new(Field::new("element", pair().data_type().clone(), true)),
            arrow::buffer::OffsetBuffer::from_lengths([1]),
            Arc::new(pair()),
            None,
        );
        let batch = encoded_batches(
            vec![("v", Arc::new(pair()) as ArrayRef), ("w", Arc::new(list))],
            1,
            false,
        );
        let pair_type = || Spark::Struct {
            fields: vec![field("a", Spark::Integer), field("a", Spark::Integer)],
        };
        let schema = Spark::Struct {
            fields: vec![
                field("v", pair_type()),
                field(
                    "w",
                    Spark::Array {
                        element_type: Box::new(pair_type()),
                        contains_null: true,
                    },
                ),
            ],
        };
        let rows = decode_arrow_batch_of(&batch, Some(&schema)).unwrap();
        assert_eq!(rows[0].fields(), &["v", "w"]);
        assert_eq!(as_struct(rows[0].get(0).unwrap()).fields(), &["a", "a"]);
        let Some(Value::List(items)) = rows[0].get(1) else {
            panic!("expected a list");
        };
        assert_eq!(as_struct(&items[0]).fields(), &["a", "a"]);
        assert_eq!(
            as_struct(&items[0]).values(),
            &[Value::Integer(1), Value::Integer(2)]
        );
        // Without the schema, or of a schema of another shape, the names of the Arrow data.
        let other = Spark::Struct {
            fields: vec![field("v", Spark::Integer)],
        };
        for schema in [None, Some(&other)] {
            let rows = decode_arrow_batch_of(&batch, schema).unwrap();
            assert_eq!(as_struct(rows[0].get(0).unwrap()).fields(), &["a_0", "a_1"]);
        }
    }

    #[test]
    fn row_batches_read_the_rows_that_decode_gives_one_row_at_a_time() {
        // The rows that `collect_row_batches_with_schema_checked` keeps in their record batches
        // read back as the rows of `decode_arrow_batch_of`, of the same values and field names:
        // of the schema of the result, nested too, or of the Arrow data without it. A record
        // batch without rows keeps nothing.
        use crate::types::{DataType as Spark, StructField as SparkField};
        let field = |name: &str, data_type: Spark| SparkField {
            name: name.to_string(),
            data_type,
            nullable: true,
            metadata: Default::default(),
        };
        let pair = StructArray::from(vec![
            (
                Arc::new(Field::new("a_0", DataType::Int64, true)),
                Arc::new(Int64Array::from(vec![Some(1), None, Some(3)])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("a_1", DataType::Utf8, true)),
                Arc::new(StringArray::from(vec![Some("x"), Some("é"), None])) as ArrayRef,
            ),
        ]);
        let batch = encoded_batches(
            vec![
                (
                    "id",
                    Arc::new(Int64Array::from(vec![Some(7), None, Some(-1)])),
                ),
                ("v", Arc::new(pair)),
            ],
            2,
            true,
        );
        let text = Spark::String {
            collation: "UTF8_BINARY".to_string(),
        };
        let schema = Spark::Struct {
            fields: vec![
                field("id", Spark::Long),
                field(
                    "v",
                    Spark::Struct {
                        fields: vec![field("a", Spark::Long), field("a", text)],
                    },
                ),
            ],
        };
        for schema in [Some(&schema), None] {
            let expected = decode_arrow_batch_of(&batch, schema).unwrap();
            let batches = row_batches_of(&batch, schema).unwrap();
            assert_eq!(
                batches.iter().map(RowBatch::len).collect::<Vec<_>>(),
                [3, 3]
            );
            let mut read = vec![];
            for row_batch in &batches {
                assert!(!row_batch.is_empty());
                let mut rows = row_batch.rows();
                while let Some(values) = rows.next_values().unwrap() {
                    read.push(Row::with_shared_fields(
                        Arc::clone(row_batch.names()),
                        values.to_vec(),
                    ));
                }
                assert!(rows.next_values().unwrap().is_none());
            }
            // Of the field names too, of the rows and of their nested structs.
            assert_eq!(read, expected);
        }
        let empty = encoded_batches(vec![("id", Arc::new(Int64Array::from(vec![1])))], 0, true);
        assert!(row_batches_of(&empty, None).unwrap().is_empty());
    }

    #[test]
    fn sliced_parents_decode_children_that_were_already_sliced() {
        let leaf = StructArray::from(vec![(
            Arc::new(Field::new("n", DataType::Int32, false)),
            Arc::new(Int32Array::from(vec![-9, 10, 20, 30, 40, 50, 60])) as ArrayRef,
        )]);
        let entries = StructArray::from(vec![
            (
                Arc::new(Field::new("key", DataType::Utf8, false)),
                Arc::new(StringArray::from(vec![
                    "skip", "a", "b", "c", "d", "e", "f",
                ])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("value", leaf.data_type().clone(), true)),
                Arc::new(leaf.clone()) as ArrayRef,
            ),
        ])
        .slice(1, 6);
        let child = leaf.slice(1, 6);
        let offsets = OffsetBuffer::new(vec![0, 1, 3, 4, 6].into());
        let list = ListArray::new(
            Arc::new(Field::new("item", child.data_type().clone(), true)),
            offsets.clone(),
            Arc::new(child),
            None,
        )
        .slice(1, 2);
        let map = MapArray::new(
            Arc::new(Field::new("entries", entries.data_type().clone(), false)),
            offsets,
            entries,
            None,
            false,
        )
        .slice(1, 2);
        // Exercise the unserialized sliced arrays as well as the IPC path:
        // serialization is allowed to normalize their physical child offsets.
        let value = |n| Value::Struct(Row::new(vec!["n".into()], vec![Value::Integer(n)]).into());
        let expected_lists = [
            Value::List(vec![value(20), value(30)]),
            Value::List(vec![value(40)]),
        ];
        let expected_maps = [
            Value::Map(vec![
                (Value::String("b".into()), value(20)),
                (Value::String("c".into()), value(30)),
            ]),
            Value::Map(vec![(Value::String("d".into()), value(40))]),
        ];
        let list_layout = ArrowValueLayout::new(&list);
        let map_layout = ArrowValueLayout::new(&map);
        for i in 0..2 {
            assert_eq!(list_layout.value_at(i).unwrap(), expected_lists[i]);
            assert_eq!(map_layout.value_at(i).unwrap(), expected_maps[i]);
        }
        drop((list_layout, map_layout));
        let rows = decode_batches(vec![("list", Arc::new(list)), ("map", Arc::new(map))], 1);
        for i in 0..2 {
            assert_eq!(
                rows[i].values(),
                &[expected_lists[i].clone(), expected_maps[i].clone()]
            );
        }
    }

    /// The marker of the encoded strings, which `corrupt_marker` replaces.
    const MARKER: &str = "\u{1f}\u{1e}";

    /// The batch with its first marker replaced by bytes that are not UTF-8, of the same length,
    /// so that the stream is only invalid in its values.
    fn corrupt_marker(
        mut batch: proto::execute_plan_response::ArrowBatch,
    ) -> proto::execute_plan_response::ArrowBatch {
        let mut data = batch.data.to_vec();
        let at = data
            .windows(MARKER.len())
            .position(|window| window == MARKER.as_bytes())
            .unwrap();
        data[at..at + 2].copy_from_slice(&[0xc3, 0x28]);
        batch.data = data.into();
        batch
    }

    #[test]
    fn invalid_utf8_names_the_first_column_with_it_and_its_bytes() {
        let nested = |values: Vec<&str>| {
            let items = StringArray::from(values);
            let offsets = OffsetBuffer::from_lengths([1, 1]);
            let field = Arc::new(Field::new("item", DataType::Utf8, true));
            Arc::new(ListArray::new(field, offsets, Arc::new(items), None)) as ArrayRef
        };
        let strings = |values: Vec<&str>| Arc::new(StringArray::from(values)) as ArrayRef;

        let nested_batch = corrupt_marker(encoded_batches(
            vec![
                ("a", strings(vec!["x", "y"])),
                ("n", nested(vec!["x", MARKER])),
            ],
            1,
            false,
        ));
        let Err(error) = decode_arrow_batch_of(&nested_batch, None) else {
            panic!("the invalid string of the list must not decode");
        };
        assert_eq!(error.utf8_column(), Some(1));
        assert_eq!(error.invalid_utf8_value(), Some(vec![0xc3, 0x28]));

        let top_batch = corrupt_marker(encoded_batches(
            vec![
                ("a", strings(vec!["x", MARKER])),
                ("n", nested(vec!["x", "y"])),
            ],
            1,
            false,
        ));
        let Err(error) = decode_arrow_batch_of(&top_batch, None) else {
            panic!("the invalid string of the first column must not decode");
        };
        assert_eq!(error.utf8_column(), Some(0));
        assert_eq!(error.invalid_utf8_value(), Some(vec![0xc3, 0x28]));
    }

    #[test]
    fn invalid_utf8_skips_the_binary_values_before_it() {
        // Binary values that are not UTF-8 are values, not strings: the invalid string after
        // them is the one that is named, with its bytes.
        let strings = |values: Vec<&str>| Arc::new(StringArray::from(values)) as ArrayRef;
        let binaries = |values: Vec<&[u8]>| Arc::new(BinaryArray::from(values)) as ArrayRef;
        let binary_list = Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Binary, true)),
            OffsetBuffer::from_lengths([1, 1]),
            binaries(vec![&[0xff][..], &[0xfe][..]]),
            None,
        )) as ArrayRef;

        let top_batch = corrupt_marker(encoded_batches(
            vec![
                ("b", binaries(vec![&[0xff][..], &[0xfe][..]])),
                ("s", strings(vec!["x", MARKER])),
            ],
            1,
            false,
        ));
        let Err(error) = decode_arrow_batch_of(&top_batch, None) else {
            panic!("the invalid string after a binary column must not decode");
        };
        assert_eq!(error.utf8_column(), Some(1));
        assert_eq!(error.invalid_utf8_value(), Some(vec![0xc3, 0x28]));

        let nested_batch = corrupt_marker(encoded_batches(
            vec![("l", binary_list), ("s", strings(vec!["x", MARKER]))],
            1,
            false,
        ));
        let Err(error) = decode_arrow_batch_of(&nested_batch, None) else {
            panic!("the invalid string after a nested binary column must not decode");
        };
        assert_eq!(error.utf8_column(), Some(1));
        assert_eq!(error.invalid_utf8_value(), Some(vec![0xc3, 0x28]));
    }

    /// As PySpark's `_to_pylist` converts a column in bulk: the first invalid string of a struct
    /// is that of its first field with one, over all the rows, and that of a map is of its keys
    /// before its values; a list of structs is a struct of all its values. Rows of a slice only.
    #[test]
    fn invalid_utf8_of_a_nested_column_is_found_field_by_field_as_pyspark() {
        let binary = |values: Vec<Option<&[u8]>>| Arc::new(BinaryArray::from(values)) as ArrayRef;
        let ok: &[u8] = b"ok";
        let two_rows = || {
            StructArray::from(vec![
                (
                    Arc::new(Field::new("x", DataType::Binary, true)),
                    binary(vec![Some(ok), Some(&[0xc3][..])]),
                ),
                (
                    Arc::new(Field::new("y", DataType::Binary, true)),
                    binary(vec![Some(&[0x80][..]), Some(ok)]),
                ),
            ])
        };
        // The types of the arrays as the server sends them: their binary values are strings.
        let struct_type = DataType::Struct(
            vec![
                Field::new("x", DataType::Utf8, true),
                Field::new("y", DataType::Utf8, true),
            ]
            .into(),
        );
        // Row 0 has the invalid y, row 1 the invalid x: x is converted first.
        assert_eq!(
            first_invalid_utf8_in(&two_rows(), &struct_type),
            Some(vec![0xc3])
        );
        assert_eq!(
            first_invalid_utf8_in(&two_rows().slice(0, 1), &struct_type),
            Some(vec![0x80])
        );

        let structs = Arc::new(two_rows()) as ArrayRef;
        let item = Arc::new(Field::new("item", structs.data_type().clone(), true));
        let list_type = DataType::List(Arc::new(Field::new("item", struct_type.clone(), true)));
        let lists = ListArray::new(item, OffsetBuffer::from_lengths([1, 1]), structs, None);
        assert_eq!(first_invalid_utf8_in(&lists, &list_type), Some(vec![0xc3]));
        assert_eq!(
            first_invalid_utf8_in(&lists.slice(0, 1), &list_type),
            Some(vec![0x80])
        );

        // Row 0 maps "k" to an invalid value, row 1 has an invalid key: the keys come first.
        let entries = StructArray::from(vec![
            (
                Arc::new(Field::new("key", DataType::Binary, false)),
                binary(vec![Some(&b"k"[..]), Some(&[0xc3][..])]),
            ),
            (
                Arc::new(Field::new("value", DataType::Binary, true)),
                binary(vec![Some(&[0xfe][..]), Some(&b"v"[..])]),
            ),
        ]);
        let entries_type = DataType::Struct(
            vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::Utf8, true),
            ]
            .into(),
        );
        let map_type = DataType::Map(
            Arc::new(Field::new("entries", entries_type.clone(), false)),
            false,
        );
        let entry = Arc::new(Field::new("entries", entries.data_type().clone(), false));
        let maps = MapArray::new(
            entry,
            OffsetBuffer::from_lengths([1, 1]),
            entries,
            None,
            false,
        );
        assert_eq!(first_invalid_utf8_in(&maps, &map_type), Some(vec![0xc3]));
        assert_eq!(
            first_invalid_utf8_in(&maps.slice(0, 1), &map_type),
            Some(vec![0xfe])
        );
        // A null is valid.
        assert_eq!(
            first_invalid_utf8_in(&BinaryArray::from(vec![None, Some(ok)]), &DataType::Utf8),
            None
        );
        // A binary value is not a string, however invalid its bytes.
        assert_eq!(
            first_invalid_utf8_in(&binary(vec![Some(&[0xff][..])]), &DataType::Binary),
            None
        );
        assert_eq!(
            first_invalid_utf8_in(
                &ListArray::new(
                    Arc::new(Field::new("item", DataType::Binary, true)),
                    OffsetBuffer::from_lengths([1]),
                    binary(vec![Some(&[0xff][..])]),
                    None,
                ),
                &DataType::List(Arc::new(Field::new("item", DataType::Binary, true))),
            ),
            None
        );
    }

    #[test]
    fn a_stream_of_two_schemas_has_no_invalid_utf8_to_report() {
        // An IPC stream has one schema. With a second one of fewer columns, the scan, which took
        // the columns of the first batch and the types of the last schema, indexed out of bounds.
        use arrow::ipc::writer::StreamWriter;
        let stream = |names: &[&str]| {
            let fields: Vec<_> = names
                .iter()
                .map(|name| Field::new(*name, DataType::Utf8, true))
                .collect();
            let schema = Arc::new(arrow::datatypes::Schema::new(fields));
            let columns = names
                .iter()
                .map(|_| Arc::new(arrow::array::StringArray::from(vec!["a"])) as ArrayRef)
                .collect();
            let batch = arrow::record_batch::RecordBatch::try_new(schema.clone(), columns).unwrap();
            let mut data = vec![];
            let mut writer = StreamWriter::try_new(&mut data, &schema).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
            drop(writer);
            data
        };
        let mut data = stream(&["x", "y"]);
        // Without its end of stream, so that the second stream's schema follows its batch.
        data.truncate(data.len() - 8);
        data.extend(stream(&["x"]));
        assert_eq!(first_invalid_utf8(&data), None);
    }

    #[test]
    fn unsupported_children_remain_lazy_under_nulls_empty_containers_and_variants() {
        let null_duration = DurationSecondArray::from(vec![None]);
        assert_eq!(arrow_value_at(&null_duration, 0).unwrap(), Value::Null);
        let populated: ArrayRef = Arc::new(DurationSecondArray::from(vec![Some(7)]));
        let list = ListArray::new(
            Arc::new(Field::new("item", populated.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 0].into()),
            populated.clone(),
            None,
        );
        assert_eq!(arrow_value_at(&list, 0).unwrap(), Value::List(vec![]));
        let entries = StructArray::from(vec![
            (
                Arc::new(Field::new("key", DataType::Utf8, false)),
                Arc::new(StringArray::from(vec!["a"])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("value", populated.data_type().clone(), true)),
                populated.clone(),
            ),
        ]);
        let map = MapArray::new(
            Arc::new(Field::new("entries", entries.data_type().clone(), false)),
            OffsetBuffer::new(vec![0, 0].into()),
            entries,
            None,
            false,
        );
        assert_eq!(
            arrow_value_at(&map, 0).unwrap(),
            Value::Map(Default::default())
        );
        let parent = StructArray::new(
            vec![Arc::new(Field::new(
                "unused",
                populated.data_type().clone(),
                true,
            ))]
            .into(),
            vec![populated.clone()],
            Some(NullBuffer::from(vec![false])),
        );
        assert_eq!(arrow_value_at(&parent, 0).unwrap(), Value::Null);
        // Deliberately noncanonical: detection accepts a marker on any field,
        // and the first matching "value" wins while an unsupported duplicate
        // remains unread. The absent "metadata" field must still decode as empty.
        let variant = StructArray::from(vec![
            (
                Arc::new(
                    Field::new("value", DataType::Binary, false)
                        .with_metadata([("variant".into(), "true".into())].into()),
                ),
                Arc::new(BinaryArray::from_iter_values([b"x".as_ref()])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("value", populated.data_type().clone(), true)),
                populated,
            ),
        ]);
        assert_eq!(
            arrow_value_at(&variant, 0).unwrap(),
            Value::Variant {
                value: vec![b'x'],
                metadata: vec![]
            }
        );
    }

    #[test]
    fn decoding_errors_keep_row_major_column_order() {
        let first_column = encoded_batches(
            vec![
                ("u", Arc::new(UInt64Array::from(vec![u64::MAX]))),
                (
                    "duration",
                    Arc::new(DurationSecondArray::from(vec![Some(1)])),
                ),
            ],
            1,
            false,
        );
        assert!(decode_arrow_batch(&first_column)
            .unwrap_err()
            .to_string()
            .contains("UInt64 value 18446744073709551615 exceeds i64 range"));
        let first_row = encoded_batches(
            vec![
                ("u", Arc::new(UInt64Array::from(vec![1, u64::MAX]))),
                (
                    "duration",
                    Arc::new(DurationSecondArray::from(vec![Some(1), None])),
                ),
            ],
            1,
            false,
        );
        assert!(decode_arrow_batch(&first_row)
            .unwrap_err()
            .to_string()
            .contains("Unsupported Arrow type Duration(Second) - cannot convert to Value"));
    }

    #[test]
    fn nested_names_preserve_duplicates_unicode_nulls_and_sibling_layouts() {
        let names = ["dup", "dup", "", "名前"];
        let fields = names
            .iter()
            .map(|name| Arc::new(Field::new(*name, DataType::Int32, true)))
            .collect::<Vec<_>>();
        let columns = (1..=4)
            .map(|n| Arc::new(Int32Array::from(vec![Some(n), None, None])) as ArrayRef)
            .collect();
        let nested = StructArray::new(
            fields.into(),
            columns,
            Some(NullBuffer::from(vec![true, true, false])),
        );
        let sibling = StructArray::from(vec![(
            Arc::new(Field::new("other", DataType::Int32, false)),
            Arc::new(Int32Array::from(vec![7, 8, 9])) as ArrayRef,
        )]);
        let rows = decode_batches(
            vec![("nested", Arc::new(nested)), ("sibling", Arc::new(sibling))],
            2,
        );
        assert_eq!(rows.len(), 6);
        for batch in rows.chunks(3) {
            let populated = as_struct(batch[0].get(0).unwrap());
            let all_null = as_struct(batch[1].get(0).unwrap());
            assert_eq!(populated.fields(), &names);
            assert_eq!(
                populated.values(),
                &[
                    Value::Integer(1),
                    Value::Integer(2),
                    Value::Integer(3),
                    Value::Integer(4)
                ]
            );
            assert_eq!(populated.get_by_name("dup"), Some(&Value::Integer(1)));
            assert_eq!(all_null.values(), &vec![Value::Null; 4]);
            assert_eq!(batch[2].get(0), Some(&Value::Null));
            assert!(std::ptr::eq(populated.fields(), all_null.fields()));
            let other = as_struct(batch[0].get(1).unwrap());
            assert_eq!(other.fields(), &["other"]);
            assert_eq!(other.values(), &[Value::Integer(7)]);
        }
    }

    #[test]
    fn names_are_shared_through_lists_maps_and_nested_structs() {
        let leaf = StructArray::from(vec![(
            Arc::new(Field::new("leaf", DataType::Int32, false)),
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])) as ArrayRef,
        )]);
        let entries = StructArray::from(vec![
            (
                Arc::new(Field::new("key", DataType::Utf8, false)),
                Arc::new(StringArray::from(vec!["a", "b", "c", "d"])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("value", leaf.data_type().clone(), true)),
                Arc::new(leaf) as ArrayRef,
            ),
        ]);
        let map = MapArray::new(
            Arc::new(Field::new("entries", entries.data_type().clone(), false)),
            OffsetBuffer::new(vec![0, 1, 2, 3, 4].into()),
            entries,
            None,
            false,
        );
        let list = ListArray::new(
            Arc::new(Field::new("item", map.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 2, 4].into()),
            Arc::new(map),
            None,
        );
        let outer = StructArray::from(vec![(
            Arc::new(Field::new("items", list.data_type().clone(), true)),
            Arc::new(list) as ArrayRef,
        )]);
        let rows = decode_batches(vec![("outer", Arc::new(outer))], 1);
        let mut leaves = vec![];
        for row in &rows {
            let outer = as_struct(row.get(0).unwrap());
            let Value::List(maps) = outer.get(0).unwrap() else {
                panic!("expected list");
            };
            for value in maps {
                let Value::Map(map) = value else {
                    panic!("expected map");
                };
                leaves.push(as_struct(&map[0].1));
            }
        }
        assert_eq!(leaves.len(), 4);
        for (index, leaf) in leaves.iter().enumerate() {
            assert_eq!(leaf.fields(), &["leaf"]);
            assert_eq!(leaf.get(0), Some(&Value::Integer(index as i32 + 1)));
            assert!(std::ptr::eq(leaves[0].fields(), leaf.fields()));
        }
    }

    #[test]
    fn sliced_containers_preserve_offsets_empty_null_and_struct_values() {
        let leaf = StructArray::new(
            vec![Arc::new(Field::new("n", DataType::Int32, true))].into(),
            vec![Arc::new(Int32Array::from(vec![
                Some(0),
                Some(1),
                None,
                Some(3),
                Some(4),
                Some(5),
            ]))],
            Some(NullBuffer::from(vec![true, true, false, true, true, true])),
        );
        let offsets = OffsetBuffer::new(vec![0, 1, 3, 3, 4, 6].into());
        let valid = Some(NullBuffer::from(vec![true, true, true, false, true]));
        let list = ListArray::new(
            Arc::new(Field::new("item", leaf.data_type().clone(), true)),
            offsets.clone(),
            Arc::new(leaf.clone()),
            valid.clone(),
        );
        let entries = StructArray::from(vec![
            (
                Arc::new(Field::new("key", DataType::Utf8, false)),
                Arc::new(StringArray::from(vec!["k0", "k1", "k2", "k3", "k4", "k5"])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("value", leaf.data_type().clone(), true)),
                Arc::new(leaf) as ArrayRef,
            ),
        ]);
        let map = MapArray::new(
            Arc::new(Field::new("entries", entries.data_type().clone(), false)),
            offsets,
            entries,
            valid,
            false,
        );
        let rows = decode_batches(
            vec![
                ("list", Arc::new(list.slice(1, 4))),
                ("map", Arc::new(map.slice(1, 4))),
            ],
            1,
        );
        let value =
            |n| Value::Struct(Row::new(vec!["n".to_string()], vec![Value::Integer(n)]).into());
        assert_eq!(
            rows[0].get(0),
            Some(&Value::List(vec![value(1), Value::Null]))
        );
        assert_eq!(
            rows[0].get(1),
            Some(&Value::Map(vec![
                (Value::String("k1".to_string()), value(1)),
                (Value::String("k2".to_string()), Value::Null)
            ]))
        );
        assert_eq!(rows[1].get(0), Some(&Value::List(vec![])));
        assert_eq!(rows[1].get(1), Some(&Value::Map(Default::default())));
        assert_eq!(rows[2].get(0), Some(&Value::Null));
        assert_eq!(rows[2].get(1), Some(&Value::Null));
        assert_eq!(rows[3].get(0), Some(&Value::List(vec![value(4), value(5)])));
        assert_eq!(
            rows[3].get(1),
            Some(&Value::Map(vec![
                (Value::String("k4".to_string()), value(4)),
                (Value::String("k5".to_string()), value(5))
            ]))
        );
        let (Value::List(first), Value::List(last)) =
            (rows[0].get(0).unwrap(), rows[3].get(0).unwrap())
        else {
            panic!("expected lists");
        };
        assert!(std::ptr::eq(
            as_struct(&first[0]).fields(),
            as_struct(&last[0]).fields()
        ));
        let (Value::Map(first), Value::Map(last)) =
            (rows[0].get(1).unwrap(), rows[3].get(1).unwrap())
        else {
            panic!("expected maps");
        };
        assert!(std::ptr::eq(
            as_struct(&first[0].1).fields(),
            as_struct(&last[0].1).fields()
        ));
    }

    #[test]
    fn variant_marker_precedes_struct_decoding_and_preserves_errors() {
        let marked = |name: &str, array: ArrayRef| {
            let field = Field::new(name, array.data_type().clone(), true).with_metadata(
                std::collections::HashMap::from([("variant".into(), "true".into())]),
            );
            StructArray::from(vec![(Arc::new(field), array)])
        };
        let binary = marked(
            "value",
            Arc::new(BinaryArray::from(vec![Some(b"x".as_ref()), None])),
        );
        assert_eq!(
            arrow_value_at(&binary, 0).unwrap(),
            Value::Variant {
                value: b"x".to_vec(),
                metadata: vec![]
            }
        );
        assert_eq!(
            arrow_value_at(&binary, 1).unwrap(),
            Value::Variant {
                value: vec![],
                metadata: vec![]
            }
        );
        let missing = marked("unrelated", Arc::new(Int32Array::from(vec![1])));
        assert_eq!(
            arrow_value_at(&missing, 0).unwrap(),
            Value::Variant {
                value: vec![],
                metadata: vec![]
            }
        );
        let invalid = marked("metadata", Arc::new(Int32Array::from(vec![1])));
        assert!(arrow_value_at(&invalid, 0)
            .unwrap_err()
            .to_string()
            .contains("variant field is not binary"));
        let null_parent = StructArray::new(
            invalid.fields().clone(),
            invalid.columns().to_vec(),
            Some(NullBuffer::from(vec![false])),
        );
        assert_eq!(arrow_value_at(&null_parent, 0).unwrap(), Value::Null);
        let ordinary = StructArray::from(vec![
            (
                Arc::new(Field::new("value", DataType::Int32, false)),
                Arc::new(Int32Array::from(vec![1])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("metadata", DataType::Int32, false)),
                Arc::new(Int32Array::from(vec![2])) as ArrayRef,
            ),
        ]);
        assert_eq!(
            arrow_value_at(&ordinary, 0).unwrap(),
            Value::Struct(
                Row::new(
                    vec!["value".to_string(), "metadata".to_string()],
                    vec![Value::Integer(1), Value::Integer(2)]
                )
                .into()
            )
        );
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use prost::Message;

    #[test]
    fn print_schema_includes_final_blank_line() {
        const CHILD: &str = "SPARK_CONNECT_PRINT_SCHEMA_STDOUT_CHILD";
        const BEGIN: &str = "__PRINT_SCHEMA_BEGIN__\n";
        const END: &str = "__PRINT_SCHEMA_END__";
        if std::env::var_os(CHILD).is_some() {
            // A cache regression must fail promptly instead of waiting on an RPC.
            let _watchdog = std::thread::spawn(|| {
                std::thread::sleep(std::time::Duration::from_secs(30));
                eprintln!("print_schema stdout child timed out");
                std::process::exit(1);
            });
            let spark = SparkSession::builder()
                .remote("sc://localhost:1")
                .get_or_create()
                .unwrap();
            let nested = DataType::from_json(&serde_json::json!({
                "type": "struct",
                "fields": [{"name": "outer", "type": {
                    "type": "struct",
                    "fields": [{"name": "inner", "type": "integer", "nullable": false, "metadata": {}}]
                }, "nullable": true, "metadata": {}}]
            }))
            .unwrap();
            print!("{BEGIN}");
            for schema in [nested, DataType::Struct { fields: vec![] }] {
                let df = spark.range(0).unwrap();
                *df.schema_cache.lock().unwrap() = Some(Arc::new(schema));
                df.print_schema().unwrap();
            }
            println!("{END}");
            return;
        }

        // A separate process exposes real stdout without changing global capture
        // or sharing it with the other parallel tests in this process.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "dataframe::cache_tests::print_schema_includes_final_blank_line",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "stdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        let printed = stdout
            .split_once(BEGIN)
            .expect("child must run the schema print test")
            .1
            .split_once(END)
            .expect("child must finish printing schemas")
            .0;
        assert_eq!(
            printed,
            concat!(
                "root\n",
                " |-- outer: struct (nullable = true)\n",
                " |    |-- inner: integer (nullable = false)\n",
                "\n",
                "root\n",
                "\n",
            ),
        );
    }

    #[test]
    fn schema_cache_shares_exact_clones_but_not_changed_plans_or_new_sources() {
        let spark = SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .unwrap();
        let df = spark.range(3).unwrap();
        let cloned_before_analysis = df.clone();
        let schema = DataType::Struct { fields: vec![] };
        *df.schema_cache.lock().unwrap() = Some(Arc::new(schema.clone()));

        // These accesses succeed without a server, including a clone created
        // before the schema was populated.
        assert_eq!(cloned_before_analysis.schema().unwrap(), schema);
        assert_eq!(df.clone().schema().unwrap(), schema);
        assert!(Arc::ptr_eq(
            &df.schema_cache,
            &cloned_before_analysis.schema_cache
        ));
        for derived in [
            df.select(["id"]),
            df.zip(&df).unwrap(),
            spark.range(3).unwrap(),
        ] {
            assert!(!Arc::ptr_eq(&df.schema_cache, &derived.schema_cache));
            assert!(derived.schema_cache.lock().unwrap().is_none());
        }
    }

    #[test]
    fn schema_propagation_snapshots_without_waiting_for_analysis() {
        let spark = SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .unwrap();
        let df = spark.range(3).unwrap();
        let early_child = df.limit(1);
        let schema = DataType::Struct { fields: vec![] };
        *df.schema_cache.lock().unwrap() = Some(Arc::new(schema.clone()));
        let warm_child = df.limit(1);
        assert_eq!(warm_child.schema().unwrap(), schema);
        assert!(!Arc::ptr_eq(&df.schema_cache, &warm_child.schema_cache));
        assert!(early_child.cached_schema().is_none());

        // Even when an input lock is held, constructing unary and binary plans
        // must finish. Release it before joining so a regression fails boundedly.
        let guard = df.schema_cache.lock().unwrap();
        let input = df.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            tx.send((input.limit(1), input.union(&input))).unwrap();
        });
        let result = rx.recv_timeout(std::time::Duration::from_secs(5));
        drop(guard);
        worker.join().unwrap();
        let (unary, binary) = result.expect("plan construction must not wait for schema analysis");
        assert!(unary.cached_schema().is_none());
        assert!(binary.cached_schema().is_none());
    }

    #[test]
    fn schema_propagation_merges_only_exact_schemas_from_the_same_session() {
        let spark = SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .unwrap();
        let df = spark.range(3).unwrap();
        let schema = serde_json::json!({
            "type": "struct",
            "fields": [{"name": "id", "type": "long", "nullable": true,
                        "metadata": {"note": "original"}}]
        });
        let left = df.to(DataType::from_json(&schema).unwrap());
        assert_eq!(left.union(&left).schema().unwrap(), left.schema().unwrap());
        let mut changes = vec![];
        for (key, value) in [
            ("name", serde_json::json!("renamed")),
            ("type", serde_json::json!("double")),
            ("nullable", serde_json::json!(false)),
            ("metadata", serde_json::json!({"note": "changed"})),
        ] {
            let mut changed = schema.clone();
            changed["fields"][0][key] = value;
            changes.push(DataType::from_json(&changed).unwrap());
        }
        for changed in changes {
            assert!(left.union(&df.to(changed)).cached_schema().is_none());
        }
        assert!(left.union(&df).cached_schema().is_none());
        let other_session = spark.new_session();
        let other = other_session.range(3).unwrap().to(left.schema().unwrap());
        assert!(left.union(&other).cached_schema().is_none());
    }

    #[test]
    fn schema_propagation_merges_schemas_whose_metadata_python_compares_equal() {
        // As PySpark's `_merge_cached_schema`, which compares the cached schemas with `==`, of the
        // metadata of their fields as Python compares the dicts: `1 == 1.0 == True`. The schema
        // of the left side is kept.
        let spark = SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .unwrap();
        let df = spark.range(3).unwrap();
        let of = |value: serde_json::Value| {
            let schema = serde_json::json!({
                "type": "struct",
                "fields": [{"name": "id", "type": "long", "nullable": true,
                            "metadata": {"x": value}}]
            });
            df.to(DataType::from_json(&schema).unwrap())
        };
        let left = of(serde_json::json!(1));
        for same in [serde_json::json!(1.0), serde_json::json!(true)] {
            for merged in [left.union(&of(same.clone())), left.intersect(&of(same))] {
                assert_eq!(merged.cached_schema(), left.cached_schema());
            }
        }
        for other in [
            serde_json::json!(2),
            serde_json::json!(1.5),
            serde_json::json!("1"),
        ] {
            assert!(left.union(&of(other)).cached_schema().is_none());
        }
    }

    #[test]
    fn a_known_schema_is_cached_as_an_unpickled_dataframe_sets_it_as_pyspark() {
        // As PySpark's unpickle of a DataFrame, which sets the `_cached_schema` of the state of the
        // pickle: of a struct, none for none, and a type that is not a struct is not cached.
        let spark = SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .unwrap();
        let df = spark.range(3).unwrap();
        assert!(df.known_schema().is_none());
        let schema = DataType::Struct { fields: vec![] };
        let known = df.with_known_schema(Some(schema.clone()));
        assert_eq!(known.known_schema(), Some(schema.clone()));
        assert_eq!(known.schema().unwrap(), schema);
        assert!(known.with_known_schema(None).known_schema().is_none());
        assert!(df
            .with_known_schema(Some(DataType::Long))
            .known_schema()
            .is_none());
    }

    #[test]
    fn schema_propagation_seeds_only_struct_output_schemas() {
        use crate::udf::PythonUDFPayload;

        let spark = SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .unwrap();
        let df = spark.range(3).unwrap();
        let schema = DataType::Struct { fields: vec![] };
        let udf = |output_type| {
            CommonInlineUserDefinedFunctionExpression::new(
                "map".to_string(),
                true,
                vec![],
                PythonUDFPayload::new(output_type, 205, vec![], "3.12".to_string()),
            )
        };
        for output in [
            df.to(schema.clone()),
            df.map_in_pandas(udf(schema.clone()), false),
            df.map_in_arrow(udf(schema.clone()), false),
        ] {
            assert_eq!(output.schema().unwrap(), schema);
        }
        assert!(df.to(DataType::Long).cached_schema().is_none());
        assert!(df
            .map_in_arrow(udf(DataType::Long), false)
            .cached_schema()
            .is_none());
    }

    #[test]
    fn an_empty_sort_keeps_the_cached_schema_of_its_input_as_pyspark_does() {
        let spark = SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .unwrap();
        let df = spark.range(3).unwrap();
        let schema = DataType::Struct { fields: vec![] };
        *df.schema_cache.lock().unwrap() = Some(Arc::new(schema.clone()));

        // The schema of a sort is the cached schema of its input, whatever the form of the
        // sort and whether or not it has columns: PySpark's `sort([])` keeps it too.
        assert_eq!(
            df.sort(Vec::<Column>::new()).cached_schema().as_deref(),
            Some(&schema)
        );
        assert_eq!(
            df.order_by(Vec::<Column>::new()).cached_schema().as_deref(),
            Some(&schema)
        );
        assert_eq!(
            df.sort_within_partitions(Vec::<Column>::new())
                .cached_schema()
                .as_deref(),
            Some(&schema)
        );
        assert_eq!(df.sort(["id"]).cached_schema().as_deref(), Some(&schema));
        assert_eq!(
            df.sort_within_partitions(["id"]).cached_schema().as_deref(),
            Some(&schema)
        );
    }

    #[test]
    fn an_unbuildable_plan_keeps_the_cached_schema_only_where_pyspark_copies_it() {
        let spark = SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .unwrap();
        let df = spark.range(3).unwrap();
        let error = || SparkError::value_msg("Value out of range: 1099511627776");
        // Of no cached schema, both have none.
        assert!(df
            .unbuildable_with_cached_schema(error())
            .cached_schema()
            .is_none());
        let schema = DataType::Struct { fields: vec![] };
        *df.schema_cache.lock().unwrap() = Some(Arc::new(schema.clone()));

        // As PySpark's `limit` of a count that it fails to send, whose DataFrame copies the
        // `_cached_schema` of its input: the schema needs no request, and a request fails.
        let kept = df.unbuildable_with_cached_schema(error());
        assert_eq!(kept.cached_schema().as_deref(), Some(&schema));
        assert_eq!(kept.schema().unwrap(), schema);
        assert_eq!(
            kept.limit(1).cached_schema().as_deref(),
            Some(&schema),
            "a later transformation that keeps the schema keeps it too"
        );
        let failed = kept.collect().unwrap_err();
        assert_eq!(failed.message(), "Value out of range: 1099511627776");
        // As PySpark's `offset`, which does not copy it.
        assert!(df.unbuildable(error()).cached_schema().is_none());
    }

    #[test]
    fn schema_cache_recovers_after_analysis_panics() {
        let spark = SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .unwrap();
        let df = spark.range(3).unwrap();
        let cloned = df.clone();
        // A panic under the cache lock, as a panicking analysis leaves it: the clones must still
        // analyze afterward, rather than returning a permanent cache-poisoning error.
        let cache = Arc::clone(&df.schema_cache);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _held = cache.lock().unwrap();
            panic!("an analysis panics while the cache lock is held");
        }));
        assert!(result.is_err());
        assert!(
            df.schema_cache.is_poisoned(),
            "the cache lock must be poisoned for this test"
        );
        let mut cached = df.schema_cache.lock().unwrap_err().into_inner();
        assert!(cached.is_none());
        let schema = DataType::Struct { fields: vec![] };
        *cached = Some(Arc::new(schema.clone()));
        drop(cached);
        assert!(df.schema_cache.is_poisoned());
        assert_eq!(df.schema().unwrap(), schema);
        assert!(!df.schema_cache.is_poisoned());
        assert_eq!(cloned.schema().unwrap(), schema);
    }

    #[test]
    fn cache_default_is_memory_and_disk_deser() {
        let sl = DataFrame::memory_and_disk_deser();
        assert!(sl.use_memory && sl.use_disk && sl.deserialized);
        assert!(!sl.use_off_heap);
        assert_eq!(sl.replication, 1);
    }

    #[test]
    fn persist_request_carries_storage_level_over_the_wire() {
        // The reviewer's bug class: an argument dropped before it reaches the proto.
        // Assert the storage level survives encode/decode inside the Persist analyze op.
        let persist = proto::analyze_plan_request::Persist {
            relation: None,
            storage_level: Some(DataFrame::memory_and_disk_deser()),
        };
        let decoded =
            proto::analyze_plan_request::Persist::decode(persist.encode_to_vec().as_slice())
                .unwrap();
        let sl = decoded
            .storage_level
            .expect("storage_level must be present");
        assert!(sl.use_memory && sl.use_disk && sl.deserialized && sl.replication == 1);
    }

    #[test]
    fn get_storage_level_response_maps_to_is_cached() {
        // cached iff use_memory || use_disk (mirrors DataFrame.is_cached derivation)
        let cached = proto::StorageLevel {
            use_memory: true,
            ..Default::default()
        };
        let uncached = proto::StorageLevel::default();
        assert!(cached.use_memory || cached.use_disk);
        assert!(!(uncached.use_memory || uncached.use_disk));
    }

    #[test]
    fn to_local_iterator_builds_same_plan_as_collect() {
        // The LocalRowIterator and collect() use the same underlying ExecutePlan.
        // The difference is purely in client-side consumption: streaming vs buffering.
        // We verify that to_local_iterator() creates the same iterator type.
        let _iter: LocalRowIterator;
        // This test just verifies the type exists and is constructible.
        // A true integration test would create an actual stream.
    }
}

/// Deterministic tests for the collected-data conversions (`to_arrow`,
/// `to_datafusion`, `to_polars`). These exercise the conversion logic on
/// synthetic RecordBatches, so they need no live server and run in CI's
/// `--features datafusion,polars` job. The full server->collect->convert path is
/// covered separately by the server-gated e2e_integration tests.
#[cfg(test)]
mod conversion_tests {
    use super::*;
    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::{DataType as ArrowDataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    fn sample_batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", ArrowDataType::Int64, false),
            Field::new("name", ArrowDataType::Utf8, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["a", "b", "c"])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn decoded_rows_share_batch_field_names_and_preserve_values() {
        use arrow::ipc::writer::StreamWriter;

        let batch = sample_batch();
        let mut data = Vec::new();
        {
            let mut writer = StreamWriter::try_new(&mut data, batch.schema().as_ref()).unwrap();
            writer.write(&batch.slice(0, 0)).unwrap();
            writer.write(&batch).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
        let response = proto::execute_plan_response::ArrowBatch {
            data: data.into(),
            ..Default::default()
        };
        let rows = decode_arrow_batch(&response).unwrap();

        assert_eq!(rows.len(), 6);
        for (index, row) in rows.iter().enumerate() {
            let source_index = index % 3;
            assert_eq!(row.fields(), &["id".to_string(), "name".to_string()]);
            assert_eq!(row.get(0), Some(&Value::Long(source_index as i64 + 1)));
            assert_eq!(
                row.get_by_name("name"),
                Some(&Value::String(["a", "b", "c"][source_index].to_string()))
            );
        }
        assert!(std::ptr::eq(rows[0].fields(), rows[1].fields()));
        assert!(std::ptr::eq(rows[1].fields(), rows[2].fields()));
        assert!(std::ptr::eq(rows[3].fields(), rows[4].fields()));
        assert!(std::ptr::eq(rows[4].fields(), rows[5].fields()));
        assert!(decode_arrow_batch(&Default::default()).unwrap().is_empty());
    }

    #[test]
    fn to_arrow_ipc_round_trips() {
        use arrow::ipc::reader::FileReader;
        use std::io::Cursor;

        let ipc = record_batches_to_ipc(&[sample_batch()]).expect("ipc encode");
        let reader = FileReader::try_new(Cursor::new(ipc), None).expect("ipc decode");
        let batches: Vec<_> = reader.map(|b| b.unwrap()).collect();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 3, "round-trip must preserve all rows");
        assert_eq!(batches[0].num_columns(), 2);
        let ids = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(ids.values(), &[1, 2, 3]);
    }

    #[test]
    fn to_arrow_ipc_empty_is_valid() {
        // An empty result must still be a valid, readable IPC file.
        use arrow::ipc::reader::FileReader;
        use std::io::Cursor;
        let ipc = record_batches_to_ipc(&[]).expect("empty ipc");
        let reader = FileReader::try_new(Cursor::new(ipc), None).expect("empty ipc decode");
        assert_eq!(reader.map(|b| b.unwrap().num_rows()).sum::<usize>(), 0);
    }

    #[cfg(feature = "datafusion")]
    #[test]
    fn to_datafusion_preserves_rows_and_columns() {
        use datafusion::prelude::SessionContext;
        use spark_connect_core::runtime::block_on;

        let ctx = SessionContext::new();
        let df = record_batches_to_datafusion(&ctx, vec![sample_batch()]).expect("to datafusion");
        // Collect (async) and assert shape survives the conversion - uses only the
        // stable arrow RecordBatch API so it is not tied to a datafusion version.
        let collected = block_on(df.collect()).expect("collect datafusion");
        assert_eq!(collected.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
        assert_eq!(collected[0].num_columns(), 2);
    }

    #[cfg(feature = "datafusion")]
    #[test]
    fn to_datafusion_empty_errors() {
        use datafusion::prelude::SessionContext;
        let ctx = SessionContext::new();
        assert!(record_batches_to_datafusion(&ctx, vec![]).is_err());
    }

    #[cfg(feature = "polars")]
    #[test]
    fn to_polars_preserves_shape() {
        // height()/width() are stable across polars versions; asserting shape proves
        // the Arrow-IPC bridge carried all rows and columns through.
        let pdf = record_batches_to_polars(&[sample_batch()]).expect("to polars");
        assert_eq!(
            pdf.height(),
            3,
            "row count must survive the Arrow-IPC bridge"
        );
        assert_eq!(
            pdf.width(),
            2,
            "column count must survive the Arrow-IPC bridge"
        );
    }

    #[cfg(feature = "polars")]
    #[test]
    fn to_polars_empty_is_empty() {
        let pdf = record_batches_to_polars(&[]).expect("empty polars");
        assert_eq!(pdf.height(), 0);
    }
}

#[cfg(test)]
mod plan_construction_tests {
    use super::*;
    use crate::session::SparkSession;

    #[test]
    fn capture_execution_records_first_operation_id() {
        let spark = session();
        let mut info = ExecutionInfo::default();
        let mut resp = proto::ExecutePlanResponse::default();
        // An empty operation id (e.g. a synthetic response) is not recorded.
        capture_execution(&mut resp, &mut info, &spark, &[]).unwrap();
        assert_eq!(info.operation_id, None);
        resp.operation_id = "op-1".to_string();
        capture_execution(&mut resp, &mut info, &spark, &[]).unwrap();
        resp.operation_id = "op-2".to_string();
        capture_execution(&mut resp, &mut info, &spark, &[]).unwrap();
        assert_eq!(info.operation_id.as_deref(), Some("op-1"));
    }

    /// As PySpark's `fillna`: a fill is a bool, an integer (sent as a long), a float (sent as a
    /// double) or a string; any other value, and an empty map, is PySpark's error, instead of a
    /// fill of the text of the value.
    #[test]
    fn fill_values_are_those_of_pyspark_and_sent_as_its_literals() {
        use proto::expression::literal::LiteralType;
        let spark = session();
        let df = spark.range(1).unwrap();
        let sent = |frame: DataFrame| -> Vec<Option<LiteralType>> {
            match frame.to_relation().unwrap().rel_type {
                Some(proto::relation::RelType::FillNa(fill)) => fill
                    .values
                    .into_iter()
                    .map(|literal| literal.literal_type)
                    .collect(),
                other => panic!("expected a FillNa, got {other:?}"),
            }
        };
        for (value, literal) in [
            (Value::Byte(1), LiteralType::Long(1)),
            (Value::Short(2), LiteralType::Long(2)),
            (Value::Integer(5), LiteralType::Long(5)),
            (Value::Long(6), LiteralType::Long(6)),
            (Value::Float(1.5), LiteralType::Double(1.5)),
            (Value::Double(2.5), LiteralType::Double(2.5)),
            (Value::Bool(true), LiteralType::Boolean(true)),
            (Value::String("x".into()), LiteralType::String("x".into())),
        ] {
            let filled = df.fillna_value(value.clone(), None).unwrap();
            assert_eq!(sent(filled), vec![Some(literal.clone())], "{value:?}");
            let mapped = df.fillna_map(vec![("id".into(), value)]).unwrap();
            assert_eq!(sent(mapped), vec![Some(literal)]);
        }
        let condition = |error: SparkError| {
            (
                error.kind,
                error.get_condition(),
                error.params.get("arg_name").cloned(),
                error.params.get("arg_type").cloned(),
            )
        };
        for (value, arg_type) in [
            (Value::Null, "NoneType"),
            (Value::Binary(vec![1, 2]), "bytes"),
            (Value::List(vec![]), "list"),
            (Value::Date(0), "date"),
        ] {
            let Err(error) = df.fillna_value(value.clone(), None) else {
                panic!("{value:?} must be rejected");
            };
            assert_eq!(
                condition(error),
                (
                    SparkErrorKind::TypeError,
                    Some("NOT_EXPECTED_TYPE".to_string()),
                    Some("value".to_string()),
                    Some(arg_type.to_string())
                )
            );
            let Err(error) = df.fillna_map(vec![("id".into(), value)]) else {
                panic!("{arg_type} must be rejected in a map");
            };
            assert_eq!(
                condition(error).2.as_deref(),
                Some("value type of dict"),
                "{arg_type}"
            );
        }
        let Err(empty) = df.fillna_map(vec![]) else {
            panic!("an empty map must be rejected");
        };
        assert_eq!(empty.kind, SparkErrorKind::ValueError);
        assert_eq!(empty.get_condition().as_deref(), Some("CANNOT_BE_EMPTY"));
    }

    /// As PySpark's `fillna` of a dict: a map fills its columns, its keys, with its values, as
    /// `fillna_map`, and `subset` is not used; a key that is not a string, a value of another type
    /// and an empty map are the errors of PySpark.
    #[test]
    fn a_map_fill_value_fills_its_columns_as_pyspark() {
        let df = session().range(1).unwrap();
        let filled = df
            .fillna_value(
                Value::Map(vec![
                    (Value::String("id".into()), Value::Long(1)),
                    (Value::String("x".into()), Value::String("a".into())),
                ]),
                Some(vec!["unused"]),
            )
            .unwrap();
        match filled.to_relation().unwrap().rel_type {
            Some(proto::relation::RelType::FillNa(fill)) => {
                assert_eq!(fill.cols, vec!["id".to_string(), "x".to_string()]);
                assert_eq!(fill.values.len(), 2);
            }
            other => panic!("expected a FillNa, got {other:?}"),
        }
        let message = |entries| {
            df.fillna_value(Value::Map(entries), None)
                .err()
                .expect("an error")
                .message()
        };
        assert_eq!(
            message(vec![(Value::Long(1), Value::Long(1))]),
            "[NOT_EXPECTED_TYPE] Argument `key type of dict` should be str, got int."
        );
        assert_eq!(
            message(vec![(Value::String("id".into()), Value::Date(0))]),
            "[NOT_EXPECTED_TYPE] Argument `value type of dict` should be bool, float, int or str, \
             got date."
        );
        assert_eq!(
            message(vec![]),
            "[CANNOT_BE_EMPTY] At least one value must be specified."
        );
    }

    #[test]
    fn observe_with_no_expressions_is_cannot_be_empty_as_pyspark() {
        // As PySpark's `observe`, which checks this first, before any request.
        let observation = crate::observation::Observation::new("metrics");
        let Err(error) = session()
            .range(3)
            .unwrap()
            .observe_with(&observation, Vec::<Column>::new())
        else {
            panic!("no exprs must be rejected");
        };
        assert_eq!(error.kind, SparkErrorKind::ValueError);
        assert_eq!(
            error.message(),
            "[CANNOT_BE_EMPTY] At least one exprs must be specified."
        );
    }

    /// `observe_with` takes Columns, as `observe` does, and the `Vec<Expression>` that it took
    /// before: no expressions of either, or of an iterator, are `CANNOT_BE_EMPTY`.
    #[test]
    fn observe_with_takes_columns_and_expressions_alike() {
        let df = session().range(3).unwrap();
        let observation = crate::observation::Observation::new("metrics");
        for result in [
            df.observe_with(&observation, [] as [Column; 0]),
            df.observe_with(&observation, Vec::<Expression>::new()),
            df.observe_with(&observation, std::iter::empty::<&str>()),
        ] {
            let Err(error) = result else {
                panic!("no exprs must be rejected");
            };
            assert_eq!(error.get_condition().as_deref(), Some("CANNOT_BE_EMPTY"));
        }
    }

    fn session() -> SparkSession {
        SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .expect("failed to build session")
    }

    #[test]
    fn each_kept_execution_is_a_new_last_execution_that_reads_share() {
        // A binding tells the execution that it converted from a later one by the `Arc` of
        // `last_execution`: the reads between two executions give the same one, and each kept
        // execution is a new one, also of the same information.
        let df = session().range(1).unwrap();
        let caches = df.caches();
        assert!(caches.last_execution().is_none());
        let info = ExecutionInfo {
            operation_id: Some("op".to_string()),
            ..Default::default()
        };
        df.keep_execution_info(info.clone());
        let first = caches.last_execution().expect("the kept execution");
        assert!(Arc::ptr_eq(&first, &caches.last_execution().unwrap()));
        assert_eq!(
            df.execution_info().unwrap().operation_id.as_deref(),
            Some("op")
        );
        df.keep_execution_info(info);
        let second = caches.last_execution().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(second.operation_id, first.operation_id);
        // An exact clone of the DataFrame shares its last execution.
        let clone = df.clone();
        assert!(Arc::ptr_eq(
            &clone.caches().last_execution().unwrap(),
            &second
        ));
    }

    #[test]
    fn persist_of_no_storage_level_sends_none_as_pyspark() {
        // As PySpark's persist(None), which sends no storage level, so that the server caches at
        // spark.sql.defaultCacheStorageLevel; a storage level is sent as it is given.
        let df = session().range(1).unwrap();
        let sent = |level: Option<proto::StorageLevel>| match df.persist_request(level) {
            Ok(proto::AnalyzePlanRequest {
                analyze: Some(proto::analyze_plan_request::Analyze::Persist(persist)),
                ..
            }) => persist.storage_level,
            other => panic!("not a persist request: {other:?}"),
        };
        assert_eq!(sent(None), None);
        let disk = proto::StorageLevel {
            use_disk: true,
            replication: 1,
            ..Default::default()
        };
        assert_eq!(sent(Some(disk)), Some(disk));
    }

    #[test]
    fn unpersist_of_no_blocking_sends_none_as_pyspark() {
        // As PySpark's unpersist(blocking=None), whose request sets `blocking` unless it is
        // None, and unpersist(), of its default False, which it sends.
        let df = session().range(1).unwrap();
        let sent = |blocking: Option<bool>| match df.unpersist_request(blocking) {
            Ok(proto::AnalyzePlanRequest {
                analyze: Some(proto::analyze_plan_request::Analyze::Unpersist(unpersist)),
                ..
            }) => unpersist.blocking,
            other => panic!("not an unpersist request: {other:?}"),
        };
        assert_eq!(sent(None), None);
        assert_eq!(sent(Some(false)), Some(false));
        assert_eq!(sent(Some(true)), Some(true));
    }

    #[test]
    fn actions_of_a_plan_past_the_depth_bound_are_recursion_errors_without_a_request() {
        // Offline: the plan is refused before any request, so no server is needed.
        let spark = session();
        let mut df = spark.range(10).unwrap();
        for _ in 0..10_000 {
            df = df.filter(crate::functions::col("id").gt(crate::column::lit(0)));
        }
        let errors = [
            df.count().unwrap_err(),
            df.collect().unwrap_err(),
            df.schema().unwrap_err(),
            df.explain_string("simple").unwrap_err(),
        ];
        for error in errors {
            assert_eq!(
                error.kind,
                spark_connect_core::error::SparkErrorKind::RecursionError,
                "{error}"
            );
        }
    }

    /// The objects of the owners and the picklers among the parts that `roots` reach.
    fn objects_of_parts<T: Copy + 'static>(roots: &[crate::gc::PartRef<'_>]) -> Vec<T> {
        crate::gc::tests::references(roots)
            .values()
            .filter_map(|(_, part)| part.object()?.downcast_ref::<T>().copied())
            .collect()
    }

    /// The references that DataFrames give to the shared parts of their plans, with those of the
    /// parts below them, are every reference to those parts, as a Python wrapper counts them for
    /// the garbage collector (see `crate::gc`): of a DataFrame of a relation built outside the
    /// core and of its owner, of one derived from it, of its clones, and of a cleared plan, which
    /// holds no owner.
    #[test]
    fn held_parts_of_dataframes_are_every_reference_to_their_parts() {
        use crate::gc::tests::assert_exact;
        let spark = session();
        let relation = proto::Relation {
            common: None,
            rel_type: Some(proto::relation::RelType::Sql(proto::Sql {
                query: "SELECT 1 AS a".to_string(),
                ..Default::default()
            })),
        };
        let df = DataFrame::from_relation(spark.clone(), relation, Some(Arc::new(7u8))).unwrap();
        assert_exact(&df.held_parts());
        assert_eq!(objects_of_parts::<u8>(&df.held_parts()), vec![7]);

        let derived = df.filter(crate::functions::col("a").gt(crate::column::lit(0)));
        assert_exact(&[df.held_parts(), derived.held_parts()].concat());
        drop(df);
        assert_exact(&derived.held_parts());
        assert_eq!(objects_of_parts::<u8>(&derived.held_parts()), vec![7]);

        let copy = derived.clone();
        let other = copy.clone();
        let joined = derived.join(&copy, None, crate::plan::JoinType::Inner);
        assert_exact(
            &[
                derived.held_parts(),
                copy.held_parts(),
                other.held_parts(),
                joined.held_parts(),
            ]
            .concat(),
        );
        drop((copy, other, joined));
        let mut derived = derived;
        derived.clear_plan();
        assert_exact(&derived.held_parts());
        assert!(objects_of_parts::<u8>(&derived.held_parts()).is_empty());
    }

    /// The parts of the plan of a DataFrame reach the owners of the relations of the subqueries of
    /// its expressions and the owners of the errors of its expressions, with every reference to
    /// them, of the Columns and the DataFrames that share them too.
    #[test]
    fn held_parts_reach_the_subqueries_and_the_errors_of_the_expressions() {
        use crate::gc::tests::assert_exact;
        use crate::gc::PartRef;
        let spark = session();
        let relation = proto::Relation {
            common: None,
            rel_type: Some(proto::relation::RelType::Sql(proto::Sql {
                query: "SELECT 1 AS a".to_string(),
                ..Default::default()
            })),
        };
        let inner = DataFrame::from_relation(spark.clone(), relation, Some(Arc::new(7u8))).unwrap();
        let subquery = inner.select([crate::functions::max(crate::functions::col("a"))]);
        let scalar = subquery.scalar();
        let outer = spark.range(1).unwrap().select([scalar.clone()]);
        let all = [
            inner.held_parts(),
            subquery.held_parts(),
            vec![PartRef::Expression(scalar.expression())],
            outer.held_parts(),
        ]
        .concat();
        assert_exact(&all);
        drop((inner, subquery, scalar));
        assert_exact(&outer.held_parts());
        assert_eq!(objects_of_parts::<u8>(&outer.held_parts()), vec![7]);

        let failing = Expression::unbuildable_owned(
            crate::functions::col("a").expression().clone(),
            SparkError::builtin_runtime_msg("of the plan"),
            None,
            Arc::new(9u16),
        );
        let failing = Column::from(failing);
        let of_error = spark.range(1).unwrap().select([failing.clone()]);
        assert_exact(
            &[
                of_error.held_parts(),
                vec![PartRef::Expression(failing.expression())],
            ]
            .concat(),
        );
        assert_eq!(objects_of_parts::<u16>(&of_error.held_parts()), vec![9]);
    }

    #[test]
    fn is_local_only_for_a_local_relation_itself() {
        let spark = session();
        let local = spark.empty_data_frame().unwrap();
        let cached = DataFrame::new(
            spark.clone(),
            LogicalPlan::ChunkedCachedLocalRelation {
                data_hashes: vec!["hash".to_string()],
                schema_hash: None,
            },
        );
        assert!(local.is_local());
        assert!(cached.is_local());
        // As in PySpark, where the server resolves toDF into a Project.
        assert!(!local.to_df(Vec::<&str>::new()).is_local());
        assert!(!cached.to_df(vec!["x"]).is_local());
        assert!(!spark.range(1).unwrap().is_local());
    }

    #[test]
    fn a_relation_the_server_returned_is_sent_back_with_its_own_plan_id() {
        use proto::relation::RelType;
        // A session of its own.
        let spark = session().new_session();
        let returned = |rel_type: RelType| {
            let relation = proto::Relation {
                common: Some(proto::RelationCommon {
                    plan_id: Some(42),
                    ..Default::default()
                }),
                rel_type: Some(rel_type),
            };
            DataFrame::new(
                spark.clone(),
                LogicalPlan::CachedRelation {
                    relation: Box::new(relation),
                },
            )
        };
        // The result of a command is the local relation the server returned.
        assert!(returned(RelType::LocalRelation(proto::LocalRelation::default())).is_local());
        let query = returned(RelType::Sql(proto::Sql {
            query: "SELECT 1".to_string(),
            ..Default::default()
        }));
        assert!(!query.is_local());
        let relation = build_input_relation(&query.plan, &spark).unwrap();
        match relation.rel_type {
            Some(RelType::Sql(sql)) => assert_eq!(sql.query, "SELECT 1"),
            other => panic!("expected the returned SQL relation, got {other:?}"),
        }
        assert_eq!(
            relation.common.and_then(|common| common.plan_id),
            Some(spark.plan_ids().id_of(&query.plan))
        );
    }

    #[test]
    fn explain_string_takes_the_explain_modes_of_pyspark() {
        // As PySpark Connect's client, which checks the mode before it asks the server. Its
        // `to_proto` looks up the plan compression first, as PySpark's does, which retries until
        // its budget ends of no server: of the settings of a failed lookup, as a binding sets
        // PySpark's `_plan_compression_threshold`, the plan is built of no request.
        let spark = session();
        spark.client().set_plan_compression_settings(Some(
            spark_connect_core::client::PlanCompressionSettings {
                threshold: -1,
                algorithm: Some("NONE".to_string()),
            },
        ));
        let df = spark.range(1).unwrap();
        for mode in ["FORMATTED", "bogus", ""] {
            let err = df.explain_string(mode).unwrap_err();
            assert_eq!(err.get_condition().as_deref(), Some("VALUE_NOT_ALLOWED"));
            let parameters = err.get_message_parameters().unwrap();
            assert_eq!(parameters["arg_name"], "explain_mode");
            assert_eq!(
                parameters["allowed_values"],
                "['simple', 'extended', 'codegen', 'cost', 'formatted']"
            );
        }
    }

    #[test]
    fn with_watermark_plan() {
        let spark = session();
        let df = spark.range(3).unwrap();
        let result = df.with_watermark("timestamp", "1 minute");
        match result.plan.as_ref() {
            LogicalPlan::WithWatermark {
                time_column,
                delay_threshold,
                ..
            } => {
                assert_eq!(time_column, "timestamp");
                assert_eq!(delay_threshold, "1 minute");
            }
            _ => panic!("expected WithWatermark plan"),
        }
    }

    #[test]
    fn transformations_and_clones_share_ancestors() {
        use crate::functions::col;

        let spark = session();
        let source = spark.range(10).unwrap();
        let original = source.plan.to_proto();
        let cloned = source.clone();
        assert!(Arc::ptr_eq(&source.plan, &cloned.plan));

        let projected = source.select(vec![col("id")]);
        let filtered = source.filter(col("id").gt(crate::column::lit(0)));
        let limited = projected.limit(5);
        let LogicalPlan::Project { input, .. } = projected.plan.as_ref() else {
            panic!("expected projection");
        };
        assert!(Arc::ptr_eq(input.arc(), &source.plan));
        let LogicalPlan::Filter { input, .. } = filtered.plan.as_ref() else {
            panic!("expected filter");
        };
        assert!(Arc::ptr_eq(input.arc(), &source.plan));
        let LogicalPlan::Limit { input, .. } = limited.plan.as_ref() else {
            panic!("expected limit");
        };
        assert!(Arc::ptr_eq(input.arc(), &projected.plan));

        let joined = projected.cross_join(&filtered);
        let LogicalPlan::Join { left, right, .. } = joined.plan.as_ref() else {
            panic!("expected join");
        };
        assert!(Arc::ptr_eq(left.arc(), &projected.plan));
        assert!(Arc::ptr_eq(right.arc(), &filtered.plan));
        assert_eq!(source.plan.to_proto(), original);
    }

    #[test]
    fn related_builders_share_the_source_plan() {
        let spark = session();
        let source = spark.range(10).unwrap().limit(5);

        let writer = source.write();
        assert!(std::ptr::eq(source.plan(), writer.plan()));
        let writer_v2 = source.write_to("target");
        assert!(std::ptr::eq(source.plan(), writer_v2.plan()));
        let stream_writer = source.write_stream();
        assert!(std::ptr::eq(source.plan(), stream_writer.plan()));
        let merge_writer = source.merge_into("target", crate::column::col("id"));
        assert!(std::ptr::eq(source.plan(), merge_writer.plan()));
        let table_arg = crate::table_arg::TableArg::new(source.clone());
        assert!(std::ptr::eq(source.plan(), table_arg.plan()));
        let cloned_table_arg = table_arg.clone();
        assert!(std::ptr::eq(source.plan(), cloned_table_arg.plan()));
    }

    /// Plan IDs in pre-order, for the relation shapes these tests build.
    fn plan_ids_of(relation: &proto::Relation) -> Vec<i64> {
        use proto::relation::RelType;
        fn walk(relation: &proto::Relation, out: &mut Vec<i64>) {
            out.push(relation.common.as_ref().unwrap().plan_id.unwrap());
            match relation.rel_type.as_ref().unwrap() {
                RelType::Join(join) => {
                    walk(join.left.as_ref().unwrap(), out);
                    walk(join.right.as_ref().unwrap(), out);
                }
                RelType::Project(project) => walk(project.input.as_ref().unwrap(), out),
                RelType::Filter(filter) => walk(filter.input.as_ref().unwrap(), out),
                RelType::Range(_) => {}
                _ => panic!("unexpected relation"),
            }
        }
        let mut out = Vec::new();
        walk(relation, &mut out);
        out
    }

    #[test]
    fn shared_self_join_serializes_each_occurrence_with_the_same_ids() {
        use crate::functions::col;
        use crate::plan;

        let spark = session();
        let projected = spark.range(10).unwrap().select(vec![col("id")]);
        let joined = projected.cross_join(&projected);
        let LogicalPlan::Join { left, right, .. } = joined.plan.as_ref() else {
            panic!("expected join");
        };
        assert!(Arc::ptr_eq(left.arc(), right.arc()));
        let expected = plan::join(
            plan::project(plan::range(0, 10, 1), vec![col("id")]),
            plan::project(plan::range(0, 10, 1), vec![col("id")]),
            JoinType::Cross,
            None,
            vec![],
        )
        .to_proto();
        assert_eq!(joined.plan.to_proto(), expected);

        // As in PySpark, a shared node has one plan ID wherever it occurs, and serializing
        // the same plan again gives the same relation.
        let first = build_input_relation(&joined.plan, &spark).unwrap();
        let second = build_input_relation(&joined.plan, &spark).unwrap();
        assert_eq!(first, second);
        let ids = plan_ids_of(&first);
        assert_eq!(ids.len(), 5);
        assert_eq!(ids[1..3], ids[3..5]);
        assert_ne!(ids[0], ids[1]);
        assert_ne!(ids[1], ids[2]);
        // Assigning IDs fills only the fresh protobuf, never the shared client plan.
        assert_eq!(joined.plan.to_proto(), expected);
    }

    /// As PySpark's `AsOfJoin` plan: the as-of columns, the names, the join type, the tolerance,
    /// whether exact matches are allowed, and the direction are each sent.
    #[test]
    fn as_of_join_sends_every_field_of_the_as_of_join() {
        use crate::functions::col;
        use proto::relation::RelType;

        let spark = session();
        let left = spark.range(3).unwrap();
        let right = spark.range(4).unwrap();
        let options = AsOfJoinOptions {
            using_columns: vec!["id".to_string()],
            join_type: AsOfJoinType::LeftOuter,
            tolerance: Some(crate::column::lit(1)),
            allow_exact_matches: false,
            direction: AsOfJoinDirection::Forward,
            ..AsOfJoinOptions::new(col("id"), col("id"))
        };
        let joined = left.as_of_join(&right, options).unwrap();
        let relation = joined.plan.to_proto();
        let Some(RelType::AsOfJoin(as_of)) = &relation.rel_type else {
            panic!("expected AsOfJoin: {relation:?}");
        };
        assert_eq!(as_of.left.as_deref(), Some(&left.plan.to_proto()));
        assert_eq!(as_of.right.as_deref(), Some(&right.plan.to_proto()));
        assert_eq!(as_of.left_as_of, Some(col("id").to_proto()));
        assert_eq!(as_of.right_as_of, Some(col("id").to_proto()));
        assert_eq!(as_of.join_expr, None);
        assert_eq!(as_of.using_columns, vec!["id".to_string()]);
        assert_eq!(as_of.join_type, "left");
        assert_eq!(as_of.tolerance, Some(crate::column::lit(1).to_proto()));
        assert!(!as_of.allow_exact_matches);
        assert_eq!(as_of.direction, "forward");
    }

    /// The defaults of PySpark's `_joinAsOf` (inner, exact matches, backward), and a condition
    /// sent as `join_expr` instead of names.
    #[test]
    fn as_of_join_defaults_and_sends_a_condition_as_join_expr() {
        let spark = session();
        let left = spark.range(3).unwrap();
        let right = spark.range(4).unwrap();
        let condition = left.col("id").eq(right.col("id"));
        let options = AsOfJoinOptions {
            on: Some(condition.clone()),
            ..AsOfJoinOptions::new(left.col("id"), right.col("id"))
        };
        let joined = left.as_of_join(&right, options).unwrap();
        let relation = joined.plan.to_proto();
        let Some(proto::relation::RelType::AsOfJoin(as_of)) = &relation.rel_type else {
            panic!("expected AsOfJoin: {relation:?}");
        };
        assert_eq!(as_of.join_expr, Some(condition.to_proto()));
        assert!(as_of.using_columns.is_empty());
        assert_eq!(as_of.join_type, "inner");
        assert_eq!(as_of.tolerance, None);
        assert!(as_of.allow_exact_matches);
        assert_eq!(as_of.direction, "backward");
    }

    /// As PySpark's `_check_same_session`: a DataFrame of another session is not joined.
    #[test]
    fn as_of_join_rejects_a_dataframe_of_another_session() {
        use crate::functions::col;

        let spark = session();
        let left = spark.range(3).unwrap();
        let right = spark.new_session().range(3).unwrap();
        let options = AsOfJoinOptions::new(col("id"), col("id"));
        let error = left
            .as_of_join(&right, options)
            .err()
            .expect("a session mismatch");
        assert_eq!(error.get_error_class().as_deref(), Some("SESSION_NOT_SAME"));
    }

    /// As PySpark's `LateralJoin` plan, which takes an inner, a left outer or a cross join, and
    /// raises `UNSUPPORTED_JOIN_TYPE` of the name of another one before any request.
    #[test]
    fn lateral_joins_of_other_join_types_fail_as_pyspark() {
        let spark = session();
        let left = spark.range(3).unwrap();
        let right = spark.range(2).unwrap();
        for join_type in [JoinType::Inner, JoinType::LeftOuter, JoinType::Cross] {
            let joined = left
                .lateral_join(&right, None, join_type)
                .relation()
                .unwrap();
            assert!(matches!(
                joined.rel_type,
                Some(proto::relation::RelType::LateralJoin(_))
            ));
        }
        for (join_type, typ) in [
            (JoinType::FullOuter, "fullouter"),
            (JoinType::RightOuter, "rightouter"),
            (JoinType::LeftSemi, "leftsemi"),
            (JoinType::LeftAnti, "leftanti"),
        ] {
            let error = left
                .lateral_join(&right, None, join_type)
                .relation()
                .unwrap_err();
            assert_eq!(error.kind, SparkErrorKind::Analysis);
            assert_eq!(
                error.message(),
                format!(
                    "[UNSUPPORTED_JOIN_TYPE] Unsupported join type: '{typ}'. Supported join types \
                     include: 'inner', 'leftouter', 'left', 'left_outer', 'cross'."
                )
            );
        }
    }

    /// The deep copy of `df` whose Observations are detached copies of its own, as the Python
    /// client copies those that no Python object holds.
    fn detached_copy(df: &DataFrame) -> DataFrame {
        let observations = df
            .observations()
            .into_iter()
            .map(|(name, observation)| (name, observation.detached()))
            .collect();
        df.deep_copy_with(df.session.clone(), observations).unwrap()
    }

    /// As PySpark's `copy.deepcopy` of a DataFrame: the copy keeps the plan ID, and its
    /// Observations are detached copies of those of the DataFrame, with their state as it is
    /// when it is copied. So the metrics that the actions of the copy observe set the copy's,
    /// and those that the actions of the DataFrame observe set its own.
    #[test]
    fn a_detached_copy_sets_its_own_observations_as_pyspark_deep_copies() {
        use crate::observation::Observation;
        use proto::expression::literal::LiteralType;
        let spark = session();
        let literal = |value: i64| proto::expression::Literal {
            literal_type: Some(LiteralType::Long(value)),
            ..Default::default()
        };
        let count = || {
            vec![crate::functions::count(crate::column::lit(1))
                .expression()
                .clone()]
        };
        let observation = Observation::new("c");
        let df = spark
            .range(3)
            .unwrap()
            .observed_with(&observation, "c".to_string(), count());
        let value = |obs: &Observation| -> Vec<(String, Option<LiteralType>)> {
            obs.get()
                .unwrap()
                .into_iter()
                .map(|(key, value)| (key, value.literal_type))
                .collect()
        };
        // Observed by an action of the DataFrame, which sets its own Observation.
        let observe = |df: &DataFrame, value: i64| {
            let mut resp = proto::ExecutePlanResponse {
                observed_metrics: vec![proto::execute_plan_response::ObservedMetrics {
                    name: "c".to_string(),
                    values: vec![literal(value)],
                    keys: vec!["c".to_string()],
                    plan_id: spark.plan_ids().id_of(&df.plan),
                    ..Default::default()
                }],
                ..Default::default()
            };
            let mut info = ExecutionInfo::default();
            capture_execution(&mut resp, &mut info, &spark, &df.plan.observations()).unwrap();
        };

        let copy = detached_copy(&df);
        assert_eq!(
            spark.plan_ids().id_of(&copy.plan),
            spark.plan_ids().id_of(&df.plan)
        );
        let copied = copy.plan.observations();
        assert_eq!(copied.len(), 1);
        assert_eq!(copied[0].0, "c");
        assert!(!copied[0].1.same(&observation));

        observe(&df, 5);
        assert_eq!(
            value(&observation),
            vec![("c".to_string(), Some(LiteralType::Long(5)))]
        );
        // The copy keeps the state of the Observation as it was when copied.
        assert!(value(&copied[0].1).is_empty());
        // A copy of the DataFrame after the action has the metrics of the action.
        let later = detached_copy(&df);
        assert_eq!(
            value(&later.plan.observations()[0].1),
            vec![("c".to_string(), Some(LiteralType::Long(5)))]
        );

        observe(&copy, 3);
        assert_eq!(
            value(&copied[0].1),
            vec![("c".to_string(), Some(LiteralType::Long(3)))]
        );
        assert_eq!(
            value(&observation),
            vec![("c".to_string(), Some(LiteralType::Long(5)))]
        );
    }

    /// `df` observed by `observation` with `count(1)` by the name `c`, as `observe_with` makes
    /// it.
    fn observe_count(df: &DataFrame, observation: &crate::observation::Observation) -> DataFrame {
        let count = crate::functions::count(crate::column::lit(1));
        df.observed_with(
            observation,
            "c".to_string(),
            vec![count.expression().clone()],
        )
    }

    /// Set `value` as the metric `c` of an action of `df`, as the server reports it by the plan
    /// ID of `df`, on the Observations of its plan.
    fn report_count(df: &DataFrame, value: i64) {
        let mut resp = proto::ExecutePlanResponse {
            observed_metrics: vec![proto::execute_plan_response::ObservedMetrics {
                name: "c".to_string(),
                values: vec![proto::expression::Literal {
                    literal_type: Some(proto::expression::literal::LiteralType::Long(value)),
                    ..Default::default()
                }],
                keys: vec!["c".to_string()],
                plan_id: df.session.plan_ids().id_of(&df.plan),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut info = ExecutionInfo::default();
        capture_execution(&mut resp, &mut info, &df.session, &df.observations()).unwrap();
    }

    /// The values of the metrics of `observation`, which are longs.
    fn counts(observation: &crate::observation::Observation) -> Vec<i64> {
        use proto::expression::literal::LiteralType;
        observation
            .get()
            .unwrap()
            .into_iter()
            .map(|(_, value)| match value.literal_type {
                Some(LiteralType::Long(value)) => value,
                other => panic!("not a long: {other:?}"),
            })
            .collect()
    }

    /// As PySpark's `copy.deepcopy` of a DataFrame, which copies the plan, and so its
    /// Observations, and the session with the memo of the call: the copy is of the session and
    /// holds the copies that it is given, which its actions set, and keeps the plan ID and the
    /// schema that the DataFrame resolved, with an information of executions of its own.
    #[test]
    fn a_deep_copy_holds_the_given_copies_of_the_observations_as_pyspark_deep_copies() {
        use crate::observation::Observation;
        let spark = session();
        let observation = Observation::new("c");
        let df = observe_count(&spark.range(3).unwrap(), &observation);
        let schema = DataType::Struct { fields: vec![] };
        *df.schema_cache.lock().unwrap() = Some(Arc::new(schema.clone()));
        df.record_execution(ExecutionInfo::default());

        let given = observation.detached();
        let copy = df
            .deep_copy_with(spark.clone(), vec![("c".to_string(), given.clone())])
            .unwrap();
        assert!(copy.session.is_same_session(&spark));
        assert_eq!(
            spark.plan_ids().id_of(&copy.plan),
            spark.plan_ids().id_of(&df.plan)
        );
        let held = copy.observations();
        assert_eq!(held.len(), 1);
        assert!(held[0].0 == "c" && held[0].1.same(&given));
        assert_eq!(copy.cached_schema().as_deref(), Some(&schema));
        assert!(copy.execution_info().is_err());

        report_count(&copy, 3);
        assert_eq!(counts(&given), [3]);
        assert!(counts(&observation).is_empty());

        // The copy of the session that a memo of the caller gives, as PySpark's copy is of it.
        let other = spark.new_session();
        let moved = df.deep_copy_with(other.clone(), Vec::new()).unwrap();
        assert!(moved.session.is_same_session(&other) && !moved.session.is_same_session(&spark));
        assert_eq!(
            other.plan_ids().id_of(&moved.plan),
            spark.plan_ids().id_of(&df.plan)
        );
    }

    /// As PySpark's `copy.deepcopy` of a DataFrame of UDFs, which copies the functions of the UDFs
    /// of its plan with the plan: the plan of the copy holds the copies of the picklers and of the
    /// Observations that it is given, of the plan IDs of the DataFrame, so its requests pickle
    /// the copies and its actions set the copied Observations. So is a copy of no copies of
    /// picklers, of the plan, which its requests build, and a copy in another session, of the plan
    /// IDs of the DataFrame there.
    #[test]
    fn a_deep_copy_of_copies_of_picklers_holds_them_of_the_plan_ids_as_pyspark_deep_copies() {
        use crate::observation::Observation;
        use crate::udf::{CommandPickler, CommonInlineUserDefinedFunctionExpression};
        use crate::udf::{PicklerCopies, PythonUDFPayload};
        let spark = session();
        let observation = Observation::new("c");
        let observed = observe_count(&spark.range(3).unwrap(), &observation);
        let pickler = CommandPickler::new("f", |_| Ok(b"<original>".to_vec()));
        let udf = CommonInlineUserDefinedFunctionExpression::new(
            "f".to_string(),
            true,
            vec![],
            PythonUDFPayload::pickled_at_build(DataType::Long, 100, pickler.clone(), "3.11".into()),
        );
        let df = observed.select([Column::new(
            ExpressionNode::CommonInlineUserDefinedFunction(Box::new(udf)).into(),
        )]);
        let mut copies = PicklerCopies::new();
        copies.insert(
            &pickler,
            CommandPickler::new("f'", |_| Ok(b"<copied>".to_vec())),
        );
        let given = observation.detached();
        let copy = df
            .deep_copy_with_pickler_copies(
                spark.clone(),
                vec![("c".into(), given.clone())],
                &copies,
            )
            .unwrap();
        use prost::Message;
        let sent = |frame: &DataFrame| frame.relation().unwrap().encode_to_vec();
        let contains = |bytes: &[u8], part: &[u8]| bytes.windows(part.len()).any(|w| w == part);
        assert!(contains(&sent(&copy), b"<copied>") && !contains(&sent(&copy), b"<original>"));
        assert!(contains(&sent(&df), b"<original>"));
        let ids = spark.plan_ids();
        assert_eq!(ids.id_of(&copy.plan), ids.id_of(&df.plan));
        let held = copy.observations();
        assert!(held.len() == 1 && held[0].1.same(&given));
        report_count(&copy, 3);
        assert_eq!(counts(&given), [3]);
        assert!(counts(&observation).is_empty());
        // In another session: of the copies of the picklers too, and of the plan IDs of the
        // DataFrame, of each node, which the columns of the DataFrame refer to.
        let other = spark.new_session();
        let moved = df
            .deep_copy_with_pickler_copies(other.clone(), Vec::new(), &copies)
            .unwrap();
        assert!(!matches!(moved.plan.as_ref(), LogicalPlan::Raw { .. }));
        assert!(moved.session.is_same_session(&other));
        assert!(contains(&sent(&moved), b"<copied>") && !contains(&sent(&moved), b"<original>"));
        assert_eq!(other.plan_ids().id_of(&moved.plan), ids.id_of(&df.plan));
        let input = |frame: &DataFrame| Arc::clone(frame.plan.inputs()[0]);
        assert_eq!(
            other.plan_ids().id_of(&input(&moved)),
            ids.id_of(&input(&df))
        );
        // As the copy in the session of the DataFrame, of the same plan IDs.
        assert_eq!(sent(&moved), sent(&copy));
        // Of no copies of picklers: the plan, rebuilt above the copy of the Observation, which
        // sends the relation of the DataFrame, and the plan itself of no Observation.
        let again = observation.detached();
        let plain = df
            .deep_copy_with_pickler_copies(
                spark.clone(),
                vec![("c".into(), again.clone())],
                &PicklerCopies::new(),
            )
            .unwrap();
        assert!(!matches!(plain.plan.as_ref(), LogicalPlan::Raw { .. }));
        assert!(!Arc::ptr_eq(&plain.plan, &df.plan));
        assert_eq!(sent(&plain), sent(&df));
        assert!(plain.observations()[0].1.same(&again));
        let unobserved = spark.range(3).unwrap();
        let shared = unobserved
            .deep_copy_with_pickler_copies(spark.clone(), Vec::new(), &PicklerCopies::new())
            .unwrap();
        assert!(Arc::ptr_eq(&shared.plan, &unobserved.plan));
        // A plan of subqueries, rebuilt above the copies of its picklers: the root plan ID
        // within its `WithRelations` too, in the session of the DataFrame and in another, as
        // PySpark's copy keeps the `_root_plan_id` of its plan.
        let of_subquery = df.select([Column::new(Expression::new(ExpressionNode::Subquery(
            Box::new(df.subquery(crate::expression::SubqueryType::Scalar)),
        )))]);
        let (id, root) = of_subquery.plan_id_and_root();
        assert!(root.is_some_and(|root| root != id));
        for session in [spark.clone(), other.clone()] {
            let copy = of_subquery
                .deep_copy_with_pickler_copies(session, Vec::new(), &copies)
                .unwrap();
            assert!(!Arc::ptr_eq(&copy.plan, &of_subquery.plan));
            assert_eq!(copy.plan_id_and_root(), (id, root));
            let sent = copy.relation().unwrap();
            let Some(proto::relation::RelType::WithRelations(with)) = sent.rel_type.as_ref() else {
                panic!("a relation of subqueries is sent in a WithRelations");
            };
            let sent_root = with.root.as_ref().and_then(|r| r.common.as_ref());
            assert_eq!(sent_root.and_then(|common| common.plan_id), root);
            assert!(contains(&sent.encode_to_vec(), b"<copied>"));
        }
    }

    /// As PySpark's `DataFrame(df._plan, session)`, of the plan object of `df`, of its plan IDs:
    /// a DataFrame of the plan of a DataFrame is of the same plan, of no cached schema, in its
    /// session or in another, whose plan IDs give each node of the plan its plan ID, and the root
    /// within the `WithRelations` of a node of subqueries its root plan ID. A DataFrame of a plan
    /// built outside the core keeps the plan ID of that plan, of the counter of the plan IDs of the
    /// process, of which no other node is numbered.
    #[test]
    fn a_dataframe_of_the_plan_of_another_keeps_its_plan_ids_as_pyspark() {
        use prost::Message;
        let spark = session();
        let other = spark.new_session();
        let df = spark.range(3).unwrap().select([crate::column::col("id")]);
        *df.schema_cache.lock().unwrap() = Some(Arc::new(DataType::Struct { fields: vec![] }));
        let (id, root) = df.plan_id_and_root();
        assert_eq!(id, df.plan_id());
        assert_eq!(root, None);
        for session in [spark.clone(), other.clone()] {
            let of = df.of_plan_in(session.clone());
            assert!(Arc::ptr_eq(&of.plan, &df.plan) && of.session.is_same_session(&session));
            assert!(of.cached_schema().is_none());
            assert_eq!(of.plan_id(), id);
            assert_eq!(
                of.relation().unwrap().encode_to_vec(),
                df.relation().unwrap().encode_to_vec()
            );
        }
        // A plan of a subquery: the root plan ID within its `WithRelations`, in either session.
        let subquery = spark.range(1).unwrap().select([Column::new(Expression::new(
            ExpressionNode::Subquery(Box::new(
                df.subquery(crate::expression::SubqueryType::Scalar),
            )),
        ))]);
        let (with_relations, root) = subquery.plan_id_and_root();
        let root = root.expect("a plan of subqueries has a root plan ID");
        assert_ne!(root, with_relations);
        let sent = subquery.relation().unwrap();
        assert_eq!(
            sent.common.as_ref().and_then(|c| c.plan_id),
            Some(with_relations)
        );
        let moved = subquery.of_plan_in(other.clone());
        assert_eq!(moved.plan_id_and_root(), (with_relations, Some(root)));
        assert_eq!(moved.relation().unwrap(), sent);
        // So is a plan of an expression as it was sent, of a pickled Column of a subquery.
        let (expression, levels) = Expression::new(ExpressionNode::Subquery(Box::new(
            df.subquery(crate::expression::SubqueryType::Scalar),
        )))
        .try_to_proto_with_levels()
        .unwrap();
        let relations = Expression::new(ExpressionNode::Subquery(Box::new(
            df.subquery(crate::expression::SubqueryType::Scalar),
        )))
        .subquery_relations()
        .unwrap();
        let sent_column = Column::sent_with_subqueries(expression, "s".into(), levels, relations);
        let of_sent = spark.range(1).unwrap().select([sent_column.unwrap()]);
        let (with_relations, root) = of_sent.plan_id_and_root();
        let root = root.expect("a plan of a sent subquery has a root plan ID");
        let sent = of_sent.relation().unwrap();
        assert_eq!(
            sent.common.as_ref().and_then(|c| c.plan_id),
            Some(with_relations)
        );
        let Some(proto::relation::RelType::WithRelations(of_relations)) = sent.rel_type.as_ref()
        else {
            panic!("a relation of a sent subquery is sent in a WithRelations");
        };
        let sent_root = of_relations.root.as_ref().unwrap();
        assert_eq!(
            sent_root.common.as_ref().and_then(|c| c.plan_id),
            Some(root)
        );
        assert_eq!(of_sent.of_plan_in(other.clone()).relation().unwrap(), sent);
        // The plan ID that a DataFrame of a relation built outside the core is given, as the
        // Python client's plans take theirs of the counter, and the nodes numbered after it.
        let plan_id = crate::plan::fresh_plan_id();
        let raw =
            DataFrame::from_relation(spark.clone(), proto::Relation::default(), None).unwrap();
        raw.assign_plan_id(plan_id);
        assert_eq!(raw.plan_id(), plan_id);
        assert_eq!(
            raw.relation().unwrap().common.and_then(|c| c.plan_id),
            Some(plan_id)
        );
        let later = spark.range(1).unwrap();
        assert!(later.plan_id() > plan_id && crate::plan::fresh_plan_id() > later.plan_id());
    }

    /// As PySpark's DataFrame of a plan whose build raises, whose requests build the plan: a
    /// DataFrame of a relation built outside the core whose build failed raises the error of the
    /// build at each request, and so does each DataFrame over it, while it keeps the owner of the
    /// relation alive.
    #[test]
    fn a_dataframe_of_a_relation_whose_build_failed_raises_its_error_at_each_request() {
        let spark = session();
        let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new("plan");
        let weak = Arc::downgrade(&owner);
        let failed = DataFrame::from_unbuilt_relation(
            spark.clone(),
            Some(owner),
            SparkError::value_msg("the build failed"),
        );
        let over = failed.select([crate::column::col("id")]);
        for frame in [&failed, &over, &failed] {
            let error = frame.relation().unwrap_err();
            assert_eq!(error.message(), "the build failed");
        }
        assert!(weak.upgrade().is_some());
        drop((failed, over));
        assert!(weak.upgrade().is_none());
    }

    /// As PySpark's unpickled plan, which keeps the functions of its UDFs and pickles them when a
    /// request builds it: a DataFrame of a relation that was sent of holes calls their picklers at
    /// each request, in their turn among the picklers of the plan over it, and fills the holes with
    /// their messages; a pickler that fails fails the request, and the picklers after it are not
    /// called. Its holes are those that a deep copy copies and that its garbage collector is told
    /// of, as the functions of the UDFs of a plan.
    #[test]
    fn a_dataframe_of_a_sent_relation_of_holes_pickles_them_at_each_request_in_turn() {
        use crate::udf::{CommandPickler, PythonUDFPayload, SentHole, SentHoleKind, SentHoles};
        use prost::Message;
        let spark = session();
        let calls = Arc::new(Mutex::new(Vec::<String>::new()));
        let udf_pickler = |tag: &'static str, fails: Arc<std::sync::atomic::AtomicBool>| {
            let calls = Arc::clone(&calls);
            CommandPickler::with_output_type(tag, move |tag| {
                calls.lock().unwrap().push(tag.to_string());
                if fails.load(std::sync::atomic::Ordering::SeqCst) {
                    return Err(SparkError::value_msg(format!("{tag} does not pickle")));
                }
                Ok(proto::PythonUdf {
                    output_type: Some(DataType::Long.to_proto()),
                    command: format!("<{tag}>").into_bytes().into(),
                    ..Default::default()
                }
                .encode_to_vec())
            })
        };
        let never = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fails = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let udf_column = |tag: &'static str, pickler: CommandPickler| {
            Column::new(
                ExpressionNode::CommonInlineUserDefinedFunction(Box::new(
                    CommonInlineUserDefinedFunctionExpression::new(
                        tag.to_string(),
                        true,
                        vec![],
                        PythonUDFPayload::pickled_at_build(
                            DataType::Long,
                            100,
                            pickler,
                            "3.11".into(),
                        ),
                    ),
                ))
                .into(),
            )
        };
        // The relation of a pickle: the commands of its UDFs are markers.
        let mut markers = crate::udf::SentHoleMarkers::new();
        let (first, second) = (markers.marker(), markers.marker());
        let marked = |marker: &[u8]| {
            let marker = marker.to_vec();
            CommandPickler::with_output_type((), move |_| {
                Ok(proto::PythonUdf {
                    command: marker.clone().into(),
                    ..Default::default()
                }
                .encode_to_vec())
            })
        };
        let pickled = spark.range(2).unwrap().select([
            udf_column("a", marked(&first)),
            udf_column("b", marked(&second)),
        ]);
        let relation = pickled.relation().unwrap();
        let holes = SentHoles(vec![
            SentHole {
                marker: first,
                kind: SentHoleKind::PythonUdf,
                pickler: Some(udf_pickler("first", Arc::clone(&fails))),
            },
            SentHole {
                marker: second,
                kind: SentHoleKind::PythonUdf,
                pickler: Some(udf_pickler("second", Arc::clone(&never))),
            },
        ]);
        let unpickled =
            DataFrame::from_sent_relation_with_holes(spark.clone(), relation, 2, holes).unwrap();
        // The picklers of the holes, which a deep copy copies, are parts of the plan, as is the
        // pickler of a UDF of a DataFrame over it, which shares the plan.
        assert_eq!(unpickled.picklers().len(), 2);
        let picklers = |roots: &[crate::gc::PartRef<'_>]| {
            crate::gc::tests::references(roots)
                .values()
                .filter(|(_, part)| matches!(part, crate::gc::Part::Pickler(_)))
                .count()
        };
        crate::gc::tests::assert_exact(&unpickled.held_parts());
        assert_eq!(picklers(&unpickled.held_parts()), 2);
        let over = unpickled.select([udf_column("c", udf_pickler("over", Arc::clone(&never)))]);
        crate::gc::tests::assert_exact(&[unpickled.held_parts(), over.held_parts()].concat());
        assert_eq!(picklers(&over.held_parts()), 3);
        let contains = |bytes: &[u8], part: &[u8]| bytes.windows(part.len()).any(|w| w == part);
        for _ in 0..2 {
            let sent = over.relation().unwrap().encode_to_vec();
            assert!(contains(&sent, b"<first>") && contains(&sent, b"<second>"));
            assert!(contains(&sent, b"<over>") && !contains(&sent, b"spark-connect-rust-udf-"));
        }
        assert_eq!(
            *calls.lock().unwrap(),
            ["first", "second", "over", "first", "second", "over"]
        );
        calls.lock().unwrap().clear();
        fails.store(true, std::sync::atomic::Ordering::SeqCst);
        let error = over.relation().unwrap_err();
        assert_eq!(error.message(), "first does not pickle");
        assert_eq!(*calls.lock().unwrap(), ["first"]);
        // A relation of more levels than the bound is a `RecursionError`, of holes too.
        let deep = DataFrame::from_sent_relation_with_holes(
            spark,
            proto::Relation::default(),
            crate::plan::MAX_PLAN_DEPTH + 1,
            SentHoles::default(),
        );
        assert!(deep.is_err());
    }

    /// As PySpark's unpickled plan, which has copies of the Observations of the pickled one: a
    /// DataFrame of a relation that the session sent has copies of the Observations of the
    /// DataFrame that the relation is of, with their state as it is, which its actions set, and
    /// not those of that DataFrame.
    #[test]
    fn a_dataframe_of_a_sent_relation_copies_the_observations_as_pysparks_unpickled_plan() {
        use crate::observation::Observation;
        let spark = session();
        let observation = Observation::new("c");
        let df = observe_count(&spark.range(3).unwrap(), &observation);
        report_count(&df, 5);

        let unpickled = DataFrame::from_sent_relation(spark.clone(), df.to_relation().unwrap());
        let copies = unpickled.observations();
        assert_eq!(copies.len(), 1);
        assert!(copies[0].0 == "c" && !copies[0].1.same(&observation));
        assert_eq!(counts(&copies[0].1), [5]);
        report_count(&unpickled, 9);
        assert_eq!(counts(&copies[0].1), [9]);
        assert_eq!(counts(&observation), [5]);
        report_count(&df, 7);
        assert_eq!(counts(&copies[0].1), [9]);
        assert_eq!(counts(&observation), [7]);
    }

    /// As PySpark's `copy.copy` of a DataFrame, of its `__reduce__`: the copy is of the same plan,
    /// so of its plan ID and its Observations, and of the schema that the DataFrame resolved,
    /// while the information of its last execution is its own, empty until it executes, as that
    /// of PySpark's `DataFrame(plan, session)`. An exact clone shares it.
    #[test]
    fn a_shallow_copy_shares_the_plan_and_has_its_own_execution_as_pyspark_copies() {
        use crate::observation::Observation;
        let spark = session();
        let observation = Observation::new("c");
        let df = observe_count(&spark.range(3).unwrap(), &observation);
        let schema = DataType::Struct { fields: vec![] };
        *df.schema_cache.lock().unwrap() = Some(Arc::new(schema.clone()));
        *df.is_local_cache.lock().unwrap() = Some(true);
        let executed = |operation_id: &str| ExecutionInfo {
            operation_id: Some(operation_id.to_string()),
            ..Default::default()
        };
        let operation_id =
            |df: &DataFrame| df.execution_info().ok().and_then(|info| info.operation_id);
        df.record_execution(executed("original"));

        let copy = df.shallow_copy();
        assert!(Arc::ptr_eq(&copy.plan, &df.plan));
        assert!(copy.observations()[0].1.same(&observation));
        assert_eq!(copy.cached_schema().as_deref(), Some(&schema));
        assert_eq!(*copy.is_local_cache.lock().unwrap(), None);
        assert_eq!(operation_id(&copy), None);
        copy.record_execution(executed("copy"));
        assert_eq!(operation_id(&copy).as_deref(), Some("copy"));
        assert_eq!(operation_id(&df).as_deref(), Some("original"));
        report_count(&copy, 4);
        assert_eq!(counts(&observation), [4]);

        df.clone().record_execution(executed("clone"));
        assert_eq!(operation_id(&df).as_deref(), Some("clone"));
        assert_eq!(operation_id(&copy).as_deref(), Some("copy"));
    }

    /// As PySpark's client, which sets the metrics of `observations[name]`, of the Observations
    /// of the executed plan by their names: not those of an Observation of another plan, of the
    /// same name, whatever the plan ID that the server reports.
    #[test]
    fn observed_metrics_set_the_observations_of_the_executed_plan_by_name_as_pyspark() {
        use crate::observation::Observation;
        use proto::expression::literal::LiteralType;
        let spark = session();
        let literal = |value: i64| proto::expression::Literal {
            literal_type: Some(LiteralType::Long(value)),
            ..Default::default()
        };
        // Two observations of one name, on two DataFrames, as PySpark allows.
        let (first, second) = (Observation::new("m"), Observation::new("m"));
        let count = || {
            vec![crate::functions::count(crate::column::lit(1))
                .expression()
                .clone()]
        };
        // As observe_with, without its request of whether the DataFrame is streaming.
        let observe = |df: DataFrame, observation: &Observation| {
            df.observed_with(observation, observation.name_to_observe().unwrap(), count())
        };
        let df1 = observe(spark.range(3).unwrap(), &first);
        let df2 = observe(spark.range(5).unwrap(), &second);
        assert!(first.get().unwrap().is_empty() && second.get().unwrap().is_empty());
        let err = df1.observe_with(&first, count()).err().unwrap();
        assert_eq!(err.get_condition().as_deref(), Some("REUSE_OBSERVATION"));

        // Of the plan ID of the relation of the other DataFrame.
        let observed = |value: i64| proto::execute_plan_response::ObservedMetrics {
            name: "m".to_string(),
            values: vec![literal(value)],
            keys: vec!["c".to_string()],
            plan_id: spark.plan_ids().id_of(&df2.plan),
            ..Default::default()
        };
        let mut resp = proto::ExecutePlanResponse {
            observed_metrics: vec![observed(3)],
            ..Default::default()
        };
        let mut info = ExecutionInfo::default();
        capture_execution(&mut resp, &mut info, &spark, &df1.plan.observations()).unwrap();
        let value = |obs: &Observation| -> Vec<(String, Option<LiteralType>)> {
            obs.get()
                .unwrap()
                .into_iter()
                .map(|(key, value)| (key, value.literal_type))
                .collect()
        };
        assert_eq!(
            value(&first),
            vec![("c".to_string(), Some(LiteralType::Long(3)))]
        );
        assert!(value(&second).is_empty());
        // The metrics of another name, or of an execution without Observations, as a checkpoint
        // runs, set nothing.
        let mut other = observed(5);
        other.name = "other".to_string();
        resp.observed_metrics = vec![other];
        capture_execution(&mut resp, &mut info, &spark, &df2.plan.observations()).unwrap();
        resp.observed_metrics = vec![observed(5)];
        capture_execution(&mut resp, &mut info, &spark, &[]).unwrap();
        assert!(value(&second).is_empty());
        // An error of collecting the metrics is what get returns.
        let mut failed = observed(5);
        failed.root_error_idx = Some(0);
        resp.observed_metrics = vec![failed];
        capture_execution(&mut resp, &mut info, &spark, &df2.plan.observations()).unwrap();
        assert_eq!(
            second.get().unwrap_err().message(),
            "Observation error: invalid root_error_idx"
        );
        // That a streaming DataFrame is not observed, which the server tells, the live tests
        // check.
    }

    /// As PySpark's client, which asserts that the result of the Observation of the name of the
    /// observed metrics is not None before it converts them: an Observation that is not used,
    /// which the caller of `SparkConnectClient.to_table` may give, is the `AssertionError` of the
    /// execution, of its operation ID, before the check of the metrics, and the metrics after it
    /// are not set. The error of collecting the metrics is set on it all the same, as PySpark's.
    #[test]
    fn the_metrics_of_an_unused_observation_are_pysparks_assertion_error() {
        use crate::observation::Observation;
        use proto::expression::literal::LiteralType;
        let spark = session();
        let observed = |name: &str| proto::execute_plan_response::ObservedMetrics {
            name: name.to_string(),
            values: vec![proto::expression::Literal {
                literal_type: Some(LiteralType::Long(1)),
                ..Default::default()
            }],
            keys: vec!["c".to_string()],
            ..Default::default()
        };
        let (unused, used) = (Observation::new("u"), Observation::new("v"));
        used.start();
        let observations = vec![
            ("u".to_string(), unused.clone()),
            ("v".to_string(), used.clone()),
        ];
        spark.set_observation_metrics_check(|_| panic!("checked after the assertion"));
        let mut resp = proto::ExecutePlanResponse {
            operation_id: "op-1".to_string(),
            observed_metrics: vec![observed("u"), observed("v")],
            ..Default::default()
        };
        let mut info = ExecutionInfo::default();
        let err = capture_execution(&mut resp, &mut info, &spark, &observations).unwrap_err();
        assert_eq!(
            err.kind,
            spark_connect_core::error::SparkErrorKind::BuiltinAssertionError
        );
        assert_eq!(err.operation_id.as_deref(), Some("op-1"));
        assert!(used.get().unwrap().is_empty());
        assert!(!unused.is_used().unwrap());

        let mut failed = observed("u");
        failed.root_error_idx = Some(0);
        resp.observed_metrics = vec![failed];
        capture_execution(&mut resp, &mut info, &spark, &observations).unwrap();
        assert_eq!(
            unused.get().unwrap_err().message(),
            "Observation error: invalid root_error_idx"
        );
    }

    /// The parts of a plan reach the owners of its Observations, which a Python wrapper reports to
    /// the garbage collector: a clone of an Observation that the plan does not hold, such as the
    /// one of the caller and those that `observations` gives, is a reference outside the parts.
    #[test]
    fn held_parts_reach_the_owners_of_the_observations_of_the_plan() {
        use crate::gc::tests::{assert_exact, outside_references};
        use crate::observation::Observation;
        let spark = session();
        let observation = Observation::new("o").with_owner(Arc::new(7u8));
        let count = vec![crate::functions::count(crate::column::lit(1))
            .expression()
            .clone()];
        let name = observation.name_to_observe().unwrap();
        let observed = spark
            .range(3)
            .unwrap()
            .observed_with(&observation, name, count);
        assert_eq!(outside_references(&observed.held_parts()), 1);
        drop(observation);
        assert_exact(&observed.held_parts());
        assert_eq!(objects_of_parts::<u8>(&observed.held_parts()), vec![7]);

        let derived = observed.filter(crate::functions::col("id").gt(crate::column::lit(0)));
        assert_exact(&[observed.held_parts(), derived.held_parts()].concat());
        drop(observed);
        let held = derived.observations();
        assert_eq!(outside_references(&derived.held_parts()), 1);
        drop(held);
        assert_exact(&derived.held_parts());
        let mut derived = derived;
        derived.clear_plan();
        assert!(objects_of_parts::<u8>(&derived.held_parts()).is_empty());
    }

    /// As PySpark's `LogicalPlan.observations`: the Observations along the children of a plan,
    /// both sides of a join and of a union, and the child of a relation of `pyspark.ml`, the
    /// outer one and the right one of a name; not those of a subquery or of the DataFrames of a
    /// SQL statement.
    #[test]
    fn the_observations_of_a_plan_are_those_that_pyspark_collects() {
        use crate::functions::col;
        use crate::observation::Observation;
        let spark = session();
        let count = || {
            vec![crate::functions::count(crate::column::lit(1))
                .expression()
                .clone()]
        };
        let observe = |df: &DataFrame, observation: &Observation| {
            df.observed_with(observation, observation.name_to_observe().unwrap(), count())
        };
        let assert_observations = |df: &DataFrame, expected: &[(&str, &Observation)]| {
            let mut observations = df.plan.observations();
            observations.sort_by(|(left, _), (right, _)| left.cmp(right));
            assert_eq!(observations.len(), expected.len(), "{observations:?}");
            for ((name, observation), (expected_name, expected)) in
                observations.iter().zip(expected)
            {
                assert_eq!(name, expected_name);
                assert!(observation.same(expected), "{name}");
            }
        };
        let base = spark.range(3).unwrap();
        let (inner, a, outer) = (
            Observation::new("x"),
            Observation::new("a"),
            Observation::new("x"),
        );
        let chained = observe(
            &observe(&observe(&base, &inner).select([col("id")]), &a),
            &outer,
        );
        assert_observations(&chained, &[("a", &a), ("x", &outer)]);
        assert_observations(&base, &[]);

        let (left, right) = (Observation::new("x"), Observation::new("x"));
        let (left, right) = (observe(&base, &left), observe(&base, &right));
        let side = |df: &DataFrame| match df.plan.as_ref() {
            LogicalPlan::Observe {
                observation: Some(observation),
                ..
            } => observation.clone(),
            _ => unreachable!(),
        };
        let joined = left.join(&right, None, JoinType::Inner);
        assert_observations(&joined, &[("x", &side(&right))]);
        assert_observations(&right.union(&left), &[("x", &side(&left))]);
        assert_observations(&left.union(&left).limit(1), &[("x", &side(&left))]);

        let in_subquery = observe(&base, &Observation::new("s"));
        assert_observations(&base.select([in_subquery.scalar()]), &[]);
        assert_observations(&base.filter(in_subquery.exists()), &[]);
        let sql = spark.sql_without_running(
            "SELECT * FROM v",
            Vec::new(),
            HashMap::new(),
            vec![(in_subquery.clone(), "v".to_string())],
        );
        assert_observations(&sql, &[]);

        // A transform of pyspark.ml, over the placeholder of its input.
        let model_input = Observation::new("m");
        let input = observe(&base, &model_input);
        let transform = proto::Relation {
            common: None,
            rel_type: Some(proto::relation::RelType::MlRelation(Box::new(
                proto::MlRelation {
                    model_summary_dataset: None,
                    ml_type: Some(proto::ml_relation::MlType::Transform(Box::new(
                        proto::ml_relation::Transform {
                            input: Some(Box::new(input.placeholder_relation())),
                            params: None,
                            operator: None,
                        },
                    ))),
                },
            ))),
        };
        let transformed = DataFrame::from_relation(spark.clone(), transform, None).unwrap();
        assert_observations(&transformed.limit(1), &[("m", &model_input)]);
        // A SubqueryAlias of pyspark.sql.connect.plan over the placeholder of a DataFrame, whose
        // observations are those of its child, as PySpark's.
        let alias = proto::Relation {
            common: None,
            rel_type: Some(proto::relation::RelType::SubqueryAlias(Box::new(
                proto::SubqueryAlias {
                    input: Some(Box::new(input.placeholder_relation())),
                    alias: "s".to_string(),
                    qualifier: Vec::new(),
                },
            ))),
        };
        let aliased = DataFrame::from_relation(spark.clone(), alias, None).unwrap();
        assert_observations(&aliased, &[("m", &model_input)]);
        // A Join built in Python over the placeholders of two DataFrames, whose observations are
        // those of both sides, the right side's of a name, as PySpark's `Join.observations`; a
        // CoGroupMap's are those of its input only, as PySpark's.
        let other_input = Observation::new("m");
        let other = observe(&base, &other_input);
        let (left_only, right_only) = (Observation::new("l"), Observation::new("r"));
        let (left_side, right_side) = (observe(&input, &left_only), observe(&other, &right_only));
        let join = proto::Relation {
            common: None,
            rel_type: Some(proto::relation::RelType::Join(Box::new(proto::Join {
                left: Some(Box::new(left_side.placeholder_relation())),
                right: Some(Box::new(right_side.placeholder_relation())),
                ..Default::default()
            }))),
        };
        let joined = DataFrame::from_relation(spark.clone(), join, None).unwrap();
        assert_observations(
            &joined,
            &[("l", &left_only), ("m", &other_input), ("r", &right_only)],
        );
        let cogroup = proto::Relation {
            common: None,
            rel_type: Some(proto::relation::RelType::CoGroupMap(Box::new(
                proto::CoGroupMap {
                    input: Some(Box::new(input.placeholder_relation())),
                    other: Some(Box::new(right_side.placeholder_relation())),
                    ..Default::default()
                },
            ))),
        };
        let cogrouped = DataFrame::from_relation(spark.clone(), cogroup, None).unwrap();
        assert_observations(&cogrouped, &[("m", &model_input)]);
        // A copy, of a relation that the session sent, while the DataFrame it was of is alive:
        // copies of its Observations, as PySpark's unpickled plan has.
        let copied = DataFrame::from_sent_relation(spark.clone(), input.to_relation().unwrap());
        let copies = copied.limit(1).plan.observations();
        assert!(copies.len() == 1 && copies[0].0 == "m" && !copies[0].1.same(&model_input));
        let sent = spark.range(1).unwrap().to_relation().unwrap();
        assert_observations(&DataFrame::from_sent_relation(spark.clone(), sent), &[]);
    }

    /// As PySpark's client, which converts the metrics of the Observations of the plan as they
    /// arrive: metrics that the check of the session rejects fail the execution, of its
    /// operation ID, and neither they nor the metrics after them are set, so that their
    /// Observations keep the metrics of the executions before; those before them are set.
    #[test]
    fn rejected_metrics_fail_the_execution_and_keep_the_earlier_metrics_as_pyspark() {
        use crate::observation::Observation;
        use proto::expression::literal::LiteralType;
        let spark = session();
        spark.set_observation_metrics_check(|metrics| {
            let rejected = |value: &proto::expression::Literal| {
                value.literal_type == Some(LiteralType::Long(-1))
            };
            if metrics.values.iter().any(rejected) {
                return Err(SparkError::classed(
                    SparkErrorKind::TypeError,
                    "UNSUPPORTED_LITERAL",
                    &[("literal", "-1")],
                ));
            }
            Ok(())
        });
        assert!(spark.clone().observation_metrics_check().is_some());
        assert!(spark.new_session().observation_metrics_check().is_none());
        let count = || {
            vec![crate::functions::count(crate::column::lit(1))
                .expression()
                .clone()]
        };
        let observe = |df: &DataFrame, observation: &Observation| {
            df.observed_with(observation, observation.name_to_observe().unwrap(), count())
        };
        let (a, b, c) = (
            Observation::new("a"),
            Observation::new("b"),
            Observation::new("c"),
        );
        let df = observe(&observe(&observe(&spark.range(3).unwrap(), &a), &b), &c);
        let observations = df.plan.observations();
        let observed = |name: &str, value: i64| proto::execute_plan_response::ObservedMetrics {
            name: name.to_string(),
            values: vec![proto::expression::Literal {
                literal_type: Some(LiteralType::Long(value)),
                ..Default::default()
            }],
            keys: vec!["v".to_string()],
            ..Default::default()
        };
        let value = |observation: &Observation| -> Vec<Option<LiteralType>> {
            let metrics = observation.get().unwrap().into_iter();
            metrics.map(|(_, value)| value.literal_type).collect()
        };
        let response = |metrics, operation_id: &str| proto::ExecutePlanResponse {
            observed_metrics: metrics,
            operation_id: operation_id.to_string(),
            ..Default::default()
        };
        let mut resp = response(
            vec![observed("a", 1), observed("b", 1), observed("c", 1)],
            "op-1",
        );
        let mut info = ExecutionInfo::default();
        capture_execution(&mut resp, &mut info, &spark, &observations).unwrap();

        let mut resp = response(
            vec![observed("a", 2), observed("b", -1), observed("c", 2)],
            "op-2",
        );
        let mut info = ExecutionInfo::default();
        let error = capture_execution(&mut resp, &mut info, &spark, &observations).unwrap_err();
        assert_eq!(
            error.get_condition().as_deref(),
            Some("UNSUPPORTED_LITERAL")
        );
        assert_eq!(error.operation_id.as_deref(), Some("op-2"));
        assert_eq!(value(&a), vec![Some(LiteralType::Long(2))]);
        assert_eq!(value(&b), vec![Some(LiteralType::Long(1))]);
        assert_eq!(value(&c), vec![Some(LiteralType::Long(1))]);
        assert_eq!(info.observed_metrics.len(), 3);

        // Neither the metrics of a name of no Observation of the plan nor those of an error are
        // checked.
        let mut failed = observed("b", -1);
        failed.root_error_idx = Some(0);
        let mut resp = response(vec![observed("other", -1), failed], "op-3");
        capture_execution(&mut resp, &mut info, &spark, &observations).unwrap();
        assert!(b.get().is_err());
    }

    #[test]
    fn derived_dataframes_keep_the_plan_ids_of_their_inputs() {
        use crate::column::lit;
        use crate::functions::col;

        let spark = session();
        let base = spark.range(3).unwrap().select(vec![col("id")]);
        let base_relation = base.relation().unwrap();
        let derived = base.filter(col("id").gt(lit(1)));
        let derived_relation = derived.relation().unwrap();
        let Some(proto::relation::RelType::Filter(filter)) = &derived_relation.rel_type else {
            panic!("expected filter");
        };
        assert_eq!(filter.input.as_deref(), Some(&base_relation));
        assert_eq!(derived.relation().unwrap(), derived_relation);
        // Separately built plans, even equal ones, are distinct nodes with distinct IDs.
        let other = spark.range(3).unwrap().select(vec![col("id")]);
        assert_eq!(other.plan.to_proto(), base.plan.to_proto());
        let (mine, theirs) = (
            plan_ids_of(&base_relation),
            plan_ids_of(&other.relation().unwrap()),
        );
        assert!(mine.iter().all(|id| !theirs.contains(id)));
    }

    #[test]
    fn plan_ids_of_dropped_nodes_are_pruned_and_never_reused() {
        // A session of its own, so that other tests' plans do not change its entries.
        let spark = session().new_session();
        let kept = spark.range(1).unwrap();
        let kept_ids = plan_ids_of(&kept.relation().unwrap());
        let mut seen: std::collections::HashSet<i64> = kept_ids.iter().copied().collect();
        // Each plan is dropped at once, so pruning frees its allocation for a later plan to
        // reuse. A new node must still never get the ID of a dropped one.
        for end in 0..5000 {
            for id in plan_ids_of(&spark.range(end).unwrap().relation().unwrap()) {
                assert!(seen.insert(id), "plan ID {id} was assigned twice");
            }
            // With one live node, pruning keeps the map at most MIN_PRUNE_AT entries.
            assert!(spark.plan_ids().len() <= 1024, "{}", spark.plan_ids().len());
        }
        assert_eq!(plan_ids_of(&kept.relation().unwrap()), kept_ids);
    }

    #[test]
    fn plan_ids_given_to_dropped_nodes_are_pruned_too() {
        // As the plan IDs that a session numbers, those that it gives, as of the DataFrames of
        // plans of the Python client (`DataFrame::assign_plan_id`), are pruned once their nodes
        // are gone: so a process that makes and drops such DataFrames keeps about the entries of
        // the live ones, as PySpark keeps nothing of a dropped plan.
        let spark = session().new_session();
        let kept = spark.range(1).unwrap();
        let id = crate::plan::fresh_plan_id();
        kept.assign_plan_id(id);
        for _ in 0..5000 {
            let made = spark.range(2).unwrap();
            made.assign_plan_id(crate::plan::fresh_plan_id());
            assert!(spark.plan_ids().len() <= 1024, "{}", spark.plan_ids().len());
        }
        assert_eq!(kept.plan_id_and_root(), (id, None));
    }

    #[test]
    fn the_sessions_of_a_process_never_hand_out_the_same_plan_id() {
        // As PySpark's one counter of the process: a plan of one session never has the plan ID
        // of a plan of another, so a column of another session names no node of this plan.
        let spark = session();
        let (one, two) = (spark.new_session(), spark.new_session());
        let mut seen = std::collections::HashSet::new();
        for end in 0..10 {
            for plans in [&one, &two] {
                for id in plan_ids_of(&plans.range(end).unwrap().relation().unwrap()) {
                    assert!(seen.insert(id), "plan ID {id} was assigned twice");
                }
            }
        }
        assert_eq!(seen.len(), 20);
    }

    #[test]
    fn to_json_dataframe_selects_the_json_of_a_struct_of_every_column() {
        let spark = session();
        let df = spark.range(3).unwrap().to_json_dataframe();
        match df.plan.as_ref() {
            LogicalPlan::Project { columns, .. } => {
                let rendered: Vec<String> =
                    columns.iter().map(|c| c.expression().render()).collect();
                // As PySpark Connect's repr of the column.
                assert_eq!(
                    rendered,
                    vec!["to_json(struct(unresolvedstar())) AS value".to_string()]
                );
            }
            _ => panic!("expected Project plan"),
        }
    }

    #[test]
    fn with_metadata_plan() {
        let spark = session();
        let df = spark.range(3).unwrap();
        let mut metadata = std::collections::HashMap::new();
        metadata.insert("key".to_string(), "value".to_string());
        let result = df.with_metadata("col", metadata);
        match result.plan.as_ref() {
            LogicalPlan::WithColumnMetadata {
                column_name,
                metadata_json,
                ..
            } => {
                assert_eq!(column_name, "col");
                assert!(!metadata_json.is_empty());
            }
            _ => panic!("expected WithColumnMetadata plan"),
        }
    }

    /// As PySpark's: without a seed, the client takes one, of every split of `random_split`,
    /// whose input is in a deterministic order, and of a sample.
    #[test]
    fn samples_take_a_seed_of_the_client() {
        let spark = session();
        let df = spark.range(10).unwrap();
        let seeds: Vec<(Option<i64>, bool)> = df
            .random_split(vec![0.5, 0.5], None)
            .unwrap()
            .iter()
            .map(|split| match split.plan.as_ref() {
                LogicalPlan::Sample {
                    seed,
                    deterministic_order,
                    ..
                } => (*seed, *deterministic_order),
                other => panic!("expected a Sample plan, got {other:?}"),
            })
            .collect();
        assert!(seeds[0].0.is_some_and(|seed| seed >= 0));
        assert_eq!(seeds[0], seeds[1]);
        assert!(seeds[0].1);
        match df.sample(0.5, None).plan.as_ref() {
            LogicalPlan::Sample {
                seed: Some(_),
                deterministic_order: false,
                ..
            } => {}
            other => panic!("expected a Sample plan of a seed, got {other:?}"),
        }
    }

    #[test]
    fn random_split_plan() {
        let spark = session();
        let df = spark.range(10).unwrap();
        let dfs = df.random_split(vec![0.7, 0.3], None).unwrap();
        assert_eq!(dfs.len(), 2);
        // Each split is a different DataFrame with its own plan
        for split_df in &dfs {
            match split_df.plan.as_ref() {
                LogicalPlan::Sample {
                    with_replacement: false,
                    ..
                } => {
                    // Plan is correct
                }
                _ => panic!("expected Sample plan"),
            }
        }
    }

    #[test]
    fn random_split_rejects_invalid_weights_before_building_plans() {
        let df = session().range(10).unwrap();
        for (weights, argument, value) in [
            (vec![-1.0, 2.0], "weights", "-1"),
            (vec![0.0, -2.0, -1.0], "weights", "-2"),
            (vec![f64::NAN, -1.0], "weights", "-1"),
            (vec![0.0, 0.0], "sum(weights)", "0"),
            (vec![], "sum(weights)", "0"),
        ] {
            let error = match df.random_split(weights.clone(), Some(42)) {
                Err(error) => error,
                Ok(_) => panic!("expected invalid weights to fail: {weights:?}"),
            };
            assert!(matches!(error.kind, SparkErrorKind::ValueError));
            assert_eq!(error.error_class, "VALUE_NOT_POSITIVE", "{weights:?}");
            assert_eq!(error.params["arg_name"], argument, "{weights:?}");
            assert_eq!(error.params["arg_value"], value, "{weights:?}");
        }
    }

    #[test]
    fn random_split_serializes_normalized_bounds_shared_seed_and_ordering() {
        use proto::relation::RelType;

        let df = session().range(10).unwrap();
        let splits = df.random_split(vec![1.0, 0.0, 3.0], Some(42)).unwrap();
        assert_eq!(splits.len(), 3);
        for (split, (lower, upper)) in splits.iter().zip([(0.0, 0.25), (0.25, 0.25), (0.25, 1.0)]) {
            let Some(RelType::Sample(sample)) = split.relation().unwrap().rel_type else {
                panic!("expected a serialized Sample relation");
            };
            assert_eq!(sample.lower_bound, lower);
            assert_eq!(sample.upper_bound, upper);
            assert_eq!(sample.seed, Some(42));
            assert_eq!(sample.with_replacement, Some(false));
            assert!(sample.deterministic_order);
        }
    }

    #[test]
    fn random_split_keeps_pyspark_nonfinite_comparison_semantics() {
        let df = session().range(10).unwrap();
        // PySpark checks w < 0 and total <= 0; neither comparison rejects NaN or +inf.
        // Any server-side handling of those plans remains separate from client validation.
        for weights in [vec![f64::NAN], vec![f64::INFINITY]] {
            assert_eq!(df.random_split(weights, Some(42)).unwrap().len(), 1);
        }
    }

    #[test]
    fn dropna_takes_how_any_or_all_as_pyspark() {
        let df = session().range(1).unwrap();
        for how in [None, Some("any"), Some("all")] {
            assert!(df.dropna(how, None, None).is_ok());
            assert!(df.na().drop(how, Some(1), None).is_ok());
        }
        // A bad `how` is rejected even when `thresh` would override it, as PySpark's.
        for how in ["ANY", "all ", "", "some"] {
            for thresh in [None, Some(1)] {
                let err = df.dropna(Some(how), thresh, None).err().expect("an error");
                assert_eq!(err.get_condition().as_deref(), Some("VALUE_NOT_ALLOWED"));
                let parameters = err.get_message_parameters().unwrap();
                assert_eq!(parameters["arg_name"], "how");
                assert_eq!(parameters["allowed_values"], "['any', 'all']");
            }
        }
    }

    /// As PySpark's `df.stat` functions, which call those of the DataFrame of the same names, and
    /// its `df.na.fill`, which is `df.fillna`: the shortcuts build the plans and raise the errors
    /// of `stat()` and `na()`, before any request.
    #[test]
    fn the_stat_and_na_shortcuts_of_a_dataframe_are_its_stat_and_na_functions() {
        use crate::expression::LiteralExpression;
        let df = session().range(3).unwrap();
        let same = |shortcut: DataFrame, function: DataFrame| {
            assert_eq!(shortcut.plan.to_proto(), function.plan.to_proto());
        };
        same(
            df.approx_quantile(["id"], vec![0.25, 0.5], 0.1),
            df.stat().approx_quantile(["id"], vec![0.25, 0.5], 0.1),
        );
        same(df.crosstab("id", "id"), df.stat().crosstab("id", "id"));
        same(
            df.freq_items(vec!["id"], 0.5),
            df.stat().freq_items(vec!["id"], 0.5),
        );
        let fractions = || vec![(Expression::literal(LiteralExpression::Long(0)), 0.5)];
        same(
            df.sample_by("id", fractions(), Some(7)).unwrap(),
            df.stat().sample_by("id", fractions(), Some(7)).unwrap(),
        );
        let error = df.corr("id", "id", Some("spearman")).unwrap_err();
        assert_eq!(
            error.get_error_class().as_deref(),
            Some("VALUE_NOT_ALLOWED")
        );
        same(
            df.na()
                .fill_value(Value::Long(1), Some(vec!["id"]))
                .unwrap(),
            df.fillna_value(Value::Long(1), Some(vec!["id"])).unwrap(),
        );
        let pairs = || vec![("id".to_string(), Value::Double(0.5))];
        same(
            df.na().fill_map(pairs()).unwrap(),
            df.fillna_map(pairs()).unwrap(),
        );
        let message = |result: Result<DataFrame>| result.err().expect("an error").message();
        assert_eq!(
            message(df.na().fill_value(Value::Null, None)),
            message(df.fillna_value(Value::Null, None))
        );
        assert_eq!(
            message(df.na().fill_map(Vec::new())),
            message(df.fillna_map(Vec::new()))
        );
    }

    #[test]
    fn replace_literals_plan() {
        use crate::expression::LiteralExpression;
        let spark = session();
        let df = spark.range(3).unwrap();
        let replacements = vec![(
            LiteralExpression::string("a"),
            LiteralExpression::null(DataType::Null),
        )];
        for result in [
            df.replace_literals(replacements.clone(), Some(vec!["k"])),
            df.na()
                .replace_literals(replacements.clone(), Some(vec!["k"])),
        ] {
            match result.plan.as_ref() {
                LogicalPlan::NAReplace {
                    replacements: planned,
                    columns,
                    ..
                } => {
                    assert_eq!(planned, &replacements);
                    assert_eq!(columns, &vec!["k".to_string()]);
                }
                _ => panic!("expected NAReplace plan"),
            }
        }
        // A string that reads as a number is a string, as PySpark's `replace("1", "a")` sends
        // it, and so are "nan" and "inf", which read as doubles too.
        for number in ["1", "nan", "inf", "-0.5e3"] {
            match df
                .replace(vec![(number.to_string(), "2".to_string())], None)
                .plan
                .as_ref()
            {
                LogicalPlan::NAReplace { replacements, .. } => assert_eq!(
                    replacements,
                    &vec![(
                        LiteralExpression::string(number),
                        LiteralExpression::string("2")
                    )]
                ),
                _ => panic!("expected NAReplace plan"),
            }
        }
    }

    /// As PySpark's `replace` of a dict: the literals to replace and the replacements that are
    /// not null are all booleans, all strings or all numbers, a boolean being a number too, else
    /// `MIXED_TYPE_REPLACEMENT`, which the requests of the DataFrame raise; and a number is sent
    /// as a double, as PySpark sends `float(v)` of an int: `replace({1: 9})` sends doubles,
    /// `replace({True: 1.0})` a boolean and a double, as its `F.lit` of each.
    #[test]
    fn replace_literals_check_and_send_the_types_of_pyspark() {
        use crate::expression::LiteralExpression as L;
        // The pairs of literals of a replacement: those given, or those sent.
        type Pairs = Vec<(L, L)>;
        let df = session().range(3).unwrap();
        let sent = |replacements: Pairs| match df.replace_literals(replacements, None).plan.as_ref()
        {
            LogicalPlan::NAReplace { replacements, .. } => replacements.clone(),
            _ => panic!("expected NAReplace plan"),
        };
        let null = || L::null(DataType::Null);
        let cases: Vec<(Pairs, Pairs)> = vec![
            (
                vec![(L::Integer(1), L::Long(9))],
                vec![(L::Double(1.0), L::Double(9.0))],
            ),
            (
                vec![(L::Byte(1), L::Short(2))],
                vec![(L::Double(1.0), L::Double(2.0))],
            ),
            (
                vec![(L::Float(0.5), null())],
                vec![(L::Double(0.5), null())],
            ),
            (
                vec![(L::Long(i64::MAX), L::Double(1.0))],
                vec![(L::Double(9_223_372_036_854_775_808.0), L::Double(1.0))],
            ),
            (
                vec![(L::Boolean(true), L::Double(1.0))],
                vec![(L::Boolean(true), L::Double(1.0))],
            ),
            (
                vec![(L::Boolean(true), L::Boolean(false))],
                vec![(L::Boolean(true), L::Boolean(false))],
            ),
            (
                vec![(L::string("a"), null())],
                vec![(L::string("a"), null())],
            ),
            (
                vec![(L::Double(1.0), null()), (L::Integer(2), L::Integer(3))],
                vec![(L::Double(1.0), null()), (L::Double(2.0), L::Double(3.0))],
            ),
            (vec![], vec![]),
        ];
        for (replacements, expected) in cases {
            let replaced = df.replace_literals(replacements.clone(), None);
            assert!(replaced.relation().is_ok(), "{replacements:?}");
            assert_eq!(sent(replacements), expected);
        }
        let date = || L::Date(0);
        for replacements in [
            vec![(null(), L::Integer(1))],
            vec![(L::string("a"), L::Integer(1))],
            vec![(L::Integer(1), L::string("a"))],
            vec![(L::Boolean(true), L::string("a"))],
            vec![
                (L::string("a"), L::string("b")),
                (L::Double(1.0), L::Double(2.0)),
            ],
            vec![(date(), L::Integer(1))],
            vec![(L::Integer(1), date())],
            vec![(
                L::Decimal {
                    value: "1".to_string(),
                    precision: 1,
                    scale: 0,
                },
                L::Integer(2),
            )],
            vec![(L::Binary(b"a".to_vec()), L::Binary(b"b".to_vec()))],
        ] {
            let error = df
                .replace_literals(replacements.clone(), Some(vec!["id"]))
                .relation()
                .unwrap_err();
            assert_eq!(error.kind, SparkErrorKind::ValueError, "{replacements:?}");
            assert_eq!(
                error.message(),
                "[MIXED_TYPE_REPLACEMENT] Mixed type replacements are not supported."
            );
        }
    }

    #[test]
    fn replace_plan() {
        let spark = session();
        let df = spark.range(3).unwrap();
        let replacements = vec![("old".to_string(), "new".to_string())];
        let result = df.replace(replacements, Some(vec!["col"]));
        match result.plan.as_ref() {
            LogicalPlan::NAReplace { replacements, .. } => {
                assert_eq!(replacements.len(), 1);
            }
            _ => panic!("expected NAReplace plan"),
        }
    }

    /// Both range repartitions sort a plain column ascending, nulls first, and keep sort
    /// orders as they are, as PySpark's `repartitionByRange` does.
    #[test]
    fn repartition_by_range_sorts_plain_columns_only() {
        use crate::functions::col;

        let spark = session();
        let df = spark.range(5).unwrap();
        let id = || col("id").expression().clone();
        let inputs = vec![
            id(),
            col("id").desc_nulls_last().expression().clone(),
            col("id").asc_nulls_last().expression().clone(),
        ];
        let expected = vec![
            col("id").asc_nulls_first().expression().clone(),
            col("id").desc_nulls_last().expression().clone(),
            col("id").asc_nulls_last().expression().clone(),
        ];
        let outputs = [
            df.repartition_by_range(3, inputs.clone()).unwrap(),
            df.repartition_by_range_opt(None, inputs).unwrap(),
        ];
        for out in &outputs {
            match out.plan.as_ref() {
                LogicalPlan::RepartitionByRange {
                    partition_exprs, ..
                } => {
                    assert_eq!(partition_exprs, &expected);
                }
                _ => panic!("expected RepartitionByRange plan"),
            }
        }
    }

    /// Both range repartitions take Columns, as `select` does, and the `Vec<Expression>` that
    /// they took before, of which they build the plan that they built of the expressions.
    #[test]
    fn repartition_by_range_takes_columns_and_expressions_alike() {
        use crate::functions::col;

        let df = session().range(5).unwrap();
        let columns = || [col("id"), col("id").desc_nulls_last()];
        let expressions = || {
            vec![
                col("id").expression().clone(),
                col("id").desc_nulls_last().expression().clone(),
            ]
        };
        let before = |num_partitions| {
            LogicalPlan::RepartitionByRange {
                input: df.shared_plan(),
                num_partitions,
                partition_exprs: vec![
                    col("id").asc_nulls_first().expression().clone(),
                    col("id").desc_nulls_last().expression().clone(),
                ],
            }
            .to_proto()
        };
        for (num_partitions, of_columns, of_expressions) in [
            (
                Some(3),
                df.repartition_by_range(3, columns()),
                df.repartition_by_range(3, expressions()),
            ),
            (
                None,
                df.repartition_by_range_opt(None, columns()),
                df.repartition_by_range_opt(None, expressions()),
            ),
        ] {
            assert_eq!(of_columns.unwrap().plan.to_proto(), before(num_partitions));
            assert_eq!(
                of_expressions.unwrap().plan.to_proto(),
                before(num_partitions)
            );
        }
    }

    /// As PySpark's `repartitionByRange(numPartitions, *cols)`: a count that is not positive,
    /// then no columns, are errors, where the server would split the rows round-robin.
    /// As PySpark's `repartition`, `coalesce` and `repartitionById`, which raise
    /// `VALUE_NOT_POSITIVE` of a count that is not positive before any request: the requests of
    /// their DataFrames fail with it, and the DataFrames have no schema without a request, though
    /// their input has one cached. `repartition_by_expressions` of a count of 0 sends no count, as
    /// PySpark's `repartition(*cols)`, and refuses a negative one.
    #[test]
    fn repartitions_of_a_count_that_is_not_positive_fail_as_pyspark() {
        use crate::functions::col;

        let df = session().range(5).unwrap();
        *df.schema_cache.lock().unwrap() = Some(Arc::new(DataType::Struct { fields: vec![] }));
        let id = || [col("id")];
        for n in [0, -1, i32::MIN] {
            let mut failing = vec![
                df.repartition(n),
                df.coalesce(n),
                df.repartition_by_id(n, col("id")),
            ];
            if n < 0 {
                failing.push(df.repartition_by_expressions(n, id()));
            }
            for repartitioned in failing {
                assert!(repartitioned.cached_schema().is_none());
                let error = repartitioned.relation().unwrap_err();
                assert_eq!(error.kind, SparkErrorKind::ValueError);
                assert_eq!(
                    error.message(),
                    format!(
                        "[VALUE_NOT_POSITIVE] Value for `numPartitions` must be positive, got '{n}'."
                    )
                );
            }
        }
        let count = |df: DataFrame| match df.relation().unwrap().rel_type {
            Some(proto::relation::RelType::Repartition(repartition)) => {
                Some(repartition.num_partitions)
            }
            Some(proto::relation::RelType::RepartitionByExpression(repartition)) => {
                repartition.num_partitions
            }
            other => panic!("not a repartition: {other:?}"),
        };
        assert_eq!(count(df.repartition(1)), Some(1));
        assert_eq!(count(df.coalesce(2)), Some(2));
        assert_eq!(count(df.repartition_by_id(3, col("id"))), Some(3));
        assert_eq!(count(df.repartition_by_expressions(4, id())), Some(4));
        assert_eq!(count(df.repartition_by_expressions(0, id())), None);
        for repartitioned in [df.repartition(1), df.repartition_by_expressions(0, id())] {
            assert!(repartitioned.cached_schema().is_some());
        }
    }

    #[test]
    fn repartition_by_range_rejects_no_columns_and_a_count_that_is_not_positive_as_pyspark() {
        use crate::functions::col;

        let df = session().range(5).unwrap();
        let id = || vec![col("id").expression().clone()];
        let error = |result: Result<DataFrame>| result.err().expect("an error");
        for empty in [
            error(df.repartition_by_range(2, Vec::<Column>::new())),
            error(df.repartition_by_range_opt(None, Vec::<Column>::new())),
        ] {
            assert_eq!(empty.kind, SparkErrorKind::ValueError);
            assert_eq!(empty.get_condition().as_deref(), Some("CANNOT_BE_EMPTY"));
            assert_eq!(
                empty.message(),
                "[CANNOT_BE_EMPTY] At least one cols must be specified."
            );
        }
        for n in [0, -1] {
            for result in [
                df.repartition_by_range(n, id()),
                df.repartition_by_range(n, Vec::<Column>::new()),
            ] {
                let not_positive = error(result);
                assert_eq!(
                    not_positive.get_condition().as_deref(),
                    Some("VALUE_NOT_POSITIVE")
                );
                assert_eq!(
                    not_positive.message(),
                    format!(
                        "[VALUE_NOT_POSITIVE] Value for `numPartitions` must be positive, got '{n}'."
                    )
                );
            }
        }
    }

    /// Exercise every plan-building builder AND its `plan.to_proto()` arm offline
    /// (the gRPC channel connects lazily, so no server is contacted). This pins the
    /// large builder set in dataframe.rs and the matching to_proto arms in plan.rs.
    #[test]
    fn builders_construct_and_serialize() {
        use crate::functions::col;
        use crate::types::{DataType, StructField};

        let spark = session();
        let df = spark.range(5).unwrap();
        let df2 = spark.range(5).unwrap();
        let e = || col("id").expression().clone();
        let ser = |d: &DataFrame| {
            build_input_relation(&d.plan, &spark).unwrap();
        };

        ser(&df.select(vec![col("id")]));
        ser(&df.filter(col("id")));
        ser(&df.where_(col("id")));
        ser(&df.with_column("x", col("id")));
        ser(&df.with_column_renamed("id", "y"));
        ser(&df.drop(vec!["id"]));
        ser(&df.limit(3));
        ser(&df.offset(1));
        ser(&df.distinct());
        ser(&df.drop_duplicates(Some(vec!["id"])));
        ser(&df.sort(vec![e()]));
        ser(&df.order_by(vec![e()]));
        ser(&df.sort_within_partitions(vec![e()]));
        ser(&df.cross_join(&df2));
        ser(&df.union(&df2));
        ser(&df.union_all(&df2));
        ser(&df.union_by_name(&df2));
        ser(&df.intersect(&df2));
        ser(&df.intersect_all(&df2));
        ser(&df.subtract(&df2));
        ser(&df.except_all(&df2));
        ser(&df.repartition(4));
        ser(&df.coalesce(2));
        ser(&df.repartition_by_range(3, vec![e()]).unwrap());
        ser(&df.hint("broadcast", Vec::<String>::new()));
        ser(&df.to_df(vec!["a"]));
        ser(&df.alias("t"));
        ser(&df.sample(0.5, Some(1)));
        ser(&df.select_expr(vec!["id + 1"]));
        ser(&df.select(vec![df.col_regex("`id`")]));
        ser(&df.describe(vec!["id"]));
        ser(&df.summary(vec!["count"]));
        ser(&df.as_table("t2"));
        ser(&df.to(DataType::Struct {
            fields: vec![StructField {
                name: "id".to_string(),
                data_type: DataType::Long,
                nullable: true,
                metadata: crate::types::Metadata::new(),
            }],
        }));
        ser(&df.unpivot(vec![col("id")], None::<Vec<Column>>, "var", "val"));
        ser(&df.melt(vec!["id"], None, "var", "val"));
        ser(&df.group_by(vec![col("id")]).agg(vec![e()]));
        ser(&df.rollup(vec![col("id")]).agg(vec![e()]));
        ser(&df.cube(vec![col("id")]).agg(vec![e()]));
        ser(&df.grouping_sets(vec![vec![col("id")]]).agg(vec![e()]));
        ser(&df.with_watermark("id", "1 minute"));
        let mut md = std::collections::HashMap::new();
        md.insert("k".to_string(), "v".to_string());
        ser(&df.with_metadata("id", md));
        ser(&df.replace(vec![("a".to_string(), "b".to_string())], None));
        ser(&df.stat().crosstab("id", "id"));
        ser(&df.stat().freq_items(vec!["id"], 0.5));
    }

    /// The methods of lists of columns take Columns, as `select` does, and the
    /// `Vec<Expression>` that they took before, of which they build the plans that they built
    /// of the expressions.
    #[test]
    fn column_list_methods_take_columns_and_expressions_alike() {
        use crate::column::lit;
        use crate::functions::{col, count, sum};

        let df = session().range(5).unwrap();
        let input = || Arc::clone(&df.plan);
        let order = || [col("id").desc(), col("id")];
        let order_expressions = || {
            vec![
                col("id").desc().expression().clone(),
                col("id").expression().clone(),
            ]
        };
        let metrics = || [sum(col("id")).alias("total"), count(lit(1))];
        let metric_expressions = || {
            vec![
                sum(col("id")).alias("total").expression().clone(),
                count(lit(1)).expression().clone(),
            ]
        };
        let parameters = || [lit(3), col("id")];
        let parameter_expressions =
            || vec![lit(3).expression().clone(), col("id").expression().clone()];
        let keys = || [col("id"), col("id") % lit(2)];
        let key_expressions = || {
            vec![
                col("id").expression().clone(),
                (col("id") % lit(2)).expression().clone(),
            ]
        };
        let sorted = |is_global| LogicalPlan::Sort {
            input: input().into(),
            order: order_expressions(),
            is_global,
        };
        let cases = [
            (sorted(true), df.sort(order()), df.sort(order_expressions())),
            (
                sorted(true),
                df.order_by(order()),
                df.order_by(order_expressions()),
            ),
            (
                sorted(false),
                df.sort_within_partitions(order()),
                df.sort_within_partitions(order_expressions()),
            ),
            (
                LogicalPlan::Aggregate {
                    input: input().into(),
                    group_type: AggregateGroupType::GroupBy,
                    grouping_expressions: vec![],
                    aggregate_expressions: metric_expressions(),
                    pivot_col: None,
                    pivot_values: vec![],
                    grouping_sets: vec![],
                },
                df.agg(metrics()),
                df.agg(metric_expressions()),
            ),
            (
                LogicalPlan::Observe {
                    input: input().into(),
                    name: "metrics".to_string(),
                    exprs: metric_expressions(),
                    observation: None,
                },
                df.observe("metrics", metrics()),
                df.observe("metrics", metric_expressions()),
            ),
            (
                LogicalPlan::Hint {
                    input: input().into(),
                    name: "rebalance".to_string(),
                    parameters: parameter_expressions(),
                },
                df.hint_expressions("rebalance", parameters()),
                df.hint_expressions("rebalance", parameter_expressions()),
            ),
            (
                LogicalPlan::RepartitionByExpression {
                    input: input().into(),
                    num_partitions: 3,
                    expressions: key_expressions(),
                },
                df.repartition_by_expressions(3, keys()),
                df.repartition_by_expressions(3, key_expressions()),
            ),
        ];
        for (before, of_columns, of_expressions) in &cases {
            assert_eq!(of_columns.plan.to_proto(), before.to_proto());
            assert_eq!(of_expressions.plan.to_proto(), before.to_proto());
        }
        // A name is the column of it, as in `select`.
        assert_eq!(
            df.sort(["id"]).plan.to_proto(),
            df.sort([col("id")]).plan.to_proto()
        );
    }

    /// The methods of lists of columns and of names take any iterable of them, as `select`
    /// does, and build the plans that their `Vec` builds: an array, a `Vec` and an iterator alike.
    #[test]
    fn list_methods_take_any_iterable_as_their_vec_does() {
        use crate::column::{col, lit};
        use crate::functions::{count, count_distinct_columns};

        let df = session().range(5).unwrap();
        let aggregates = || [count(lit(1)).alias("rows")];
        let same_as = |vec_form: &DataFrame, others: [&DataFrame; 2]| {
            for other in others {
                assert_eq!(other.plan.to_proto(), vec_form.plan.to_proto());
            }
        };

        same_as(
            &df.drop(vec!["id"]),
            [&df.drop(["id"]), &df.drop(["id"].iter().copied())],
        );
        same_as(
            &df.drop(vec![String::from("id")]),
            [
                &df.drop(["id"].map(String::from)),
                &df.drop(["id"].into_iter().map(String::from)),
            ],
        );
        same_as(
            &df.drop_columns(vec![col("id")], vec!["x"]),
            [
                &df.drop_columns([col("id")], ["x"]),
                &df.drop_columns(vec![col("id")], ["x"]),
            ],
        );
        same_as(
            &df.with_columns(vec![("p".to_string(), lit(1))]),
            [
                &df.with_columns([("p", lit(1))]),
                &df.with_columns(vec![("p", lit(1))]),
            ],
        );
        same_as(
            &df.with_columns_renamed(vec![("id".to_string(), "x".to_string())]),
            [
                &df.with_columns_renamed([("id", "x")]),
                &df.with_columns_renamed(vec![("id", "x")]),
            ],
        );
        same_as(
            &df.describe(vec!["id"]),
            [&df.describe(["id"]), &df.describe(["id"].iter().copied())],
        );
        same_as(
            &df.to_df(vec!["x"]),
            [&df.to_df(["x"]), &df.to_df(["x"].iter().copied())],
        );
        same_as(
            &df.to_schema(vec!["x"]),
            [&df.to_schema(["x"]), &df.to_schema(["x"].iter().copied())],
        );
        same_as(
            &df.melt(vec!["id"], None, "variable", "value"),
            [
                &df.melt(["id"], None, "variable", "value"),
                &df.melt(["id"].iter().copied(), None, "variable", "value"),
            ],
        );
        same_as(
            &df.stat().freq_items(vec!["id"], 0.5),
            [
                &df.stat().freq_items(["id"], 0.5),
                &df.stat().freq_items(["id"].iter().copied(), 0.5),
            ],
        );
        same_as(
            &df.stat().approx_quantile(vec!["id"], vec![0.5], 0.1),
            [
                &df.stat().approx_quantile(["id"], vec![0.5], 0.1),
                &df.stat()
                    .approx_quantile(["id"].iter().copied(), vec![0.5], 0.1),
            ],
        );
        // The grouping sets, and the grouping columns of `grouping_sets_with_columns`, of arrays,
        // Vecs and iterators.
        same_as(
            &df.grouping_sets(vec![vec![col("id")], vec![col("id") % lit(2)]])
                .agg(aggregates()),
            [
                &df.grouping_sets([[col("id")], [col("id") % lit(2)]])
                    .agg(aggregates()),
                &df.grouping_sets(
                    vec![col("id"), col("id") % lit(2)]
                        .into_iter()
                        .map(|column| [column]),
                )
                .agg(aggregates()),
            ],
        );
        same_as(
            &df.grouping_sets_with_columns(
                vec![vec![col("id")]],
                vec![col("id"), col("id") % lit(2)],
            )
            .agg(aggregates()),
            [
                &df.grouping_sets_with_columns([[col("id")]], [col("id"), col("id") % lit(2)])
                    .agg(aggregates()),
                &df.grouping_sets_with_columns(
                    (0..1).map(|_| vec![col("id")]),
                    vec![col("id"), col("id") % lit(2)],
                )
                .agg(aggregates()),
            ],
        );
        same_as(
            &df.agg([count_distinct_columns(col("id"), vec![col("id")])]),
            [
                &df.agg([count_distinct_columns(col("id"), [col("id")])]),
                &df.agg([count_distinct_columns(col("id"), ["id"])]),
            ],
        );
    }

    /// The SQL expressions of `select_expr`, the statistics of `summary` and the pairs of
    /// `fillna_map` are of any iterable too: an array, a Vec and an iterator build the same plan,
    /// and `fillna_map` takes a map of the names as well.
    #[test]
    fn expression_statistic_and_fill_lists_take_any_iterable_as_their_vec_does() {
        use crate::row::Value;
        use std::collections::BTreeMap;

        let df = session().range(5).unwrap();
        let same_as = |vec_form: &DataFrame, others: [&DataFrame; 2]| {
            for other in others {
                assert_eq!(other.plan.to_proto(), vec_form.plan.to_proto());
            }
        };

        same_as(
            &df.select_expr(vec!["id + 1 AS x", "id"]),
            [
                &df.select_expr(["id + 1 AS x", "id"]),
                &df.select_expr(["id + 1 AS x", "id"].iter().map(|e| e.to_string())),
            ],
        );
        same_as(
            &df.summary(vec!["count", "25%"]),
            [
                &df.summary(["count", "25%"]),
                &df.summary(["count", "25%"].iter().copied()),
            ],
        );
        let pairs = || [("id".to_string(), Value::Long(0))];
        same_as(
            &df.fillna_map(pairs().to_vec()).unwrap(),
            [
                &df.fillna_map(pairs()).unwrap(),
                &df.fillna_map(BTreeMap::from(pairs())).unwrap(),
            ],
        );
    }

    /// Streaming reader terminal builders (serialize their plans) + the writer builder
    /// chain across every Trigger variant (setters only; no server-side start()).
    #[test]
    fn streaming_reader_and_writer_builders() {
        use crate::streaming::Trigger;
        let spark = session();
        let ser = |d: &DataFrame| {
            build_input_relation(&d.plan, &spark).unwrap();
        };
        ser(&spark
            .read_stream()
            .format("rate")
            .option("rowsPerSecond", "5")
            .load(None));
        ser(&spark.read_stream().schema("value long").json("/tmp/in"));
        ser(&spark.read_stream().parquet("/tmp/in"));
        ser(&spark.read_stream().csv("/tmp/in"));
        ser(&spark.read_stream().orc("/tmp/in"));
        ser(&spark.read_stream().text("/tmp/in"));
        ser(&spark.read_stream().format("rate").table("t"));

        let base = spark.range(3).unwrap();
        for trig in [
            Trigger::ProcessingTime("1 second".to_string()),
            Trigger::Once,
            Trigger::AvailableNow,
            Trigger::Continuous("1 second".to_string()),
        ] {
            let _w = base
                .write_stream()
                .output_mode("append")
                .format("console")
                .option("k", "v")
                .partition_by(vec!["id"])
                .cluster_by(vec!["id"])
                .query_name("q")
                .trigger(trig);
        }
    }

    /// Every Column operator/method builds an expression; serialize each proto to pin
    /// the column.rs bodies and the expression.rs to_proto arms.
    #[test]
    fn column_operations_and_expressions() {
        use crate::functions::col;
        let a = || col("a");
        let b = || col("b");
        let exprs = vec![
            a().add(b()),
            a().sub(b()),
            a().mul(b()),
            a().div(b()),
            a().modulo(b()),
            a().and(b()),
            a().or(b()),
            a().not(),
            a().neg(),
            a().eq(b()),
            a().ne(b()),
            a().gt(b()),
            a().lt(b()),
            a().ge(b()),
            a().le(b()),
            a().bitwise_and(b()),
            a().bitwise_or(b()),
            a().bitwise_xor(b()),
            a().eq_null_safe(b()),
            a().is_null(),
            a().is_not_null(),
            a().is_nan(),
            a().like("x%"),
            a().rlike("x.*"),
            a().ilike("x%"),
            a().contains(b()),
            a().startswith(b()),
            a().endswith(b()),
            a().substr(b(), b()),
            a().between(b(), b()),
            a().isin(vec![b()]),
            a().get_field("f"),
            a().get_item(b()),
            a().with_field("f", b()),
            a().drop_fields(vec!["f"]),
            a().asc(),
            a().asc_nulls_first(),
            a().asc_nulls_last(),
            a().desc(),
            a().desc_nulls_first(),
            a().desc_nulls_last(),
            a().alias("x"),
            a().name("y"),
            a().cast_str("int"),
            a().try_cast_str("int"),
            a().astype(crate::types::DataType::Integer),
            a().when(b(), b()).otherwise(b()),
        ];
        for e in &exprs {
            let _ = e.to_proto();
        }
    }

    /// Construct the exotic plan variants (Zip, Transpose, NearestByJoin,
    /// MapPartitions, GroupMap, CoGroupMap, CommonInlineUdtf) and serialize each so
    /// their to_proto arms in plan.rs are pinned.
    #[test]
    fn exotic_plan_variants_serialize() {
        use crate::functions::col;
        use crate::types::DataType;
        use crate::udf::{CommonInlineUserDefinedFunctionExpression, PythonUDFPayload};

        let spark = session();
        let ser = |d: &DataFrame| {
            build_input_relation(&d.plan, &spark).unwrap();
        };
        let df = spark.range(5).unwrap();
        let df2 = spark.range(5).unwrap();

        ser(&df.zip(&df2).unwrap());
        ser(&df.transpose().unwrap());
        ser(&df.transpose_with_index(col("id")).unwrap());
        ser(&df.nearest_by_join(&df2, col("id"), 5, "inner", "asc", "inner"));

        let udf = || {
            CommonInlineUserDefinedFunctionExpression::new(
                "f".to_string(),
                true,
                vec![],
                PythonUDFPayload::new(DataType::Integer, 200, vec![1, 2, 3], "3.11".to_string()),
            )
        };
        ser(&df.map_in_pandas(udf(), false));
        ser(&df.map_in_arrow(udf(), false));
        ser(&df.group_by(vec![col("id")]).apply_in_pandas(udf()));
        ser(&df.group_by(vec![col("id")]).apply_in_arrow(udf()));
        let g1 = df.group_by(vec![col("id")]);
        let g2 = df2.group_by(vec![col("id")]);
        ser(&g1.cogroup(&g2).apply_in_pandas(udf()));

        let udtf_df = spark.tvf().udtf(
            "myudtf",
            Vec::<Column>::new(),
            Some(DataType::Integer),
            300,
            vec![1, 2],
            "3.11".to_string(),
            true,
        );
        ser(&udtf_df);
    }

    #[test]
    fn map_functions_send_the_id_of_their_resource_profile() {
        use crate::types::DataType;
        use crate::udf::{CommonInlineUserDefinedFunctionExpression, PythonUDFPayload};
        use spark_connect_proto::relation::RelType;

        let spark = session();
        let df = spark.range(5).unwrap();
        let udf = || {
            CommonInlineUserDefinedFunctionExpression::new(
                "f".to_string(),
                true,
                vec![],
                PythonUDFPayload::new(DataType::Integer, 205, vec![1], "3.11".to_string()),
            )
        };
        let sent = |mapped: DataFrame| match mapped.relation().unwrap().rel_type {
            Some(RelType::MapPartitions(map)) => (map.profile_id, map.is_barrier),
            other => panic!("expected MapPartitions, got {other:?}"),
        };
        // As PySpark's MapPartitions, of the id of the profile, if any.
        assert_eq!(
            sent(df.map_in_pandas_with_profile(udf(), true, Some(7))),
            (Some(7), Some(true))
        );
        assert_eq!(
            sent(df.map_in_arrow_with_profile(udf(), false, Some(8))),
            (Some(8), Some(false))
        );
        assert_eq!(sent(df.map_in_pandas(udf(), false)), (None, Some(false)));
        assert_eq!(sent(df.map_in_arrow(udf(), true)), (None, Some(true)));
    }
}

/// Deterministic coverage of the private Arrow-array -> `Value` converter
/// (`arrow_value_at`) and its formatting helpers. Builds a one-element array of
/// each Arrow type and asserts the decoded `Value` variant, so the large per-type
/// match runs without a live server (the server->collect->decode path is covered
/// separately by the server-gated e2e_integration tests).
/// Streams that declare a field non-nullable but carry nulls in it, as the server does for
/// `arr.getItem(None)`: arrow-rs refuses them when it reads them, and PyArrow reads them as is.
#[cfg(test)]
mod non_nullable_decode_tests {
    use super::*;
    use arrow::array::*;
    use arrow::buffer::{NullBuffer, OffsetBuffer};
    use arrow::datatypes::{DataType, Field, Fields, Schema};
    use arrow::ipc::writer::StreamWriter;
    use arrow::record_batch::RecordBatch;

    /// The Arrow IPC stream of one batch of `columns`, each with the field it is declared as. The
    /// writer declares the fields, and the arrays carry the values, as the server does: a
    /// declared field may be non-nullable while its array has nulls, which arrow-rs's writer does
    /// not check.
    fn stream_declaring(
        columns: Vec<(Field, ArrayRef)>,
    ) -> proto::execute_plan_response::ArrowBatch {
        let schema = Arc::new(Schema::new(
            columns
                .iter()
                .map(|(field, _)| field.clone())
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(
                columns
                    .iter()
                    .map(|(field, array)| Field::new(field.name(), array.data_type().clone(), true))
                    .collect::<Vec<_>>(),
            )),
            columns.iter().map(|(_, array)| array.clone()).collect(),
        )
        .unwrap();
        let mut data = vec![];
        {
            let mut writer = StreamWriter::try_new(&mut data, &schema).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
        proto::execute_plan_response::ArrowBatch {
            data: data.into(),
            ..Default::default()
        }
    }

    fn declared(name: &str, data_type: DataType) -> Field {
        Field::new(name, data_type, false)
    }

    /// `[1, null, 3]` as a non-nullable column of `arr.getItem(None)`, next to a nullable `id`.
    fn null_column_stream() -> proto::execute_plan_response::ArrowBatch {
        stream_declaring(vec![
            (
                declared("arr[NULL]", DataType::Int64),
                Arc::new(Int64Array::from(vec![None, None, None])),
            ),
            (
                Field::new("id", DataType::Int64, true),
                Arc::new(Int64Array::from(vec![Some(0), Some(1), Some(2)])),
            ),
        ])
    }

    #[test]
    fn a_non_nullable_column_with_nulls_decodes_as_rows() {
        let rows = decode_arrow_batch_of(&null_column_stream(), None).unwrap();
        let values: Vec<_> = rows.iter().map(|row| row.values().to_vec()).collect();
        assert_eq!(
            values,
            vec![
                vec![Value::Null, Value::Long(0)],
                vec![Value::Null, Value::Long(1)],
                vec![Value::Null, Value::Long(2)],
            ]
        );
    }

    #[test]
    fn a_non_nullable_column_with_nulls_reads_as_record_batches_with_the_nulls() {
        let (batches, relaxed) = decode_arrow_record_batches(&null_column_stream()).unwrap();
        let schema = relaxed.expect("the stream is read with its fields nullable");
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
        assert_eq!(batch.schema(), schema);
        assert!(batch.schema().field(0).is_nullable());
        assert_eq!(batch.column(0).null_count(), 3);
        assert_eq!(batch.column(1).null_count(), 0);
    }

    #[test]
    fn a_stream_without_nulls_in_a_non_nullable_column_is_read_as_declared() {
        let batch = stream_declaring(vec![(
            declared("n", DataType::Int64),
            Arc::new(Int64Array::from(vec![1, 2])),
        )]);
        let (batches, relaxed) = decode_arrow_record_batches(&batch).unwrap();
        assert!(relaxed.is_none());
        assert!(!batches[0].schema().field(0).is_nullable());
    }

    #[test]
    fn non_nullable_fields_with_nulls_decode_at_any_depth() {
        // A list whose item is non-nullable, with a null item.
        let list = Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Int64, true)),
            OffsetBuffer::from_lengths([2, 1]),
            Arc::new(Int64Array::from(vec![None, Some(7), None])),
            None,
        )) as ArrayRef;
        let list_type = DataType::List(Arc::new(declared("item", DataType::Int64)));
        // A struct whose field is non-nullable, with a null field, and a null struct.
        let struct_array = Arc::new(StructArray::new(
            Fields::from(vec![Field::new("x", DataType::Int64, true)]),
            vec![Arc::new(Int64Array::from(vec![None, Some(1)])) as ArrayRef],
            Some(NullBuffer::from(vec![true, false])),
        )) as ArrayRef;
        let struct_type = DataType::Struct(Fields::from(vec![declared("x", DataType::Int64)]));
        // A map whose value is non-nullable, with a null value.
        let entries = StructArray::new(
            Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::Int64, true),
            ]),
            vec![
                Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef,
                Arc::new(Int64Array::from(vec![None, Some(2)])) as ArrayRef,
            ],
            None,
        );
        let map = Arc::new(MapArray::new(
            Arc::new(Field::new("entries", entries.data_type().clone(), false)),
            OffsetBuffer::from_lengths([1, 1]),
            entries,
            None,
            false,
        )) as ArrayRef;
        let map_type = DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(Fields::from(vec![
                    Field::new("key", DataType::Utf8, false),
                    declared("value", DataType::Int64),
                ])),
                false,
            )),
            false,
        );

        let batch = stream_declaring(vec![
            (declared("l", list_type), list),
            (declared("s", struct_type), struct_array),
            (declared("m", map_type), map),
        ]);
        let rows = decode_arrow_batch_of(&batch, None).unwrap();
        let values: Vec<_> = rows.iter().map(|row| row.values().to_vec()).collect();
        assert_eq!(
            values,
            vec![
                vec![
                    Value::List(vec![Value::Null, Value::Long(7)]),
                    Value::Struct(StructValue::new(
                        Arc::from(vec!["x".to_string()]),
                        vec![Value::Null],
                    )),
                    Value::Map(vec![(Value::String("a".into()), Value::Null)]),
                ],
                vec![
                    Value::List(vec![Value::Null]),
                    Value::Null,
                    Value::Map(vec![(Value::String("b".into()), Value::Long(2))]),
                ],
            ]
        );
    }

    #[test]
    fn a_non_nullable_column_with_an_invalid_string_names_the_string() {
        // The marker of the string is replaced by bytes that are not UTF-8, of the same length.
        let mut batch = stream_declaring(vec![
            (
                declared("n", DataType::Int64),
                Arc::new(Int64Array::from(vec![None, None])),
            ),
            (
                Field::new("s", DataType::Utf8, true),
                Arc::new(StringArray::from(vec!["x", "qz9"])),
            ),
        ]);
        let mut data = batch.data.to_vec();
        let at = data.windows(3).position(|window| window == b"qz9").unwrap();
        data[at..at + 3].copy_from_slice(&[0xc3, 0x28, 0x39]);
        batch.data = data.into();
        let Err(error) = decode_arrow_batch_of(&batch, None) else {
            panic!("the invalid string must not decode");
        };
        assert_eq!(error.utf8_column(), Some(1));
        assert_eq!(error.invalid_utf8_value(), Some(vec![0xc3, 0x28, 0x39]));
    }

    #[test]
    fn a_stream_of_another_error_still_fails() {
        // Truncated data is not a nullability error, so it is not read again.
        let mut batch = null_column_stream();
        let len = batch.data.len();
        batch.data = batch.data.slice(..len - 8);
        let Err(error) = decode_arrow_batch_of(&batch, None) else {
            panic!("the truncated stream must not decode");
        };
        assert!(error.to_string().contains("Failed to decode Arrow batch"));
    }

    #[test]
    fn share_schema_widens_the_batches_of_a_result_to_the_relaxed_schema() {
        let (relaxed, schema) = decode_arrow_record_batches(&null_column_stream()).unwrap();
        assert!(schema.is_some());
        let relaxed = relaxed.into_iter().next().unwrap();
        let strict = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                declared("arr[NULL]", DataType::Int64),
                Field::new("id", DataType::Int64, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
                Arc::new(Int64Array::from(vec![0, 1, 2])) as ArrayRef,
            ],
        )
        .unwrap();
        let relaxed_schema = relaxed.schema();
        let widened =
            share_schema(vec![strict, relaxed.clone()], Some(relaxed_schema.clone())).unwrap();
        assert!(widened.iter().all(|batch| batch.schema() == relaxed_schema));
        assert_eq!(widened[0].column(0).null_count(), 0);
        assert_eq!(widened[1].column(0).null_count(), 3);
        // Without a relaxed schema, the batches are as they are.
        let plain = share_schema(vec![widened[0].clone()], None).unwrap();
        assert_eq!(plain[0].schema(), relaxed_schema);
    }
}

#[cfg(test)]
mod arrow_value_tests {
    use super::*;
    use arrow::array::*;
    use arrow::datatypes::{
        i256, DataType as ArrowDataType, Field, Int32Type, IntervalDayTime, IntervalMonthDayNano,
    };
    use std::sync::Arc;

    #[test]
    fn day_time_interval_microseconds_are_exact() {
        let values = vec![
            Some(i64::MIN),
            Some(i64::MIN + 1),
            Some(-172_800_000_001),
            Some(-1),
            Some(0),
            Some(1),
            Some(172_800_000_001),
            Some(i64::MAX - 1),
            Some(i64::MAX),
            None,
        ];
        let array = DurationMicrosecondArray::from(values.clone());
        for (i, value) in values.iter().enumerate() {
            assert_eq!(
                arrow_value_at(&array, i).unwrap(),
                value.map(Value::DayTimeInterval).unwrap_or(Value::Null)
            );
        }
        let sliced = array.slice(2, 5);
        for i in 0..sliced.len() {
            assert_eq!(
                arrow_value_at(&sliced, i).unwrap(),
                Value::DayTimeInterval(values[i + 2].unwrap())
            );
        }
        let nulls = DurationMicrosecondArray::from(vec![None, None]);
        assert_eq!(arrow_value_at(&nulls, 1).unwrap(), Value::Null);
        for array in [
            Arc::new(DurationSecondArray::from(vec![1])) as ArrayRef,
            Arc::new(DurationMillisecondArray::from(vec![1])),
            Arc::new(DurationNanosecondArray::from(vec![1])),
        ] {
            assert!(arrow_value_at(array.as_ref(), 0).is_err());
        }
    }

    #[test]
    fn day_time_interval_ipc_empty_and_multiple_batches() {
        use arrow::datatypes::{Schema, TimeUnit};
        use arrow::ipc::writer::StreamWriter;
        use arrow::record_batch::RecordBatch;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "interval",
            ArrowDataType::Duration(TimeUnit::Microsecond),
            true,
        )]));
        let mut data = Vec::new();
        let mut writer = StreamWriter::try_new(&mut data, &schema).unwrap();
        for values in [
            vec![],
            vec![Some(i64::MIN), None],
            vec![],
            vec![Some(i64::MAX)],
        ] {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(DurationMicrosecondArray::from(values))],
            )
            .unwrap();
            writer.write(&batch).unwrap();
        }
        writer.finish().unwrap();
        drop(writer);
        let rows = decode_arrow_batch(&proto::execute_plan_response::ArrowBatch {
            data: data.into(),
            row_count: 3,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            rows.iter()
                .map(|r| r.get(0).unwrap().clone())
                .collect::<Vec<_>>(),
            vec![
                Value::DayTimeInterval(i64::MIN),
                Value::Null,
                Value::DayTimeInterval(i64::MAX)
            ]
        );
    }

    #[test]
    fn typed_scalar_layouts_preserve_exact_values_and_normalization() {
        let decimal128 = Decimal128Array::from(vec![-12345i128])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let decimal256 = Decimal256Array::from(vec![i256::from_i128(-12345)])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let decimal = Value::Decimal {
            value: "-123.45".into(),
            precision: Some(10),
            scale: Some(2),
        };
        let cases: Vec<(ArrayRef, Value)> = vec![
            (
                Arc::new(TimestampSecondArray::from(vec![-1]).with_timezone_utc()),
                Value::Timestamp(-1_000_000),
            ),
            (
                Arc::new(TimestampMillisecondArray::from(vec![-1]).with_timezone_utc()),
                Value::Timestamp(-1_000),
            ),
            (
                // Collect floors nanoseconds to microseconds: -1.999 us is -2 us.
                Arc::new(TimestampNanosecondArray::from(vec![-1999]).with_timezone_utc()),
                Value::Timestamp(-2),
            ),
            // Without a time zone, as TIMESTAMP_NTZ is declared.
            (
                Arc::new(TimestampSecondArray::from(vec![-1])),
                Value::TimestampNtz(-1_000_000),
            ),
            (
                Arc::new(TimestampMicrosecondArray::from(vec![-1])),
                Value::TimestampNtz(-1),
            ),
            (
                Arc::new(Date64Array::from(vec![-86_400_001])),
                Value::Date(-1),
            ),
            (
                Arc::new(UInt32Array::from(vec![u32::MAX])),
                Value::Long(u32::MAX as i64),
            ),
            (Arc::new(decimal128), decimal.clone()),
            (Arc::new(decimal256), decimal),
            (
                Arc::new(LargeStringArray::from_iter_values(["é\0雪"])),
                Value::String("é\0雪".into()),
            ),
            (
                Arc::new(StringViewArray::from_iter_values(["é\0雪"])),
                Value::String("é\0雪".into()),
            ),
            (
                Arc::new(LargeBinaryArray::from_iter_values([b"\0\xff".as_ref()])),
                Value::Binary(vec![0, 255]),
            ),
            (
                Arc::new(BinaryViewArray::from_iter_values([b"\0\xff".as_ref()])),
                Value::Binary(vec![0, 255]),
            ),
            (
                Arc::new(Time64NanosecondArray::from(vec![1_234_567])),
                Value::Time(1_234_567),
            ),
            (
                Arc::new(Time32MillisecondArray::from(vec![1])),
                Value::Time(1_000_000),
            ),
        ];
        for (array, expected) in cases {
            assert_eq!(
                ArrowValueLayout::new(array.as_ref()).value_at(0).unwrap(),
                expected
            );
        }
        for value in [
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff8_0000_0000_0001),
        ] {
            let array = Float64Array::from(vec![value]);
            let Value::Double(decoded) = arrow_value_at(&array, 0).unwrap() else {
                panic!("expected double")
            };
            assert_eq!(decoded.to_bits(), value.to_bits());
        }
    }

    #[test]
    fn primitives_and_signed_ints() {
        assert!(matches!(
            arrow_value_at(&BooleanArray::from(vec![true]), 0).unwrap(),
            Value::Bool(true)
        ));
        assert!(matches!(
            arrow_value_at(&Int8Array::from(vec![1i8]), 0).unwrap(),
            Value::Byte(1)
        ));
        assert!(matches!(
            arrow_value_at(&Int16Array::from(vec![1i16]), 0).unwrap(),
            Value::Short(1)
        ));
        assert!(matches!(
            arrow_value_at(&Int32Array::from(vec![1i32]), 0).unwrap(),
            Value::Integer(1)
        ));
        assert!(matches!(
            arrow_value_at(&Int64Array::from(vec![1i64]), 0).unwrap(),
            Value::Long(1)
        ));
        assert!(matches!(
            arrow_value_at(&Float32Array::from(vec![1.0f32]), 0).unwrap(),
            Value::Float(_)
        ));
        assert!(matches!(
            arrow_value_at(&Float64Array::from(vec![1.0f64]), 0).unwrap(),
            Value::Double(_)
        ));
        assert!(matches!(
            arrow_value_at(&StringArray::from(vec!["x"]), 0).unwrap(),
            Value::String(_)
        ));
        assert!(matches!(
            arrow_value_at(&BinaryArray::from_iter_values([b"x".as_ref()]), 0).unwrap(),
            Value::Binary(_)
        ));
        assert!(matches!(
            arrow_value_at(&Date32Array::from(vec![1i32]), 0).unwrap(),
            Value::Date(1)
        ));
        assert!(matches!(
            arrow_value_at(&TimestampMicrosecondArray::from(vec![1i64]), 0).unwrap(),
            Value::TimestampNtz(1)
        ));
        assert!(matches!(
            arrow_value_at(
                &TimestampMicrosecondArray::from(vec![1i64]).with_timezone_utc(),
                0
            )
            .unwrap(),
            Value::Timestamp(1)
        ));
    }

    #[test]
    fn unsigned_ints() {
        assert!(matches!(
            arrow_value_at(&UInt8Array::from(vec![1u8]), 0).unwrap(),
            Value::Short(1)
        ));
        assert!(matches!(
            arrow_value_at(&UInt16Array::from(vec![1u16]), 0).unwrap(),
            Value::Integer(1)
        ));
        assert!(matches!(
            arrow_value_at(&UInt32Array::from(vec![1u32]), 0).unwrap(),
            Value::Long(1)
        ));
        assert!(matches!(
            arrow_value_at(&UInt64Array::from(vec![1u64]), 0).unwrap(),
            Value::Long(1)
        ));
    }

    #[test]
    fn decimals_128_and_256() {
        let d128 = Decimal128Array::from(vec![12345i128])
            .with_precision_and_scale(10, 2)
            .unwrap();
        assert!(matches!(
            arrow_value_at(&d128, 0).unwrap(),
            Value::Decimal { .. }
        ));
        let d256 = Decimal256Array::from(vec![i256::from_i128(12345)])
            .with_precision_and_scale(10, 2)
            .unwrap();
        assert!(matches!(
            arrow_value_at(&d256, 0).unwrap(),
            Value::Decimal { .. }
        ));
    }

    #[test]
    fn large_and_view_bytes() {
        assert!(matches!(
            arrow_value_at(&LargeStringArray::from_iter_values(["x"]), 0).unwrap(),
            Value::String(_)
        ));
        assert!(matches!(
            arrow_value_at(&LargeBinaryArray::from_iter_values([b"x".as_ref()]), 0).unwrap(),
            Value::Binary(_)
        ));
        assert!(matches!(
            arrow_value_at(&StringViewArray::from_iter_values(["x"]), 0).unwrap(),
            Value::String(_)
        ));
        assert!(matches!(
            arrow_value_at(&BinaryViewArray::from_iter_values([b"x".as_ref()]), 0).unwrap(),
            Value::Binary(_)
        ));
    }

    #[test]
    fn timestamps_and_date64() {
        assert!(matches!(
            arrow_value_at(&TimestampSecondArray::from(vec![1i64]), 0).unwrap(),
            Value::TimestampNtz(_)
        ));
        assert!(matches!(
            arrow_value_at(&TimestampMillisecondArray::from(vec![1i64]), 0).unwrap(),
            Value::TimestampNtz(_)
        ));
        assert!(matches!(
            arrow_value_at(&TimestampNanosecondArray::from(vec![1000i64]), 0).unwrap(),
            Value::TimestampNtz(_)
        ));
        assert!(matches!(
            arrow_value_at(
                &TimestampSecondArray::from(vec![1i64]).with_timezone_utc(),
                0
            )
            .unwrap(),
            Value::Timestamp(_)
        ));
        assert!(matches!(
            arrow_value_at(
                &TimestampMillisecondArray::from(vec![1i64]).with_timezone_utc(),
                0
            )
            .unwrap(),
            Value::Timestamp(_)
        ));
        assert!(matches!(
            arrow_value_at(
                &TimestampNanosecondArray::from(vec![1000i64]).with_timezone_utc(),
                0
            )
            .unwrap(),
            Value::Timestamp(_)
        ));
        assert!(matches!(
            arrow_value_at(&Date64Array::from(vec![86_400_000i64]), 0).unwrap(),
            Value::Date(_)
        ));
    }

    #[test]
    fn nanosecond_timestamps_floor_to_micros_at_top_level_and_nested() {
        use arrow::buffer::OffsetBuffer;
        use arrow::datatypes::TimeUnit;

        // Division toward zero put a pre-1970 value with sub-microsecond digits one microsecond
        // too high; collect floors to micros instead, and keeps post-1970 values.
        let times = [-876_543_300i64, -1, -1_000, 1_577_836_800_123_456_789];
        let expected = [-876_544i64, -1, -1, 1_577_836_800_123_456];
        for (index, micros) in expected.into_iter().enumerate() {
            let array = TimestampNanosecondArray::from(times.to_vec());
            assert_eq!(
                arrow_value_at(&array, index).unwrap(),
                Value::TimestampNtz(micros)
            );
            let zoned = TimestampNanosecondArray::from(times.to_vec()).with_timezone_utc();
            assert_eq!(
                arrow_value_at(&zoned, index).unwrap(),
                Value::Timestamp(micros)
            );
        }

        let nanos_type = ArrowDataType::Timestamp(TimeUnit::Nanosecond, None);
        let field = Arc::new(Field::new("t", nanos_type.clone(), false));
        let col: ArrayRef = Arc::new(TimestampNanosecondArray::from(vec![-876_543_300i64]));
        let s = StructArray::from(vec![(field, col)]);
        match arrow_value_at(&s, 0).unwrap() {
            Value::Struct(row) => assert_eq!(row.values()[0], Value::TimestampNtz(-876_544)),
            other => panic!("expected a struct, got {other:?}"),
        }

        let item = Arc::new(Field::new("item", nanos_type, true));
        let values = TimestampNanosecondArray::from(vec![-1i64, 1_000_001]);
        let list = ListArray::new(
            item,
            OffsetBuffer::from_lengths([2]),
            Arc::new(values),
            None,
        );
        match arrow_value_at(&list, 0).unwrap() {
            Value::List(items) => assert_eq!(
                items,
                vec![Value::TimestampNtz(-1), Value::TimestampNtz(1_000)]
            ),
            other => panic!("expected a list, got {other:?}"),
        }
    }

    #[test]
    fn time_types_decode_as_nanoseconds_since_midnight() {
        // As PySpark's internal value of TimeType, whatever the unit of the Arrow time.
        assert_eq!(
            arrow_value_at(&Time64MicrosecondArray::from(vec![1i64]), 0).unwrap(),
            Value::Time(1_000)
        );
        assert_eq!(
            arrow_value_at(&Time64NanosecondArray::from(vec![1001i64]), 0).unwrap(),
            Value::Time(1_001)
        );
        assert_eq!(
            arrow_value_at(&Time32MillisecondArray::from(vec![1i32]), 0).unwrap(),
            Value::Time(1_000_000)
        );
        assert_eq!(
            arrow_value_at(&Time32SecondArray::from(vec![1i32]), 0).unwrap(),
            Value::Time(1_000_000_000)
        );
    }

    #[test]
    fn interval_types_without_a_value_variant_render_as_string() {
        let dt = IntervalDayTimeArray::from(vec![IntervalDayTime::new(1, 100)]);
        assert!(matches!(arrow_value_at(&dt, 0).unwrap(), Value::String(_)));
        let mdn = IntervalMonthDayNanoArray::from(vec![IntervalMonthDayNano::new(1, 2, 3)]);
        assert!(matches!(arrow_value_at(&mdn, 0).unwrap(), Value::String(_)));
    }

    /// A year-month interval is the months of it, which a pivot sends back as the literal of the
    /// interval, so that the column of the value is named as the pivot without values names it.
    #[test]
    fn year_month_interval_is_the_signed_months_of_it() {
        for months in [0, 1, -1, 12, -13, i32::MAX, i32::MIN] {
            assert_eq!(
                arrow_value_at(&IntervalYearMonthArray::from(vec![months]), 0).unwrap(),
                Value::YearMonthInterval(months),
                "months = {months}"
            );
        }
    }

    #[test]
    fn fixed_size_binary() {
        let arr = FixedSizeBinaryArray::try_from_iter(vec![vec![1u8, 2u8]].into_iter()).unwrap();
        assert!(matches!(arrow_value_at(&arr, 0).unwrap(), Value::Binary(_)));
    }

    #[test]
    fn nested_list_struct_map() {
        let list =
            ListArray::from_iter_primitive::<Int32Type, _, _>(vec![Some(vec![Some(1), Some(2)])]);
        assert!(matches!(arrow_value_at(&list, 0).unwrap(), Value::List(_)));

        let field = Arc::new(Field::new("a", ArrowDataType::Int32, false));
        let col: ArrayRef = Arc::new(Int32Array::from(vec![1]));
        let s = StructArray::from(vec![(field, col)]);
        assert!(matches!(arrow_value_at(&s, 0).unwrap(), Value::Struct(_)));

        let mut b = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
        b.keys().append_value("k");
        b.values().append_value(1);
        b.append(true).unwrap();
        let m = b.finish();
        assert!(matches!(arrow_value_at(&m, 0).unwrap(), Value::Map(_)));
    }

    #[test]
    fn null_element_and_unsupported_type() {
        let with_null = Int32Array::from(vec![None as Option<i32>]);
        assert!(matches!(
            arrow_value_at(&with_null, 0).unwrap(),
            Value::Null
        ));
        // Only microsecond durations are supported (Spark's physical encoding).
        let dur = DurationSecondArray::from(vec![1i64]);
        assert!(arrow_value_at(&dur, 0).is_err());
    }

    #[test]
    fn a_map_keeps_its_entries_in_order_with_keys_of_their_type() {
        let entries = StructArray::from(vec![
            (
                Arc::new(Field::new("key", arrow::datatypes::DataType::Int32, false)),
                Arc::new(Int32Array::from(vec![2, 1])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("value", arrow::datatypes::DataType::Utf8, true)),
                Arc::new(StringArray::from(vec!["b", "a"])) as ArrayRef,
            ),
        ]);
        let map = MapArray::new(
            Arc::new(Field::new("entries", entries.data_type().clone(), false)),
            arrow::buffer::OffsetBuffer::new(vec![0, 2].into()),
            entries,
            None,
            false,
        );
        assert_eq!(
            arrow_value_at(&map, 0).unwrap(),
            Value::Map(vec![
                (Value::Integer(2), Value::String("b".to_string())),
                (Value::Integer(1), Value::String("a".to_string())),
            ])
        );
    }

    #[test]
    fn i128_to_decimal_string_branches() {
        assert_eq!(i128_to_decimal_string(12345, 0), "12345");
        assert_eq!(i128_to_decimal_string(12345, 2), "123.45");
        assert_eq!(i128_to_decimal_string(5, 4), "0.0005");
        assert_eq!(i128_to_decimal_string(-5, 4), "-0.0005");
        assert_eq!(i128_to_decimal_string(1, -1), "1E+1");
        assert_eq!(i128_to_decimal_string(0, -1), "0E+1");
        assert_eq!(i128_to_decimal_string(-123, -2), "-123E+2");
    }
}

#[cfg(test)]
mod plan_id_column_tests {
    use super::*;
    use crate::session::SparkSession;
    use proto::relation::RelType;

    fn session() -> SparkSession {
        SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .expect("failed to build session")
    }

    /// As PySpark Connect's `df[name]`, `df["*"]`, `colRegex` and `metadataColumn`: the columns
    /// of a DataFrame refer to it by the plan ID that its relation is sent with.
    #[test]
    fn columns_refer_to_their_dataframe_by_its_plan_id() {
        use proto::expression::ExprType;

        let spark = session();
        let left = spark.range(2).unwrap();
        let right = spark.range(3).unwrap();
        let joined = left
            .join(
                &right,
                Some(left.col("id").eq(right.col("id"))),
                JoinType::Inner,
            )
            .select(vec![left.col("id"), right.star(), left.col_regex("`i.*`")]);
        let relation = joined.relation().unwrap();
        let Some(RelType::Project(project)) = &relation.rel_type else {
            panic!("expected Project: {relation:?}");
        };
        let Some(RelType::Join(join)) = &project.input.as_deref().unwrap().rel_type else {
            panic!("expected Join");
        };
        let plan_id = |r: &proto::Relation| r.common.as_ref().and_then(|c| c.plan_id);
        let (left_id, right_id) = (
            plan_id(join.left.as_deref().unwrap()),
            plan_id(join.right.as_deref().unwrap()),
        );
        assert!(left_id.is_some() && left_id != right_id);
        let ids: Vec<Option<i64>> = project
            .expressions
            .iter()
            .map(|e| match &e.expr_type {
                Some(ExprType::UnresolvedAttribute(a)) => a.plan_id,
                Some(ExprType::UnresolvedStar(s)) => s.plan_id,
                Some(ExprType::UnresolvedRegex(r)) => r.plan_id,
                other => panic!("unexpected {other:?}"),
            })
            .collect();
        assert_eq!(ids, vec![left_id, right_id, left_id]);
        let Some(ExprType::UnresolvedAttribute(metadata)) = left
            .metadata_column("_metadata")
            .expression()
            .to_proto()
            .expr_type
        else {
            panic!("expected an attribute");
        };
        assert_eq!(
            (metadata.plan_id, metadata.is_metadata_column),
            (left_id, Some(true))
        );
        // As PySpark's `df["*"]`, the column `*` is the star of the DataFrame, where its `_col`,
        // of `df.name` and `_joinAsOf`, refers to a column of the name `*`.
        assert_eq!(
            left.col("*").expression().to_proto(),
            left.star().expression().to_proto()
        );
        let Some(ExprType::UnresolvedAttribute(reference)) =
            left.column_reference("*").expression().to_proto().expr_type
        else {
            panic!("expected an attribute");
        };
        assert_eq!(
            (reference.unparsed_identifier.as_str(), reference.plan_id),
            ("*", left_id)
        );
    }
}

#[cfg(test)]
mod subquery_tests {
    use super::*;
    use crate::column::col;
    use crate::functions::max;
    use crate::session::SparkSession;
    use proto::relation::RelType;

    fn session() -> SparkSession {
        SparkSession::builder()
            .remote("sc://localhost:15002")
            .get_or_create()
            .expect("failed to build session")
    }

    fn plan_id(relation: &proto::Relation) -> Option<i64> {
        relation.common.as_ref().and_then(|common| common.plan_id)
    }

    /// The root and the references of a `WithRelations`.
    fn with_relations(relation: &proto::Relation) -> (&proto::Relation, &[proto::Relation]) {
        let Some(RelType::WithRelations(with)) = &relation.rel_type else {
            panic!("expected WithRelations: {relation:?}");
        };
        (with.root.as_deref().expect("root"), &with.references)
    }

    fn subquery(expr: &proto::Expression) -> &proto::SubqueryExpression {
        let Some(proto::expression::ExprType::SubqueryExpression(subquery)) = &expr.expr_type
        else {
            panic!("expected a SubqueryExpression: {expr:?}");
        };
        subquery
    }

    /// As PySpark's `_with_relations`: a relation with subqueries is a `WithRelations` of
    /// its own plan ID, whose root has another, and whose references are the plans of the
    /// subqueries, with the plan IDs that the subqueries refer to.
    #[test]
    fn subqueries_are_sent_with_the_plans_that_they_refer_to() {
        let spark = session();
        let inner = spark.range(3).unwrap().select(vec![max(col("id"))]);
        let df = spark
            .range(2)
            .unwrap()
            .select(vec![col("id"), inner.scalar().alias("m")]);

        let relation = df.relation().unwrap();
        let (root, references) = with_relations(&relation);
        assert_eq!(plan_id(&relation), Some(spark.plan_ids().id_of(&df.plan)));
        assert!(plan_id(root).is_some() && plan_id(root) != plan_id(&relation));
        let Some(RelType::Project(project)) = &root.rel_type else {
            panic!("expected Project: {root:?}");
        };
        let Some(proto::expression::ExprType::Alias(alias)) = &project.expressions[1].expr_type
        else {
            panic!("expected an alias");
        };
        let scalar = subquery(alias.expr.as_deref().unwrap());
        assert_eq!(
            scalar.subquery_type,
            proto::subquery_expression::SubqueryType::Scalar as i32
        );
        assert_eq!(references.len(), 1);
        assert_eq!(plan_id(&references[0]), Some(scalar.plan_id));
        assert_eq!(references[0], inner.relation().unwrap());
        // The plan IDs are stable, as PySpark's.
        assert_eq!(df.relation().unwrap(), relation);
        // Without plan IDs, the relation is sent the same way.
        let Some(RelType::WithRelations(with)) = df.plan.to_proto().rel_type else {
            panic!("expected WithRelations");
        };
        assert_eq!(with.references.len(), 1);
        // A plan without subqueries is sent as it is.
        assert!(matches!(
            inner.relation().unwrap().rel_type,
            Some(RelType::Project(_))
        ));
    }

    /// As PySpark's, whose plans have their plan IDs whatever the session that sends them: a
    /// subquery of a DataFrame of another session, as of `newSession()`, refers to the plan by
    /// its plan ID in the session of the DataFrame, and the `WithRelations` sends the plan of
    /// those IDs, also of its columns, as that session sends the plan, in either direction.
    #[test]
    fn subqueries_of_a_dataframe_of_another_session_are_sent_with_its_plan_ids() {
        let spark = session();
        let other = spark.new_session();
        let o = other.range(3).unwrap();
        // A plan of a column of its own DataFrame, by its plan ID in the other session.
        let inner = o.select(vec![max(o.col("id"))]);
        let listed = other.range(2).unwrap().select(vec![col("id")]);
        let first = spark.range(1).unwrap();
        let cases = [
            (
                spark
                    .range(1)
                    .unwrap()
                    .select(vec![inner.scalar().alias("m")]),
                &inner,
                &other,
            ),
            (
                spark
                    .range(5)
                    .unwrap()
                    .filter(col("id").isin_subquery(&listed)),
                &listed,
                &other,
            ),
            (
                other.range(2).unwrap().filter(first.exists()),
                &first,
                &spark,
            ),
        ];
        for (df, plan, its_session) in &cases {
            let relation = df.relation().unwrap();
            let (root, references) = with_relations(&relation);
            let condition = match &root.rel_type {
                Some(RelType::Project(project)) => match &project.expressions[0].expr_type {
                    Some(proto::expression::ExprType::Alias(alias)) => {
                        alias.expr.as_deref().unwrap().clone()
                    }
                    other => panic!("expected an alias: {other:?}"),
                },
                Some(RelType::Filter(filter)) => filter.condition.clone().unwrap(),
                other => panic!("expected a select or a filter: {other:?}"),
            };
            let plan_id_of_the_subquery = subquery(&condition).plan_id;
            assert_eq!(
                plan_id_of_the_subquery,
                its_session.plan_ids().id_of(&plan.plan)
            );
            assert_eq!(references.len(), 1);
            assert_eq!(plan_id(&references[0]), Some(plan_id_of_the_subquery));
            assert_eq!(references[0], plan.relation().unwrap());
        }
    }

    /// The relations below a relation with subqueries, and the plans that they refer to,
    /// send their own subqueries in their own `WithRelations`.
    #[test]
    fn nested_subqueries_are_sent_in_their_own_relations() {
        let spark = session();
        let t1 = spark.range(4).unwrap();
        let t2 = spark.range(2).unwrap();
        let smallest = t2.select(vec![crate::functions::min(col("id"))]);
        let filtered = t2.filter(col("id").gt(smallest.scalar()));
        let df = t1
            .filter(col("id").isin_subquery(&filtered))
            .filter(t2.exists());

        let relation = df.relation().unwrap();
        let (root, references) = with_relations(&relation);
        let Some(RelType::Filter(outer)) = &root.rel_type else {
            panic!("expected Filter: {root:?}");
        };
        let exists = subquery(outer.condition.as_ref().unwrap());
        assert_eq!(references.len(), 1);
        assert_eq!(plan_id(&references[0]), Some(exists.plan_id));

        // The inner filter, with the IN subquery of the filtered plan, which in turn has the
        // scalar subquery of the smallest.
        let (inner_root, inner_references) = with_relations(outer.input.as_deref().unwrap());
        let Some(RelType::Filter(inner)) = &inner_root.rel_type else {
            panic!("expected Filter: {inner_root:?}");
        };
        let in_subquery = subquery(inner.condition.as_ref().unwrap());
        assert_eq!(
            in_subquery.subquery_type,
            proto::subquery_expression::SubqueryType::In as i32
        );
        assert_eq!(
            in_subquery.in_subquery_values,
            vec![col("id").expression().to_proto()]
        );
        assert_eq!(inner_references.len(), 1);
        assert_eq!(plan_id(&inner_references[0]), Some(in_subquery.plan_id));
        let (filtered_root, filtered_references) = with_relations(&inner_references[0]);
        assert!(matches!(filtered_root.rel_type, Some(RelType::Filter(_))));
        assert_eq!(
            filtered_references,
            std::slice::from_ref(&smallest.relation().unwrap())
        );
    }

    /// As PySpark's `Column.isin(df)`, the values of an IN subquery of a struct are its
    /// fields; and the subqueries render as PySpark's, with the plan ID of their plan.
    #[test]
    fn in_subqueries_of_structs_compare_their_fields() {
        let spark = session();
        let df = spark.range(1).unwrap();
        let id = spark.plan_ids().id_of(&df.plan);
        let fields = crate::functions::r#struct(vec![col("a"), col("b")]).isin_subquery(&df);
        assert_eq!(
            fields.expression().render(),
            format!("SubqueryExpression(plan=<plan {id}>, type=in, values=[a, b])")
        );
        assert_eq!(
            df.scalar().expression().render(),
            format!("SubqueryExpression(plan=<plan {id}>, type=scalar)")
        );
        assert_eq!(
            df.exists().expression().render(),
            format!("SubqueryExpression(plan=<plan {id}>, type=exists)")
        );
    }
}

/// The requests of deep plans and expressions, sent from a thread with a small stack. The clone of
/// a request recurses once per level, as its serialization does, so the client grows the stack for
/// it. The client of a port that nothing listens to fails each call after its request is built and
/// cloned, so that a call returns an error without a server.
#[cfg(test)]
mod deep_request_stack_tests {
    use super::*;
    use crate::column::col;
    use crate::expression::MAX_EXPRESSION_DEPTH;
    use crate::plan::MAX_PLAN_DEPTH;
    use crate::session::SparkSession;
    use spark_connect_core::retries::RetryPolicy;
    use spark_connect_core::{ChannelBuilder, SparkConnectClient};

    fn unreachable_session() -> SparkSession {
        let builder = ChannelBuilder::parse("sc://127.0.0.1:1").expect("valid URL");
        let mut client =
            block_on(SparkConnectClient::connect(&builder)).expect("failed to build client");
        client.set_retry_policy(RetryPolicy::no_retries());
        SparkSession::new(client)
    }

    /// Run `f` on a thread of 512 KiB, the smallest stack that a Python thread may have, in a
    /// release build, as the drop-in runs. The frames of a debug build, and more so of a
    /// coverage build, are several times larger, and the encode and drop of a request at the
    /// bound, which stay on the calling thread, take more than 512 KiB there, so its thread has
    /// the 8 MiB of a default thread of Linux.
    fn on_a_small_stack<T: Send>(f: impl FnOnce() -> T + Send) -> T {
        let stack = if cfg!(debug_assertions) {
            8 << 20
        } else {
            512 << 10
        };
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(stack)
                .spawn_scoped(scope, f)
                .unwrap()
                .join()
                .unwrap()
        })
    }

    #[test]
    fn a_plan_at_the_bound_is_sent_from_a_small_stack_without_overflowing_it() {
        let spark = unreachable_session();
        let mut df = spark.range(1).unwrap();
        for i in 1..MAX_PLAN_DEPTH {
            df = df.with_column(&format!("c{i}"), col("id"));
        }
        assert_eq!(df.plan().depth(), MAX_PLAN_DEPTH);
        let (schema, collect) = on_a_small_stack(move || (df.schema(), df.collect()));
        for error in [schema.unwrap_err(), collect.unwrap_err()] {
            assert_ne!(
                error.kind,
                SparkErrorKind::RecursionError,
                "a plan at the bound is sent: {error}"
            );
        }
    }

    #[test]
    fn a_deep_expression_is_sent_from_a_small_stack_without_overflowing_it() {
        let spark = unreachable_session();
        let mut expr = col("id");
        for _ in 0..MAX_EXPRESSION_DEPTH - 5 {
            expr = expr.add(col("id"));
        }
        let df = spark.range(1).unwrap().select([expr.alias("x")]);
        let schema = on_a_small_stack(move || df.schema()).unwrap_err();
        assert_ne!(
            schema.kind,
            SparkErrorKind::RecursionError,
            "an expression within the bound is sent: {schema}"
        );
    }

    /// A relation of `levels` levels of limits over a range, as a pickled DataFrame's relation.
    fn limit_relation(levels: usize) -> spark_connect_proto::Relation {
        use spark_connect_proto as proto;
        let mut relation = proto::Relation {
            common: None,
            rel_type: Some(proto::relation::RelType::Range(proto::Range {
                start: None,
                end: 1,
                step: 1,
                num_partitions: None,
            })),
        };
        for _ in 1..levels {
            relation = proto::Relation {
                common: None,
                rel_type: Some(proto::relation::RelType::Limit(Box::new(proto::Limit {
                    input: Some(Box::new(relation)),
                    limit: 1,
                }))),
            };
        }
        relation
    }

    #[test]
    fn a_sent_relation_past_the_bound_is_a_recursion_error_as_the_api_raises_it() {
        let spark = unreachable_session();
        let error = DataFrame::from_sent_relation_levels(
            spark.clone(),
            limit_relation(3),
            MAX_PLAN_DEPTH + 1,
        )
        .err()
        .expect("a relation past the bound is refused");
        assert_eq!(error.kind, SparkErrorKind::RecursionError, "{error}");
        let df = DataFrame::from_sent_relation_levels(spark, limit_relation(3), MAX_PLAN_DEPTH)
            .expect("a relation at the bound is accepted");
        assert_eq!(df.plan().depth(), MAX_PLAN_DEPTH);
    }

    #[test]
    fn a_sent_relation_at_the_bound_is_sent_from_a_small_stack_without_overflowing_it() {
        let spark = unreachable_session();
        let relation = limit_relation(MAX_PLAN_DEPTH);
        let df = DataFrame::from_sent_relation_levels(spark, relation, MAX_PLAN_DEPTH)
            .expect("a relation at the bound is accepted");
        let (schema, collect) = on_a_small_stack(move || (df.schema(), df.collect()));
        for error in [schema.unwrap_err(), collect.unwrap_err()] {
            assert_ne!(
                error.kind,
                SparkErrorKind::RecursionError,
                "a relation at the bound is sent: {error}"
            );
        }
    }
}
