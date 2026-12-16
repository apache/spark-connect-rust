//! PyO3 wrappers for `spark_connect::ml`, mirroring standard `pyspark.ml` over Spark Connect.
//!
//! Each wrapper holds a core estimator, transformer or evaluator, whose params are those that
//! Python set, as PySpark's `_paramMap`: a fit, transform or evaluate sends only them, and the
//! server uses its defaults for the others, as with PySpark. The constructors are keyword-only,
//! as PySpark's `@keyword_only` ones, and they and the setters convert each value with the
//! `TypeConverters` of the param in PySpark, and send it as PySpark sends a Python value. A
//! setter sets the param of the wrapper itself and returns the wrapper, as PySpark's
//! `Params._set` does. `fit`, `transform` and `evaluate` clone the core object under a short
//! borrow, so that another thread may call a setter while they wait for the server. They take
//! a Spark DataFrame, matching the dataset contract of standard `pyspark.ml` over Spark Connect.

#[macro_use]
pub(crate) mod macros;

mod base;
pub(crate) mod classification;
pub(crate) mod clustering;
pub(crate) mod evaluation;
pub(crate) mod feature;
pub(crate) mod fpm;
mod model;
mod native;
pub(crate) mod object;
mod param_conversion;
pub(crate) mod params;
pub(crate) mod persistence;
pub(crate) mod pipeline;
pub(crate) mod recommendation;
pub(crate) mod regression;
pub(crate) mod stat;
pub(crate) mod tuning;

use base::{
    check_params, dataset_of, finish_custom_fit, fit_native_model, fit_with_model_factory,
    has_custom_model_hooks,
};
pub(crate) use base::{fit_with, log_fit_warnings, Fitted, PyFitMultipleIterator};
pub use evaluation::{
    PyBinaryClassificationEvaluator, PyClusteringEvaluator, PyMulticlassClassificationEvaluator,
    PyMultilabelClassificationEvaluator, PyRankingEvaluator, PyRegressionEvaluator,
};
pub use model::PyMLModel;
use native::{apply, bind_params, init_params, set_param, set_params_of, snapshot, Native};
use param_conversion::{convert, Converted, Kind};

use crate::dataframe::PyDataFrame;
use crate::errors::ResultExt;
use crate::interrupt::interruptible;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pyclass::boolean_struct::False;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};
use pyo3::{IntoPyObjectExt, PyClass};
use spark_connect::ml::{Estimator, Evaluator, Model, Params, Transformer};
use spark_connect::DataFrame;
