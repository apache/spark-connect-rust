// SPDX-License-Identifier: Apache-2.0
//! ML operator descriptors, Spark Connect commands and transform relations.

use super::Params;
use crate::dataframe::DataFrame;
use crate::plan::{LogicalPlan, RelationOwner};
use crate::session::SparkSession;
use spark_connect_core::error::SparkError;
use spark_connect_proto as proto;
use uuid::Uuid;

/// ML Operator type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorType {
    /// An estimator that learns from data via fit().
    Estimator,
    /// A transformer that applies transformations (possibly stateless).
    Transformer,
    /// An evaluator that measures model quality.
    Evaluator,
    /// A fitted model (result of fit).
    Model,
}

impl OperatorType {
    /// Convert to proto OperatorType.
    pub fn to_proto(&self) -> proto::ml_operator::OperatorType {
        match self {
            OperatorType::Estimator => proto::ml_operator::OperatorType::Estimator,
            OperatorType::Transformer => proto::ml_operator::OperatorType::Transformer,
            OperatorType::Evaluator => proto::ml_operator::OperatorType::Evaluator,
            OperatorType::Model => proto::ml_operator::OperatorType::Model,
        }
    }

    /// Convert from proto OperatorType.
    pub fn from_proto(proto_type: i32) -> Self {
        match proto::ml_operator::OperatorType::try_from(proto_type) {
            Ok(proto::ml_operator::OperatorType::Estimator) => OperatorType::Estimator,
            Ok(proto::ml_operator::OperatorType::Transformer) => OperatorType::Transformer,
            Ok(proto::ml_operator::OperatorType::Evaluator) => OperatorType::Evaluator,
            Ok(proto::ml_operator::OperatorType::Model) => OperatorType::Model,
            _ => OperatorType::Transformer,
        }
    }
}

/// ML Operator represents an ML class (Estimator, Transformer, Model, or Evaluator).
///
/// Mirrors `spark.connect.MlOperator` protobuf.
#[derive(Debug, Clone)]
pub struct MlOperator {
    /// Qualified class name (e.g., "org.apache.spark.ml.feature.StandardScaler")
    pub name: String,
    /// Unique identifier for this operator instance
    pub uid: String,
    /// Type of operator
    pub op_type: OperatorType,
}

impl MlOperator {
    /// Create a new MlOperator with an auto-generated UID: the simple name of the class and
    /// twelve random hex digits (`KMeans_1b2c3d4e5f60`), as PySpark's `Identifiable._randomUID`
    /// and Spark's `Identifiable.randomUID` make it, so that server messages name the class.
    pub fn new(name: &str, op_type: OperatorType) -> Self {
        let class = name.rsplit('.').next().unwrap_or(name);
        let hex = Uuid::new_v4().simple().to_string();
        MlOperator {
            name: name.to_string(),
            uid: format!("{class}_{}", &hex[hex.len() - 12..]),
            op_type,
        }
    }

    /// Create with a specific UID.
    pub fn with_uid(name: &str, uid: &str, op_type: OperatorType) -> Self {
        MlOperator {
            name: name.to_string(),
            uid: uid.to_string(),
            op_type,
        }
    }

    /// Convert to proto MlOperator.
    pub fn to_proto(&self) -> proto::MlOperator {
        proto::MlOperator {
            name: self.name.clone(),
            uid: self.uid.clone(),
            r#type: self.op_type.to_proto() as i32,
        }
    }

    /// Convert from proto MlOperator.
    pub fn from_proto(proto_op: &proto::MlOperator) -> Self {
        MlOperator {
            name: proto_op.name.clone(),
            uid: proto_op.uid.clone(),
            op_type: OperatorType::from_proto(proto_op.r#type),
        }
    }
}

/// The MlRelation of the transform of `operator` of the params `params`, of no input, which the
/// DataFrame of the transform builds at each request ([`transform_of`]): the params are sent as
/// they are now, as PySpark's `try_remote_transform_relation` serializes them at the transform.
pub(crate) fn operator_transform(
    operator: proto::ml_relation::transform::Operator,
    params: &Params,
) -> spark_connect_core::error::Result<proto::MlRelation> {
    Ok(proto::MlRelation {
        ml_type: Some(proto::ml_relation::MlType::Transform(Box::new(
            proto::ml_relation::Transform {
                operator: Some(operator),
                input: None,
                params: Some(params.sendable()?),
            },
        ))),
        ..Default::default()
    })
}

/// The transform `ml_relation` (of [`operator_transform`]) of the relation of `input`, as it is
/// built now.
pub(super) fn with_transform_input(
    mut ml_relation: proto::MlRelation,
    input: &DataFrame,
) -> spark_connect_core::error::Result<proto::MlRelation> {
    if let Some(proto::ml_relation::MlType::Transform(transform)) = &mut ml_relation.ml_type {
        transform.input = Some(Box::new(input.relation()?));
    }
    Ok(ml_relation)
}

/// The DataFrame of the transform of `df` of the relation `relation` (an `MlRelation` of
/// [`operator_transform`]), of `owner`, as PySpark's `TransformerRelation`: a request builds the
/// relation of `df` then, as the input of the transform, with the pickles of the functions of its
/// UDFs and its errors (see [`crate::plan::MlInputAt`]).
pub(crate) fn transform_of(
    df: &DataFrame,
    relation: proto::Relation,
    owner: Option<RelationOwner>,
) -> DataFrame {
    DataFrame::new(
        df.session.clone(),
        LogicalPlan::MlTransform {
            ml_relation: Box::new(relation),
            input: df.plan.clone(),
            owner,
            input_at: crate::plan::MlInputAt::TransformInput,
        },
    )
}

/// The DataFrame of the transform `ml_relation` (of [`Transformer::build_ml_relation`](super::Transformer::build_ml_relation), whose input
/// it drops) of `df`, of no owner, whose requests build the relation of `df` as its input, as
/// PySpark's `TransformerRelation`: the binding's transform of a DataFrame of another session than
/// its model's, which refers to the model of that session. Not a stable API.
#[doc(hidden)]
pub fn transform_without_owner(df: &DataFrame, mut ml_relation: proto::MlRelation) -> DataFrame {
    if let Some(proto::ml_relation::MlType::Transform(transform)) = &mut ml_relation.ml_type {
        transform.input = None;
    }
    let relation = proto::Relation {
        rel_type: Some(proto::relation::RelType::MlRelation(Box::new(ml_relation))),
        ..Default::default()
    };
    transform_of(df, relation, None)
}

/// The value of the method `method` of Spark Connect's ML helper, called with `args`, as PySpark's
/// `invoke_helper_attr` reads it: a `Fetch` of the helper, run as an ML command, whose result is
/// the literal of the value.
pub fn ml_helper_attribute(
    session: &SparkSession,
    method: &str,
    args: Vec<proto::expression::Literal>,
) -> spark_connect_core::error::Result<proto::expression::Literal> {
    use proto::fetch::method::args::ArgsType;
    let fetch = proto::Fetch {
        obj_ref: Some(proto::ObjectRef {
            id: "______ML_CONNECT_HELPER______".into(),
        }),
        methods: vec![proto::fetch::Method {
            method: method.into(),
            args: args
                .into_iter()
                .map(|literal| proto::fetch::method::Args {
                    args_type: Some(ArgsType::Param(literal)),
                })
                .collect(),
        }],
    };
    let mut ml_command = proto::MlCommand::default();
    ml_command.command = Some(proto::ml_command::Command::Fetch(fetch));
    let responses = crate::dataframe::execute_command_collect(
        session,
        proto::command::CommandType::MlCommand(ml_command),
    )?;
    for resp in responses {
        if let Some(proto::execute_plan_response::ResponseType::MlCommandResult(result)) =
            resp.response_type
        {
            if let Some(proto::ml_command_result::ResultType::Param(literal)) = result.result_type {
                return Ok(literal);
            }
        }
    }
    Err(SparkError::connect_msg(format!(
        "{method}: server returned no value"
    )))
}

/// The strings of `literal`, an array literal of strings, as the ML helper returns a `String[]`.
pub fn ml_string_array(
    literal: proto::expression::Literal,
) -> spark_connect_core::error::Result<Vec<String>> {
    use proto::expression::literal::LiteralType as L;
    let Some(L::Array(array)) = literal.literal_type else {
        return Err(SparkError::connect_msg("expected an array of strings"));
    };
    array
        .elements
        .into_iter()
        .map(|element| match element.literal_type {
            Some(L::String(value)) => Ok(value),
            _ => Err(SparkError::connect_msg("expected an array of strings")),
        })
        .collect()
}

/// Run an evaluator against a dataset via the ML `Evaluate` command and return the
/// scalar metric.
///
/// Mirrors `pyspark.ml.util.try_remote_evaluate`: build an `MlCommand::Evaluate`
/// carrying the evaluator operator, its params, and the dataset relation, submit
/// it, and read the returned metric literal from the `MlCommandResult`.
pub fn evaluate_operator(
    operator: &MlOperator,
    params: &Params,
    df: &DataFrame,
) -> spark_connect_core::error::Result<f64> {
    let dataset = df.relation()?;
    let evaluate = proto::ml_command::Evaluate {
        evaluator: Some(operator.to_proto()),
        params: Some(params.sendable()?),
        dataset: Some(dataset),
    };
    let mut ml_command = proto::MlCommand::default();
    ml_command.command = Some(proto::ml_command::Command::Evaluate(evaluate));

    let responses = crate::dataframe::execute_command_collect(
        &df.session,
        proto::command::CommandType::MlCommand(ml_command),
    )?;
    for resp in responses {
        if let Some(proto::execute_plan_response::ResponseType::MlCommandResult(result)) =
            resp.response_type
        {
            if let Some(proto::ml_command_result::ResultType::Param(lit)) = result.result_type {
                if let Some(proto::expression::literal::LiteralType::Double(v)) = lit.literal_type {
                    return Ok(v);
                }
            }
        }
    }
    Err(spark_connect_core::error::SparkError::connect_msg(
        "evaluate: server returned no metric",
    ))
}

/// Submit training data and parameters and read the fitted operator metadata. The warning of the
/// fit that the server sends with it (`warning_message`, of a tree training that the memory
/// control of the server's ML cache stopped early) goes to the handler of the session, before the
/// model is made of the metadata: as PySpark's `try_remote_fit` logs it of a non-empty
/// `warning_message`, before it makes the model (see [`SparkSession::set_ml_fit_warning_handler`]).
pub(super) fn fit_via_command(
    operator: &MlOperator,
    params: &Params,
    df: &DataFrame,
) -> spark_connect_core::error::Result<proto::ml_command_result::MlOperatorInfo> {
    let command = proto::MlCommand {
        command: Some(proto::ml_command::Command::Fit(proto::ml_command::Fit {
            estimator: Some(operator.to_proto()),
            params: Some(params.sendable()?),
            dataset: Some(df.relation()?),
        })),
    };
    let responses = crate::dataframe::execute_command_collect(
        &df.session,
        proto::command::CommandType::MlCommand(command),
    )?;
    for response in responses {
        if let Some(proto::execute_plan_response::ResponseType::MlCommandResult(result)) =
            response.response_type
        {
            if let Some(proto::ml_command_result::ResultType::OperatorInfo(info)) =
                result.result_type
            {
                if let Some(warning) = fit_warning_of(&info) {
                    df.session.report_ml_fit_warning(warning)?;
                }
                return Ok(info);
            }
        }
    }
    Err(spark_connect_core::error::SparkError::connect_msg(format!(
        "{}.fit: server returned no fitted model",
        operator.name
    )))
}

/// The warning of the fit of `info`, the server's `warning_message`, when it is not empty: as
/// PySpark's `if warning_msg := getattr(model_info, "warning_message", None)` takes it.
pub(super) fn fit_warning_of(info: &proto::ml_command_result::MlOperatorInfo) -> Option<&str> {
    info.warning_message
        .as_deref()
        .filter(|warning| !warning.is_empty())
}
