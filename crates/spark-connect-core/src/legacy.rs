//! Requests to a Spark 3.5 Connect server.
//!
//! A 3.5 server is older than the protos of this client. It ignores the fields it does not know
//! without an error, so a 4.x request can run as something else, or as nothing. The client finds
//! out that the server is 3.x (see `SparkConnectClient::server_is_legacy`) and then runs
//! [`downgrade_plan`] on every plan before it is sent: it rewrites the relations and commands of
//! 4.x that have a 3.5 form into it, and raises `UNSUPPORTED_BY_SERVER` for the rest.
//!
//! Requests to a 4.x server are never touched.

// 3.5 reads exactly the fields that 4.x deprecated.
#![allow(deprecated)]

use crate::error::{Result, SparkError};
use spark_connect_proto::command::CommandType;
use spark_connect_proto::expression::ExprType;
use spark_connect_proto::plan::OpType;
use spark_connect_proto::relation::RelType;
use spark_connect_proto::with_columns_renamed::Rename;
use spark_connect_proto::{Command, Expression, Plan, Relation};

/// The error of a feature that a 3.5 server does not have.
pub fn unsupported_by_server(feature: &str) -> SparkError {
    SparkError::connect_exception_msg(format!(
        "[UNSUPPORTED_BY_SERVER] {feature} is not supported by this Spark server (3.5). \
         Use a Spark 4.x server for it."
    ))
}

/// Whether the version string of a server is one of Spark 3.x.
pub fn is_legacy_version(version: &str) -> bool {
    version.trim().starts_with("3.")
}

/// Whether [`downgrade_plan`] changes or refuses `plan`: only such a plan reads differently on a
/// 3.5 server, so only for it is the version of the server worth asking.
///
/// What 3.5 lacks does not count: a plan of it is sent as it is until the version is known, and the
/// server refuses it itself, so that a client of a server that fails the lookup of the plan
/// compression for another reason does not ask for the version for it.
pub fn needs_downgrade(plan: &Plan) -> bool {
    let mut copy = plan.clone();
    downgrade_with(&mut copy, false).map_or(true, |()| copy != *plan)
}

/// Rewrite `plan` for a 3.5 server.
pub fn downgrade_plan(plan: &mut Plan) -> Result<()> {
    downgrade_with(plan, true)
}

fn downgrade_with(plan: &mut Plan, refuse_missing: bool) -> Result<()> {
    match plan.op_type.as_mut() {
        Some(OpType::Root(relation)) => downgrade_relation(relation, refuse_missing),
        Some(OpType::Command(command)) => downgrade_command(command, refuse_missing),
        _ => Ok(()),
    }
}

fn literal_of(
    expression: &Expression,
    what: &str,
) -> Result<spark_connect_proto::expression::Literal> {
    match &expression.expr_type {
        Some(ExprType::Literal(literal)) => Ok(literal.clone()),
        _ => Err(unsupported_by_server(&format!(
            "a SQL {what} that is not a literal"
        ))),
    }
}

/// The name of a command that a 3.5 server lacks (its proto ends at `StreamingQueryManagerCommand`,
/// field 10), or None.
fn missing_command(command: &CommandType) -> Option<&'static str> {
    Some(match command {
        CommandType::StreamingQueryListenerBusCommand(_) => "the streaming query listener bus",
        CommandType::RegisterDataSource(_) => "Python data sources",
        CommandType::CreateResourceProfileCommand(_) => "resource profiles",
        CommandType::CheckpointCommand(_) => "DataFrame checkpoints",
        CommandType::RemoveCachedRemoteRelationCommand(_) => "cached remote relations",
        CommandType::MergeIntoTableCommand(_) => "MERGE INTO",
        CommandType::MlCommand(_) => "Spark ML over Connect",
        CommandType::ExecuteExternalCommand(_) => "external commands",
        CommandType::PipelineCommand(_) => "declarative pipelines",
        _ => return None,
    })
}

/// The name of a relation that a 3.5 server lacks (its proto ends at `CachedRemoteRelation` and
/// `Parse`, field 38), or None.
fn missing_relation(relation: &RelType) -> Option<&'static str> {
    Some(match relation {
        RelType::MlRelation(_) => "Spark ML over Connect",
        RelType::AsOfJoin(_) => "as-of joins",
        RelType::CommonInlineUserDefinedDataSource(_) => "Python data sources",
        RelType::WithRelations(_) => "SQL statements that refer to DataFrames",
        RelType::Transpose(_) => "transpose",
        RelType::UnresolvedTableValuedFunction(_) => "table-valued functions of the DataFrame API",
        RelType::LateralJoin(_) => "lateral joins",
        RelType::ChunkedCachedLocalRelation(_) => "chunked local relations",
        RelType::RelationChanges(_) => "change data capture reads",
        RelType::NearestByJoin(_) => "nearest-by joins",
        RelType::Zip(_) => "zip",
        _ => return None,
    })
}

fn downgrade_command(command: &mut Command, refuse_missing: bool) -> Result<()> {
    if let Some(feature) = command.command_type.as_ref().and_then(missing_command) {
        return if refuse_missing {
            Err(unsupported_by_server(feature))
        } else {
            Ok(())
        };
    }
    match command.command_type.as_mut() {
        Some(CommandType::SqlCommand(sql)) => {
            // 4.x holds the statement in the relation `input`, 3.5 in the command itself.
            if let Some(input) = sql.input.take() {
                match input.rel_type {
                    Some(RelType::Sql(inner)) => {
                        sql.sql = inner.query;
                        sql.args.clear();
                        sql.pos_args.clear();
                        for (name, value) in inner.named_arguments {
                            sql.args.insert(name, literal_of(&value, "argument")?);
                        }
                        for value in inner.pos_arguments {
                            sql.pos_args.push(literal_of(&value, "argument")?);
                        }
                        for (name, value) in inner.args {
                            sql.args.insert(name, value);
                        }
                        sql.pos_args.extend(inner.pos_args);
                    }
                    _ => {
                        return Err(unsupported_by_server(
                            "a SQL statement that refers to DataFrames",
                        ))
                    }
                }
            }
            for (name, value) in std::mem::take(&mut sql.named_arguments) {
                sql.args.insert(name, literal_of(&value, "argument")?);
            }
            for value in std::mem::take(&mut sql.pos_arguments) {
                sql.pos_args.push(literal_of(&value, "argument")?);
            }
            Ok(())
        }
        Some(CommandType::WriteOperation(write)) => {
            downgrade_optional(write.input.as_mut(), refuse_missing)
        }
        Some(CommandType::WriteOperationV2(write)) => {
            downgrade_optional(write.input.as_mut(), refuse_missing)
        }
        Some(CommandType::CreateDataframeView(view)) => {
            downgrade_optional(view.input.as_mut(), refuse_missing)
        }
        Some(CommandType::WriteStreamOperationStart(write)) => {
            downgrade_optional(write.input.as_mut(), refuse_missing)
        }
        Some(CommandType::CheckpointCommand(checkpoint)) => {
            downgrade_optional(checkpoint.relation.as_mut(), refuse_missing)
        }
        Some(CommandType::MergeIntoTableCommand(merge)) => {
            downgrade_optional(merge.source_table_plan.as_mut(), refuse_missing)
        }
        _ => Ok(()),
    }
}

fn downgrade_optional(relation: Option<&mut Relation>, refuse_missing: bool) -> Result<()> {
    relation.map_or(Ok(()), |relation| {
        downgrade_relation(relation, refuse_missing)
    })
}

/// Rewrite `relation` and the relations under it.
pub fn downgrade_relation(relation: &mut Relation, refuse_missing: bool) -> Result<()> {
    if let Some(feature) = relation.rel_type.as_ref().and_then(missing_relation) {
        return if refuse_missing {
            Err(unsupported_by_server(feature))
        } else {
            Ok(())
        };
    }
    for input in inputs_mut(relation) {
        downgrade_relation(input, refuse_missing)?;
    }
    match relation.rel_type.as_mut() {
        Some(RelType::Sql(sql)) => {
            for (name, value) in std::mem::take(&mut sql.named_arguments) {
                sql.args.insert(name, literal_of(&value, "argument")?);
            }
            for value in std::mem::take(&mut sql.pos_arguments) {
                sql.pos_args.push(literal_of(&value, "argument")?);
            }
        }
        Some(RelType::WithColumnsRenamed(_)) => rewrite_renames(relation),
        _ => {}
    }
    Ok(())
}

/// A 3.5 server renames by `rename_columns_map`, all at once. The renames of 4.x go one after the
/// other, so a rename that reads a name an earlier one made starts a relation of its own, which
/// the earlier ones are the input of.
fn rewrite_renames(relation: &mut Relation) {
    let Some(RelType::WithColumnsRenamed(renamed)) = relation.rel_type.as_mut() else {
        return;
    };
    let renames: Vec<Rename> = std::mem::take(&mut renamed.renames);
    if renames.is_empty() {
        return;
    }
    let mut batches: Vec<Vec<Rename>> = vec![Vec::new()];
    for rename in renames {
        let current = batches.last_mut().expect("a batch");
        let conflicts = current
            .iter()
            .any(|seen| seen.new_col_name == rename.col_name || seen.col_name == rename.col_name);
        if conflicts {
            batches.push(vec![rename]);
        } else {
            current.push(rename);
        }
    }
    let common = relation.common.clone();
    let last = batches.pop().expect("a batch");
    let Some(RelType::WithColumnsRenamed(renamed)) = relation.rel_type.as_mut() else {
        return;
    };
    for earlier in batches {
        let input = renamed.input.take();
        let mut inner = spark_connect_proto::WithColumnsRenamed {
            input,
            ..Default::default()
        };
        inner.rename_columns_map = earlier
            .into_iter()
            .map(|rename| (rename.col_name, rename.new_col_name))
            .collect();
        renamed.input = Some(Box::new(Relation {
            common: common.clone(),
            rel_type: Some(RelType::WithColumnsRenamed(Box::new(inner))),
        }));
    }
    renamed.rename_columns_map = last
        .into_iter()
        .map(|rename| (rename.col_name, rename.new_col_name))
        .collect();
}

/// The relations directly under `relation`.
fn inputs_mut(relation: &mut Relation) -> Vec<&mut Relation> {
    macro_rules! one {
        ($r:expr) => {
            $r.input.as_deref_mut().into_iter().collect()
        };
    }
    macro_rules! two {
        ($r:expr, $a:ident, $b:ident) => {
            $r.$a
                .as_deref_mut()
                .into_iter()
                .chain($r.$b.as_deref_mut())
                .collect()
        };
    }
    match relation.rel_type.as_mut() {
        Some(RelType::Project(r)) => one!(r),
        Some(RelType::Filter(r)) => one!(r),
        Some(RelType::Join(r)) => two!(r, left, right),
        Some(RelType::SetOp(r)) => two!(r, left_input, right_input),
        Some(RelType::Sort(r)) => one!(r),
        Some(RelType::Limit(r)) => one!(r),
        Some(RelType::Aggregate(r)) => one!(r),
        Some(RelType::Sample(r)) => one!(r),
        Some(RelType::Offset(r)) => one!(r),
        Some(RelType::Deduplicate(r)) => one!(r),
        Some(RelType::SubqueryAlias(r)) => one!(r),
        Some(RelType::Repartition(r)) => one!(r),
        Some(RelType::ToDf(r)) => one!(r),
        Some(RelType::WithColumnsRenamed(r)) => one!(r),
        Some(RelType::ShowString(r)) => one!(r),
        Some(RelType::Drop(r)) => one!(r),
        Some(RelType::Tail(r)) => one!(r),
        Some(RelType::WithColumns(r)) => one!(r),
        Some(RelType::Hint(r)) => one!(r),
        Some(RelType::Unpivot(r)) => one!(r),
        Some(RelType::ToSchema(r)) => one!(r),
        Some(RelType::RepartitionByExpression(r)) => one!(r),
        Some(RelType::MapPartitions(r)) => one!(r),
        Some(RelType::CollectMetrics(r)) => one!(r),
        Some(RelType::Parse(r)) => one!(r),
        Some(RelType::GroupMap(r)) => two!(r, input, initial_input),
        Some(RelType::CoGroupMap(r)) => two!(r, input, other),
        Some(RelType::WithWatermark(r)) => one!(r),
        Some(RelType::ApplyInPandasWithState(r)) => one!(r),
        Some(RelType::HtmlString(r)) => one!(r),
        Some(RelType::AsOfJoin(r)) => two!(r, left, right),
        Some(RelType::WithRelations(r)) => r
            .root
            .as_deref_mut()
            .into_iter()
            .chain(r.references.iter_mut())
            .collect(),
        Some(RelType::FillNa(r)) => one!(r),
        Some(RelType::DropNa(r)) => one!(r),
        Some(RelType::Replace(r)) => one!(r),
        Some(RelType::Summary(r)) => one!(r),
        Some(RelType::Crosstab(r)) => one!(r),
        Some(RelType::Describe(r)) => one!(r),
        Some(RelType::Cov(r)) => one!(r),
        Some(RelType::Corr(r)) => one!(r),
        Some(RelType::ApproxQuantile(r)) => one!(r),
        Some(RelType::FreqItems(r)) => one!(r),
        Some(RelType::SampleBy(r)) => one!(r),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spark_connect_proto::expression::Literal;
    use spark_connect_proto::{Sql, WithColumnsRenamed};

    fn int(value: i32) -> Expression {
        Expression {
            common: None,
            expr_type: Some(ExprType::Literal(Literal {
                literal_type: Some(
                    spark_connect_proto::expression::literal::LiteralType::Integer(value),
                ),
                ..Default::default()
            })),
        }
    }

    fn rel(rel_type: RelType) -> Relation {
        Relation {
            common: None,
            rel_type: Some(rel_type),
        }
    }

    fn rename(from: &str, to: &str) -> Rename {
        Rename {
            col_name: from.into(),
            new_col_name: to.into(),
        }
    }

    #[test]
    fn what_3_5_lacks_is_refused_by_name() {
        let mut relation = rel(RelType::Zip(Default::default()));
        let error = downgrade_relation(&mut relation, true)
            .unwrap_err()
            .to_string();
        assert!(error.contains("UNSUPPORTED_BY_SERVER") && error.contains("zip"));
        let mut command = Command {
            command_type: Some(CommandType::CheckpointCommand(Default::default())),
        };
        assert!(downgrade_command(&mut command, true).is_err());
    }

    #[test]
    fn only_a_plan_that_reads_differently_needs_the_downgrade() {
        let plain = Plan {
            op_type: Some(OpType::Root(rel(RelType::Range(Default::default())))),
        };
        assert!(!needs_downgrade(&plain));
        let zip = Plan {
            op_type: Some(OpType::Root(rel(RelType::Zip(Default::default())))),
        };
        assert!(!needs_downgrade(&zip));
        let sql = Plan {
            op_type: Some(OpType::Root(rel(RelType::Sql(Sql {
                query: "select ?".into(),
                pos_arguments: vec![int(1)],
                ..Default::default()
            })))),
        };
        assert!(needs_downgrade(&sql));
    }

    #[test]
    fn versions() {
        assert!(is_legacy_version("3.5.10"));
        assert!(!is_legacy_version("4.3.0"));
    }

    #[test]
    fn sql_arguments_become_literals() {
        let mut sql = Sql {
            query: "select ?".into(),
            pos_arguments: vec![int(1)],
            ..Default::default()
        };
        sql.named_arguments.insert("a".into(), int(2));
        let mut relation = rel(RelType::Sql(sql));
        downgrade_relation(&mut relation, true).unwrap();
        let Some(RelType::Sql(sql)) = relation.rel_type else {
            panic!()
        };
        assert_eq!(sql.pos_args.len(), 1);
        assert!(sql.args.contains_key("a"));
        assert!(sql.pos_arguments.is_empty() && sql.named_arguments.is_empty());
    }

    #[test]
    fn a_sql_argument_that_is_not_a_literal_is_refused() {
        let column = Expression {
            common: None,
            expr_type: Some(ExprType::UnresolvedAttribute(Default::default())),
        };
        let mut relation = rel(RelType::Sql(Sql {
            query: "select ?".into(),
            pos_arguments: vec![column],
            ..Default::default()
        }));
        let error = downgrade_relation(&mut relation, true).unwrap_err();
        assert!(error.to_string().contains("UNSUPPORTED_BY_SERVER"));
    }

    #[test]
    fn the_sql_command_takes_its_statement_from_the_input() {
        let input = rel(RelType::Sql(Sql {
            query: "select ?".into(),
            pos_arguments: vec![int(7)],
            ..Default::default()
        }));
        let mut command = Command {
            command_type: Some(CommandType::SqlCommand(spark_connect_proto::SqlCommand {
                input: Some(input),
                ..Default::default()
            })),
        };
        downgrade_command(&mut command, true).unwrap();
        let Some(CommandType::SqlCommand(sql)) = command.command_type else {
            panic!()
        };
        assert_eq!(sql.sql, "select ?");
        assert_eq!(sql.pos_args.len(), 1);
        assert!(sql.input.is_none());
    }

    #[test]
    fn chained_renames_keep_their_order() {
        let leaf = rel(RelType::Project(Box::default()));
        let mut relation = rel(RelType::WithColumnsRenamed(Box::new(WithColumnsRenamed {
            input: Some(Box::new(leaf)),
            renames: vec![rename("a", "b"), rename("c", "d"), rename("b", "e")],
            ..Default::default()
        })));
        downgrade_relation(&mut relation, true).unwrap();
        let Some(RelType::WithColumnsRenamed(outer)) = relation.rel_type else {
            panic!()
        };
        assert_eq!(outer.rename_columns_map.len(), 1);
        assert_eq!(outer.rename_columns_map["b"], "e");
        let Some(RelType::WithColumnsRenamed(inner)) = outer.input.unwrap().rel_type else {
            panic!()
        };
        assert_eq!(inner.rename_columns_map.len(), 2);
        assert!(inner.renames.is_empty());
    }
}
