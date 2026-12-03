// SPDX-License-Identifier: Apache-2.0
//! Classes in the PySpark golden fixture with no ML parameters to compare.

const SUMMARY: &str = "summary with no ML parameters";

pub const EXCLUDED: &[(&str, &str)] = &[
    ("BinaryLogisticRegressionSummary", SUMMARY),
    ("BinaryLogisticRegressionTrainingSummary", SUMMARY),
    ("BinaryRandomForestClassificationSummary", SUMMARY),
    ("BinaryRandomForestClassificationTrainingSummary", SUMMARY),
    ("BisectingKMeansSummary", SUMMARY),
    ("Evaluator", "abstract evaluator base with no ML parameters"),
    ("FMClassificationSummary", SUMMARY),
    ("FMClassificationTrainingSummary", SUMMARY),
    ("GaussianMixtureSummary", SUMMARY),
    ("GeneralizedLinearRegressionSummary", SUMMARY),
    ("GeneralizedLinearRegressionTrainingSummary", SUMMARY),
    ("KMeansSummary", SUMMARY),
    ("LinearRegressionSummary", SUMMARY),
    ("LinearRegressionTrainingSummary", SUMMARY),
    ("LinearSVCSummary", SUMMARY),
    ("LinearSVCTrainingSummary", SUMMARY),
    ("LogisticRegressionSummary", SUMMARY),
    ("LogisticRegressionTrainingSummary", SUMMARY),
    ("MultilayerPerceptronClassificationSummary", SUMMARY),
    ("MultilayerPerceptronClassificationTrainingSummary", SUMMARY),
    ("ParamGridBuilder", "builds grids of parameter maps"),
    ("RandomForestClassificationSummary", SUMMARY),
    ("RandomForestClassificationTrainingSummary", SUMMARY),
];
