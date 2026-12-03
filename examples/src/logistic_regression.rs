// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use spark_connect::ml::{LogisticRegression, Transformer, VectorAssembler};
use spark_connect::SparkSession;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let remote = std::env::var("SPARK_REMOTE").unwrap_or_else(|_| "sc://localhost:15002".into());
    let spark = SparkSession::builder().remote(&remote).get_or_create()?;

    // Each training row records study hours, completed practice tests, and whether the student passed.
    let training = spark.sql(
        "SELECT * FROM VALUES (1, 0, 0), (2, 1, 0), (3, 0, 0),
                              (5, 3, 1), (6, 2, 1), (8, 4, 1)
         AS training(hours, practice_tests, label)",
    )?;
    let mut assembler = VectorAssembler::new()
        .set_input_cols(["hours", "practice_tests"])
        .set_output_col("features");
    let training = assembler.transform(&training)?;
    let mut model = LogisticRegression::new()
        .set_max_iter(20)
        .set_reg_param(0.1)
        .fit(&training)?;

    // Assemble the same features for two new students whose labels are unknown.
    let students =
        spark.sql("SELECT * FROM VALUES (1, 1), (7, 4) AS students(hours, practice_tests)")?;
    let features = assembler.transform(&students)?;
    model
        .transform(&features)?
        .select(["hours", "practice_tests", "prediction"])
        .order_by(["hours"])
        .show(2)?;

    spark.stop()?;
    Ok(())
}
