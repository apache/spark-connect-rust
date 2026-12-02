// SPDX-License-Identifier: Apache-2.0
//! Build parameter grids for tuning estimators.
use super::{MlValue, ParamMap};

/// PySpark's `ParamGridBuilder`: a grid of the values of params, whose param maps
/// ([`Self::build`]) are each combination of them, as `itertools.product` of the values of the
/// params in their order (the last param varies fastest).
#[derive(Debug, Clone, Default)]
pub struct ParamGridBuilder {
    grid: Vec<(String, String, Vec<MlValue>)>,
}

impl ParamGridBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// The values of the param `name` of the stage of the uid `parent`, as `addGrid`: in place of
    /// the values that it has, as a dict sets a key.
    pub fn add_grid(
        mut self,
        parent: &str,
        name: &str,
        values: impl IntoIterator<Item = MlValue>,
    ) -> Self {
        let values: Vec<MlValue> = values.into_iter().collect();
        match self
            .grid
            .iter_mut()
            .find(|(p, n, _)| p == parent && n == name)
        {
            Some((_, _, old)) => *old = values,
            None => self
                .grid
                .push((parent.to_string(), name.to_string(), values)),
        }
        self
    }

    /// Each value of `map` as the only value of its param, as `baseOn`.
    pub fn base_on(mut self, map: &ParamMap) -> Self {
        for pair in map.pairs() {
            self = self.add_grid(&pair.parent, &pair.name, [pair.value.clone()]);
        }
        self
    }

    /// Every combination of the values of the params, as `build`: one empty map of no params.
    pub fn build(&self) -> Vec<ParamMap> {
        let mut maps = vec![ParamMap::new()];
        for (parent, name, values) in &self.grid {
            maps = maps
                .iter()
                .flat_map(|map| {
                    values
                        .iter()
                        .map(move |value| map.clone().put(parent, name, value.clone()))
                })
                .collect();
        }
        maps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_grids_are_the_product_of_their_values_of_the_last_param_fastest() {
        // As `itertools.product` of PySpark's `build`.
        let grid = ParamGridBuilder::new()
            .add_grid(
                "A_1",
                "regParam",
                [MlValue::Double(0.1), MlValue::Double(1.0)],
            )
            .add_grid("A_1", "maxIter", [MlValue::Int(1), MlValue::Int(5)])
            .base_on(&ParamMap::new().put("A_1", "tol", MlValue::Double(0.5)))
            .build();
        let values: Vec<Vec<&MlValue>> = grid
            .iter()
            .map(|m| m.pairs().iter().map(|p| &p.value).collect())
            .collect();
        assert_eq!(
            values,
            vec![
                vec![
                    &MlValue::Double(0.1),
                    &MlValue::Int(1),
                    &MlValue::Double(0.5)
                ],
                vec![
                    &MlValue::Double(0.1),
                    &MlValue::Int(5),
                    &MlValue::Double(0.5)
                ],
                vec![
                    &MlValue::Double(1.0),
                    &MlValue::Int(1),
                    &MlValue::Double(0.5)
                ],
                vec![
                    &MlValue::Double(1.0),
                    &MlValue::Int(5),
                    &MlValue::Double(0.5)
                ],
            ]
        );
        // A grid of no params is one map of none, and a param of no values none.
        assert_eq!(ParamGridBuilder::new().build(), vec![ParamMap::new()]);
        assert!(ParamGridBuilder::new()
            .add_grid("A_1", "maxIter", [])
            .build()
            .is_empty());
    }
}
