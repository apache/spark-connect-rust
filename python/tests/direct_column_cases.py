# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Check that tuples built into Arrow columns directly send the data of their conversion."""

import datetime
import unittest
from collections import namedtuple

import integer_tuple_cases as fixture
from pyspark.errors import PySparkValueError
from pyspark.sql import Row
from pyspark.sql import types as T

pa = fixture.pa

# The values of each type that the conversion takes as they are, by row index.
KINDS = {
    "boolean": (T.BooleanType(), lambda i: i % 3 == 0),
    "integer": (T.IntegerType(),
                lambda i: [-(1 << 31), (1 << 31) - 1, 0, i * 7 - 100][i % 4]),
    "long": (T.LongType(), lambda i: [-(1 << 63), (1 << 63) - 1, 0, i][i % 4]),
    # Ints that a double represents exactly are taken as doubles.
    "double": (T.DoubleType(),
               lambda i: [0.5 * i, float("inf"), -0.0, 1 << 53, -(1 << 53), i][i % 6]),
    "string": (T.StringType(),
               lambda i: ["", "a", "雪", "embedded\x00nul", "\U0001F600", f"v{i}"][i % 6]),
    "date": (T.DateType(), lambda i: [
        datetime.date.min, datetime.date.max, datetime.date(1969, 12, 31),
        datetime.date(1970, 1, 1) + datetime.timedelta(days=i)][i % 4]),
}


def _cases():
    """Each column type of the direct columns, with and without nulls."""
    for kind, (dtype, value) in KINDS.items():
        for nullable in (False, True):
            yield kind, dtype, value, nullable
            for contains_null in (False, True):
                def items(i, value=value, contains_null=contains_null):
                    if i % 5 == 0:
                        return []
                    return [value(i), None, value(i + 1)] if contains_null else [value(i)]
                yield (f"array<{kind}>", T.ArrayType(dtype, contains_null), items, nullable)


def _rows(value, nullable, count=40):
    def cell(i, v):
        return None if nullable and i % 4 == 3 else v
    return [(cell(i, value(i)), i, cell(i, f"r{i}")) for i in range(count)]


def _schema(dtype, nullable):
    return T.StructType([T.StructField("c0", dtype, nullable, {"index": 0}),
                         T.StructField("c1", T.LongType(), True),
                         T.StructField("c2", T.StringType(), nullable)])


def _converted(rows):
    """The rows, of which the last is a list: a list row keeps every row on the conversion
    of each value, with the same values."""
    return rows[:-1] + [list(rows[-1])]


@unittest.skipIf(fixture.grpc is None or pa is None, "grpcio, pandas and pyarrow are required")
class DirectColumnTests(unittest.TestCase):
    # The fixture of the integer tuple cases: a server that captures each local relation.
    setUp = fixture.IntegerTupleTests.setUp
    capture = fixture.IntegerTupleTests.capture

    def relation(self, data, schema):
        """The Arrow IPC of the local relation of the data, for any schema."""
        self.spark.createDataFrame(data, schema).toArrow()
        return self.captured[-1][1][0]

    def test_direct_columns_equal_the_conversion_of_each_value(self):
        for kind, dtype, value, nullable in _cases():
            schema = _schema(dtype, nullable)
            rows = _rows(value, nullable)
            with self.subTest(kind=kind, nullable=nullable):
                table = self.capture(rows, schema)
                direct = self.captured[-1][1][0]
                self.capture(_converted(rows), schema)
                self.assertEqual(direct, self.captured[-1][1][0])
                for j in range(3):
                    self.assertEqual(table.column(j).to_pylist(), [row[j] for row in rows])

    def test_rows_and_named_tuples_are_read_as_tuples(self):
        Point = namedtuple("Point", ["c0", "c1", "c2"])
        schema = _schema(T.ArrayType(T.DoubleType()), True)
        rows = _rows(lambda i: [i * 0.5, None], True)
        self.capture(rows, schema)
        expected = self.captured[-1][1][0]
        for data in ([Row(c0=a, c1=b, c2=c) for a, b, c in rows],
                     [Point(*row) for row in rows]):
            with self.subTest(kind=type(data[0]).__name__):
                self.capture(data, schema)
                self.assertEqual(self.captured[-1][1][0], expected)

    def test_mixed_tuples_rows_and_named_tuples(self):
        # Rows of tuples, Rows and named tuples together are read as tuples.
        Point = namedtuple("Point", ["c0", "c1", "c2"])
        schema = _schema(T.LongType(), True)
        rows = _rows(lambda i: i * 3, True)
        self.capture(rows, schema)
        expected = self.captured[-1][1][0]
        mixed = [(Row(*row) if i % 3 == 1 else Point(*row) if i % 3 == 2 else row)
                 for i, row in enumerate(rows)]
        for data in (mixed, _converted(mixed)):
            with self.subTest(last=type(data[-1]).__name__):
                self.capture(data, schema)
                self.assertEqual(self.captured[-1][1][0], expected)

    def test_inferred_schemas_and_names(self):
        rows = [(i, i * 0.5, f"v{i}", datetime.date(2020, 1, 1 + i % 28), [i, None], i % 2 == 0)
                for i in range(30)]
        for schema in (None, ["a", "b", "c", "d", "e", "f"]):
            with self.subTest(schema=schema):
                direct = self.relation(rows, schema)
                self.assertEqual(direct, self.relation(_converted(rows), schema))
                table = pa.ipc.open_stream(direct).read_all()
                self.assertEqual([tuple(row.values()) for row in table.to_pylist()], rows)

    def test_other_values_keep_the_conversion_of_each_value(self):
        # A value that is not taken as it is, even in the last row, converts every row as
        # before: these are its values.
        import numpy as np

        class IntSubclass(int):
            pass

        class StrSubclass(str):
            pass

        class ListSubclass(list):
            pass

        cases = [
            (T.LongType(), IntSubclass(7), 7),
            (T.LongType(), np.int64(7), 7),
            (T.IntegerType(), IntSubclass(7), 7),
            (T.DoubleType(), True, 1.0),
            (T.DoubleType(), np.float64(0.25), 0.25),
            (T.StringType(), StrSubclass("s"), "s"),
            (T.StringType(), True, "true"),
            (T.DateType(), datetime.datetime(2020, 1, 2, 3, 4), datetime.date(2020, 1, 2)),
            (T.BooleanType(), np.bool_(True), True),
            (T.ArrayType(T.LongType()), (1, None, 2), [1, None, 2]),
            (T.ArrayType(T.LongType()), ListSubclass([3]), [3]),
            (T.ArrayType(T.LongType()), range(2), [0, 1]),
            (T.ArrayType(T.StringType()), ListSubclass(["x"]), ["x"]),
        ]
        for dtype, last, expected in cases:
            schema = T.StructType([T.StructField("v", dtype)])
            rows = [(None,)] * 3 + [(last,)]
            with self.subTest(dtype=dtype, last=repr(last)):
                table = self.capture(rows, schema)
                self.assertEqual(table.column(0).to_pylist(), [None, None, None, expected])

    def test_errors_of_the_conversion_keep_their_order(self):
        long_string = T.StructType([T.StructField("a", T.LongType()),
                                    T.StructField("b", T.StringType())])
        string_long = T.StructType([T.StructField("a", T.StringType()),
                                    T.StructField("b", T.LongType())])
        required = T.StructType([T.StructField("a", T.LongType(), False)])
        no_nulls = T.StructType([T.StructField("a", T.ArrayType(T.LongType(), False))])
        cases = [
            ([(1, "a"), (2, "\ud800")], long_string, UnicodeEncodeError),
            ([(1, "a"), (1 << 64, "b")], long_string, OverflowError),
            ([(1, "a"), (True, "b")], long_string, TypeError),
            ([(1,), (None,)], required, PySparkValueError),
            ([([1],), ([1, None],)], no_nulls, PySparkValueError),
            # The first error is that of the first column, whichever row it is in.
            ([(1, "\ud800"), (1 << 64, "b")], long_string, OverflowError),
            ([("\ud800", 1), ("b", 1 << 64)], string_long, UnicodeEncodeError),
            # The width of every row is checked before any value is converted.
            ([(None,), ()], required, PySparkValueError),
        ]
        for data, schema, error in cases:
            with self.subTest(data=repr(data)), self.assertRaises(error) as caught:
                self.spark.createDataFrame(data, schema)
            if data[-1] == ():
                self.assertEqual(caught.exception.getCondition(), "AXIS_LENGTH_MISMATCH")
        self.assertEqual(self.captured, [])


if __name__ == "__main__":
    unittest.main()
