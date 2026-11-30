// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, BooleanArray, new_null_array};
use datafusion::arrow::buffer::NullBuffer;
use datafusion::arrow::datatypes::{DataType, Float32Type, Float64Type};
use datafusion::arrow::row::{RowConverter, Rows, SortField};
use datafusion::common::utils::take_function_args;
use datafusion::common::{Result, ScalarValue, exec_err, plan_err};
use datafusion::logical_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};

const SPARK_WIRE_VERSION: &[u8] = b"df.dist.spark-array.v1";
const STARROCKS_WIRE_VERSION: &[u8] = b"df.dist.starrocks-array.v1";

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Predicate {
    Contains,
    Overlap,
}

impl Predicate {
    fn name(self) -> &'static str {
        match self {
            Self::Contains => "array_contains",
            Self::Overlap => "arrays_overlap",
        }
    }

    fn udf(self, spark: bool) -> Arc<ScalarUDF> {
        let signature = match self {
            Self::Contains => Signature::array_and_element(Volatility::Immutable),
            Self::Overlap => Signature::arrays(2, None, Volatility::Immutable),
        };
        Arc::new(ScalarUDF::from(ArrayPredicate {
            predicate: self,
            signature,
            spark,
        }))
    }
}

pub(crate) fn functions(spark: bool) -> [Arc<ScalarUDF>; 2] {
    [
        Predicate::Contains.udf(spark),
        Predicate::Overlap.udf(spark),
    ]
}

pub(crate) fn encode(udf: &ScalarUDF, buf: &mut Vec<u8>) {
    if let Some(function) = udf.inner().downcast_ref::<ArrayPredicate>() {
        let version = if function.spark {
            SPARK_WIRE_VERSION
        } else {
            STARROCKS_WIRE_VERSION
        };
        buf.extend_from_slice(version);
    }
}

pub(crate) fn decode(name: &str, buf: &[u8]) -> Option<Result<Arc<ScalarUDF>>> {
    let predicate = match name {
        "array_contains" => Predicate::Contains,
        "arrays_overlap" => Predicate::Overlap,
        _ => return None,
    };
    if buf.is_empty() {
        return None;
    }
    Some(match buf {
        SPARK_WIRE_VERSION => Ok(predicate.udf(true)),
        STARROCKS_WIRE_VERSION => Ok(predicate.udf(false)),
        _ => plan_err!("Unsupported array predicate wire version for {name}"),
    })
}

#[derive(Debug, Eq, Hash, PartialEq)]
struct ArrayPredicate {
    predicate: Predicate,
    signature: Signature,
    spark: bool,
}

impl ScalarUDFImpl for ArrayPredicate {
    fn name(&self) -> &str {
        self.predicate.name()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [left, right] = take_function_args(self.name(), &args.args)?;
        let (left_scalar, right_scalar) = (
            matches!(left, ColumnarValue::Scalar(_)),
            matches!(right, ColumnarValue::Scalar(_)),
        );
        let lhs = left.to_array(if left_scalar { 1 } else { args.number_rows })?;
        let rhs = right.to_array(if right_scalar { 1 } else { args.number_rows })?;
        let null_search = !self.spark && self.predicate == Predicate::Contains;
        if lhs.data_type().is_null() || (rhs.data_type().is_null() && !null_search) {
            return Ok(ColumnarValue::Scalar(ScalarValue::Boolean(None)));
        }

        let lhs = Elements::list(lhs.as_ref())?;
        let rhs = if rhs.data_type().is_null() {
            new_null_array(lhs.values.data_type(), rhs.len())
        } else {
            rhs
        };
        let rhs = match self.predicate {
            Predicate::Contains => Elements::singleton(rhs, self.spark),
            Predicate::Overlap => Elements::list(rhs.as_ref())?,
        };
        let normalize_zero = !self.spark || self.predicate == Predicate::Contains;
        let left_values = normalize_floats(&lhs.values, normalize_zero);
        let right_values = normalize_floats(&rhs.values, normalize_zero);
        let converter =
            RowConverter::new(vec![SortField::new(left_values.data_type().clone())])?;
        let left_keys = converter.convert_columns(&[left_values])?;
        let right_keys = converter.convert_columns(&[right_values])?;
        // Arrow's NullArray and dictionary values can be logically NULL without
        // a physical validity bitmap. StarRocks compares their encoded keys.
        let left_nulls = if self.spark {
            lhs.values.logical_nulls()
        } else {
            None
        };
        let right_nulls = if self.spark {
            rhs.values.logical_nulls()
        } else {
            None
        };
        let compare = |row| {
            let i = if left_scalar { 0 } else { row };
            let j = if right_scalar { 0 } else { row };
            intersect(
                (lhs.range(i)?, left_nulls.as_ref(), &left_keys),
                (rhs.range(j)?, right_nulls.as_ref(), &right_keys),
            )
        };
        if left_scalar && right_scalar {
            return Ok(ColumnarValue::Scalar(ScalarValue::Boolean(compare(0))));
        }
        Ok(ColumnarValue::Array(Arc::new(
            (0..args.number_rows).map(compare).collect::<BooleanArray>(),
        )))
    }
}

struct Elements {
    values: ArrayRef,
    offsets: Vec<usize>,
    nulls: Option<NullBuffer>,
}

impl Elements {
    fn list(array: &dyn Array) -> Result<Self> {
        let (values, mut offsets) = match array.data_type() {
            DataType::List(_) => {
                let list = array.as_list::<i32>();
                (
                    list.values(),
                    list.value_offsets()
                        .iter()
                        .map(|&n| n as usize)
                        .collect::<Vec<_>>(),
                )
            }
            DataType::LargeList(_) => {
                let list = array.as_list::<i64>();
                (
                    list.values(),
                    list.value_offsets().iter().map(|&n| n as usize).collect(),
                )
            }
            DataType::FixedSizeList(_, width) => {
                let list = array.as_fixed_size_list();
                (
                    list.values(),
                    (0..=list.len()).map(|i| i * (*width as usize)).collect(),
                )
            }
            other => return exec_err!("Expected an array argument, found {other}"),
        };
        let start = offsets[0];
        let length = offsets[offsets.len() - 1] - start;
        for offset in &mut offsets {
            *offset -= start;
        }
        Ok(Self {
            values: values.slice(start, length),
            offsets,
            nulls: array.nulls().cloned(),
        })
    }

    fn singleton(values: ArrayRef, propagate_null: bool) -> Self {
        Self {
            offsets: (0..=values.len()).collect(),
            nulls: propagate_null.then(|| values.logical_nulls()).flatten(),
            values,
        }
    }

    fn range(&self, row: usize) -> Option<Range<usize>> {
        if self.nulls.as_ref().is_some_and(|nulls| nulls.is_null(row)) {
            return None;
        }
        Some(self.offsets[row]..self.offsets[row + 1])
    }
}

fn intersect<'a>(
    left: (Range<usize>, Option<&NullBuffer>, &'a Rows),
    right: (Range<usize>, Option<&NullBuffer>, &'a Rows),
) -> Option<bool> {
    let ((short, short_nulls, short_keys), (long, long_nulls, long_keys)) =
        if left.0.len() <= right.0.len() {
            (left, right)
        } else {
            (right, left)
        };
    if short.is_empty() {
        return Some(false);
    }
    // Only a non-null match can make Spark overlap true. A miss with a null
    // element on either side is unknown when neither input was empty.
    let mut saw_null = false;
    let mut seen = HashSet::with_capacity(short.len());
    for index in short {
        if short_nulls.is_some_and(|nulls| nulls.is_null(index)) {
            saw_null = true;
        } else {
            seen.insert(short_keys.row(index));
        }
    }
    for index in long {
        if long_nulls.is_some_and(|nulls| nulls.is_null(index)) {
            saw_null = true;
        } else if seen.contains(&long_keys.row(index)) {
            return Some(true);
        }
    }
    if saw_null { None } else { Some(false) }
}

fn normalize_floats(values: &ArrayRef, normalize_zero: bool) -> ArrayRef {
    // Spark overlap hashes floating-point elements using boxed equality, which
    // distinguishes signed zeros and canonicalizes NaNs. Contains uses ordering.
    match values.data_type() {
        DataType::Float32 => Arc::new(
            values
                .as_primitive::<Float32Type>()
                .unary::<_, Float32Type>(|n| {
                    if n.is_nan() {
                        f32::NAN
                    } else if normalize_zero && n == 0.0 {
                        0.0
                    } else {
                        n
                    }
                }),
        ),
        DataType::Float64 => Arc::new(
            values
                .as_primitive::<Float64Type>()
                .unary::<_, Float64Type>(|n| {
                    if n.is_nan() {
                        f64::NAN
                    } else if normalize_zero && n == 0.0 {
                        0.0
                    } else {
                        n
                    }
                }),
        ),
        _ => Arc::clone(values),
    }
}
