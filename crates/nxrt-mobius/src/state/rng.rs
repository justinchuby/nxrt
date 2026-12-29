//! Portable Philox4x32-10 blocks and FP32 distribution transforms.
use super::{BundleField, BundleSpec, StateBundle, invalid};
use crate::{
    Result,
    builder::{GraphBuilder, Input, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, TensorData};
use std::{collections::BTreeSet, num::NonZeroU64};

const WORDS: usize = 6;

/// Caller-owned root key for the noncryptographic Random123 Philox4x32-10 profile.
/// A state tensor is UINT32[6]: block low/high, stream low/high, key low/high.
#[derive(Clone, Copy)]
pub struct PhiloxSeed(u64);

impl PhiloxSeed {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn root(self) -> [u32; WORDS] {
        self.stream(0)
    }

    /// Partition the root's counter space by absolute logical labels, not by
    /// worker/batch order. Zero belongs to the root and cannot be a child.
    /// Split does not consume any block. Use distinct labels for all branches
    /// of the same key that must generate independent blocks.
    pub fn split(self, labels: &[NonZeroU64]) -> Result<Vec<[u32; WORDS]>> {
        let mut seen = BTreeSet::new();
        labels.iter().map(|label| {
            if !seen.insert(*label) {
                return Err(invalid(format!("duplicate Philox stream label {label}; assign each child a distinct nonzero logical label")));
            }
            Ok(self.stream(label.get()))
        }).collect()
    }

    fn stream(self, label: u64) -> [u32; WORDS] {
        [
            0,
            0,
            label as u32,
            (label >> 32) as u32,
            self.0 as u32,
            (self.0 >> 32) as u32,
        ]
    }
}

/// The output interpretation of one explicit stream. Every variant consumes
/// one Philox block per four elements, rounding up once per draw.
#[derive(Clone, Copy, Debug)]
pub enum RngDistribution {
    /// UINT32 lanes in Random123 order.
    Raw,
    /// FP32 values in [0, 1) from the high 24 bits of each lane.
    Uniform,
    /// Standard normal FP32 values from adjacent lanes via Box-Muller.
    /// Transcendental rounding can differ across providers.
    Normal,
}

/// A graph-local version of the caller's explicit Philox stream.
#[derive(Clone, Debug)]
pub struct RngState(StateBundle);

impl RngState {
    /// A stream belongs to this exact profile even when a different algorithm
    /// would fit in the same six words.
    pub const SCHEMA: &'static str = "pkg.nxrt.philox4x32-10.v1";
    pub const FIELD: &'static str = "stream";

    fn draw(
        &self,
        op: &mut OpBuilder<'_>,
        emit: impl FnOnce(&mut OpBuilder<'_>, &Value) -> Result<(Value, Value)>,
    ) -> Result<(Value, Self)> {
        let fields = self.0.read(op)?;
        let (samples, words) = emit(op, &fields[0])?;
        let next = self.0.replace(op, &[(Self::FIELD, &words)])?;
        Ok((samples, Self(next)))
    }
}

impl GraphBuilder {
    /// Declare one caller-supplied opaque stream. No implicit seed or feedback.
    pub fn rng_input(&mut self, name: &str) -> Result<RngState> {
        self.bundle_input(
            name,
            BundleSpec {
                schema: RngState::SCHEMA.into(),
                fields: vec![BundleField {
                    name: RngState::FIELD.into(),
                    shape: vec![WORDS.into()],
                    dtype: DataType::Uint32,
                }],
            },
        )
        .map(RngState)
    }

    /// Expose a successor. The graph determines its source and the caller
    /// chooses which branch to publish.
    pub fn rng_output(&mut self, name: &str, next: &RngState) -> Result<()> {
        self.bundle_output(name, &next.0)
    }
}

fn scalar(op: &mut OpBuilder<'_>, value: u64) -> Result<Value> {
    op.constant(&TensorData::from_raw(
        DataType::Uint64,
        vec![],
        value.to_le_bytes().to_vec(),
    ))
}

fn binary(op: &mut OpBuilder<'_>, name: &str, x: &Value, y: &Value) -> Result<Value> {
    op.onnx(name, &[x.into(), y.into()], &[])
}

fn high(op: &mut OpBuilder<'_>, x: &Value, shift: &Value) -> Result<Value> {
    op.onnx(
        "BitShift",
        &[x.into(), shift.into()],
        &[("direction", Attribute::String(b"RIGHT".to_vec()))],
    )
}

fn low(op: &mut OpBuilder<'_>, x: &Value, mask: &Value) -> Result<Value> {
    binary(op, "BitwiseAnd", x, mask)
}

fn xor3(op: &mut OpBuilder<'_>, a: &Value, b: &Value, c: &Value) -> Result<Value> {
    let ab = binary(op, "BitwiseXor", a, b)?;
    binary(op, "BitwiseXor", &ab, c)
}

// Stack scalar state words or parallel sample columns along the last axis.
fn stack(op: &mut OpBuilder<'_>, values: &[Value]) -> Result<Value> {
    let parts = values
        .iter()
        .map(|v| op.onnx("Unsqueeze", &[v.into(), Input::Ints(&[-1])], &[]))
        .collect::<Result<Vec<_>>>()?;
    let inputs = parts.iter().map(Input::Value).collect::<Vec<_>>();
    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(-1))])
}

fn words(op: &mut OpBuilder<'_>, values: &[Value]) -> Result<Value> {
    let words = values
        .iter()
        .map(|v| op.cast(v, DataType::Uint32))
        .collect::<Result<Vec<_>>>()?;
    stack(op, &words)
}

// The offset can exceed 32 bits. Add its carry to the high half, never
// to the stream label. The offset is bounded by ceil(INT64_MAX / 4).
fn advance(
    op: &mut OpBuilder<'_>,
    counter: &[Value; 4],
    offset: &Value,
    mask: &Value,
    shift: &Value,
) -> Result<[Value; 2]> {
    let sum = op.add(&counter[0], offset)?;
    let lo = low(op, &sum, mask)?;
    let carry = high(op, &sum, shift)?;
    let hi = op.add(&counter[1], &carry)?;
    Ok([lo, low(op, &hi, mask)?])
}

// Reject an invalid request before adding a StateRead to the graph.
struct DrawShape<'a> {
    shape: &'a [usize],
    dims: Vec<i64>,
    n: i64,
}

impl<'a> DrawShape<'a> {
    fn new(shape: &'a [usize]) -> Result<Self> {
        let dims = shape
            .iter()
            .map(|&d| {
                i64::try_from(d).map_err(|_| {
                    invalid("Philox dimension exceeds INT64; reduce the requested extent")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let n = dims
            .iter()
            .try_fold(1_i64, |n, &d| n.checked_mul(d))
            .filter(|&n| n <= isize::MAX as i64 / 4)
            .ok_or_else(|| {
                invalid(
                    "Philox output exceeds addressable tensor bytes; reduce the requested shape",
                )
            })?;
        Ok(Self { shape, dims, n })
    }
}

impl OpBuilder<'_> {
    /// Draw one row-major tensor. An empty dimension consumes no blocks,
    /// a scalar consumes one. Discard the final block's unused lanes.
    /// The counter wraps modulo 2^64. Retire the stream before reusing blocks.
    pub fn rng_draw(
        &mut self,
        state: &RngState,
        shape: &[usize],
        distribution: RngDistribution,
    ) -> Result<(Value, RngState)> {
        let checked = DrawShape::new(shape)?;
        state.draw(self, |op, input| {
            op.draw_fixed(input, checked, distribution)
        })
    }

    fn check_stream(&self, input: &Value) -> Result<()> {
        if !self.type_info(input)?.is_some_and(|ty| {
            ty.dtype == DataType::Uint32
                && ty.rank() == 1
                && ty.shape[0].as_const() == Some(WORDS as i64)
        }) {
            return Err(invalid(
                "Philox needs a UINT32[6] stream with counter, label and key",
            ));
        }
        Ok(())
    }

    /// Expand a scalar UINT64 key to the same root stream as PhiloxSeed::root.
    pub fn philox_root(&mut self, seed: &Value) -> Result<Value> {
        if !self
            .type_info(seed)?
            .is_some_and(|ty| ty.dtype == DataType::Uint64 && ty.rank() == 0)
        {
            return Err(invalid("Philox seed must be a UINT64 scalar"));
        }
        let shift = scalar(self, 32)?;
        let mask = scalar(self, u32::MAX.into())?;
        let lo = low(self, seed, &mask)?;
        let hi = high(self, seed, &shift)?;
        let prefix = self.constant(&TensorData::from_raw(
            DataType::Uint32,
            vec![4],
            vec![0; 16],
        ))?;
        let key = words(self, &[lo, hi])?;
        self.onnx(
            "Concat",
            &[(&prefix).into(), (&key).into()],
            &[("axis", Attribute::Int(0))],
        )
    }

    /// Tensor operation for an ONNX loop body, a composite tuple or a portable graph.
    /// Supply one UINT32[6] stream and bind its complete successor.
    pub fn philox_draw(
        &mut self,
        input: &Value,
        shape: &[usize],
        distribution: RngDistribution,
    ) -> Result<(Value, Value)> {
        self.check_stream(input)?;
        self.draw_fixed(input, DrawShape::new(shape)?, distribution)
    }

    /// Sample a terminal tensor from an explicit stream. This does not
    /// advance the input. Use philox_draw when a later draw needs its successor.
    pub fn philox_samples(
        &mut self,
        input: &Value,
        shape: &[usize],
        distribution: RngDistribution,
    ) -> Result<Value> {
        self.check_stream(input)?;
        Ok(self
            .fixed_samples(input, DrawShape::new(shape)?, distribution, false)?
            .0)
    }

    fn draw_fixed(
        &mut self,
        input: &Value,
        shape: DrawShape<'_>,
        distribution: RngDistribution,
    ) -> Result<(Value, Value)> {
        let (samples, next) = self.fixed_samples(input, shape, distribution, true)?;
        Ok((samples, next.expect("requested Philox successor")))
    }

    fn fixed_samples(
        &mut self,
        input: &Value,
        DrawShape { shape, dims, n }: DrawShape<'_>,
        distribution: RngDistribution,
        successor: bool,
    ) -> Result<(Value, Option<Value>)> {
        if n == 0 {
            let dtype = match distribution {
                RngDistribution::Raw => DataType::Uint32,
                _ => DataType::Float32,
            };
            let empty = self.constant(&TensorData::from_raw(dtype, shape.to_vec(), Vec::new()))?;
            let next = successor
                .then(|| self.unary("Identity", input))
                .transpose()?;
            return Ok((empty, next));
        }
        let blocks = (n + 3) / 4;
        let (mut samples, next) = self.philox(
            input,
            (blocks > 1).then_some(Input::I64(blocks)),
            distribution,
            successor,
        )?;
        if n % 4 != 0 {
            samples = self.onnx(
                "Slice",
                &[(&samples).into(), Input::Ints(&[0]), Input::Ints(&[n])],
                &[],
            )?;
        }
        if dims.len() != 1 {
            samples = self.reshape_to(&samples, &dims)?;
        }
        Ok((samples, next))
    }

    /// Draw the shape of a tensor at execution time. Only its shape matters.
    /// Each call consumes ceil(Size(like) / 4) blocks from one logical stream.
    pub fn rng_draw_like(
        &mut self,
        state: &RngState,
        like: &Value,
        distribution: RngDistribution,
    ) -> Result<(Value, RngState)> {
        self.builder.check(like)?;
        state.draw(self, |op, input| op.draw_like(input, like, distribution))
    }

    /// Tensor counterpart of rng_draw_like. Only the shape of like is read.
    pub fn philox_draw_like(
        &mut self,
        input: &Value,
        like: &Value,
        distribution: RngDistribution,
    ) -> Result<(Value, Value)> {
        self.draw_like(input, like, distribution)
    }

    fn draw_like(
        &mut self,
        input: &Value,
        like: &Value,
        distribution: RngDistribution,
    ) -> Result<(Value, Value)> {
        let shape = self.shape(like)?;
        let size = self.unary("Size", like)?;
        let (samples, next) = self.sized_samples(input, &shape, &size, distribution, true)?;
        Ok((samples, next.expect("requested Philox successor")))
    }

    /// Use an already validated shape and element count without materializing a template.
    pub(crate) fn philox_samples_sized(
        &mut self,
        input: &Value,
        shape: &Value,
        size: &Value,
        distribution: RngDistribution,
    ) -> Result<Value> {
        Ok(self
            .sized_samples(input, shape, size, distribution, false)?
            .0)
    }

    fn sized_samples(
        &mut self,
        input: &Value,
        shape: &Value,
        size: &Value,
        distribution: RngDistribution,
        successor: bool,
    ) -> Result<(Value, Option<Value>)> {
        self.check_stream(input)?;
        // Keep ceil(n/4) exact for the full INT64 Size range without n+3.
        let inputs = [size.into(), Input::I64(4)];
        let full = self.onnx("Div", &inputs, &[])?;
        let lanes = self.onnx("Mod", &inputs, &[])?;
        let tail = self.onnx("Min", &[(&lanes).into(), Input::I64(1)], &[])?;
        let blocks = self.add(&full, &tail)?;
        let (samples, next) =
            self.philox(input, Some((&blocks).into()), distribution, successor)?;
        let end = self.onnx("Unsqueeze", &[size.into(), Input::Ints(&[0])], &[])?;
        let live = self.onnx(
            "Slice",
            &[(&samples).into(), Input::Ints(&[0]), (&end).into()],
            &[],
        )?;
        let output = self.onnx(
            "Reshape",
            &[(&live).into(), shape.into()],
            &[("allowzero", Attribute::Int(1))],
        )?;
        Ok((output, next))
    }

    // A single known block needs no Range or vector reshaping. Otherwise
    // evaluate all counters in parallel with one copy of the ten rounds.
    fn philox(
        &mut self,
        input: &Value,
        blocks: Option<Input<'_>>,
        distribution: RngDistribution,
        successor: bool,
    ) -> Result<(Value, Option<Value>)> {
        let mut read = |i| {
            let word = self.onnx("Gather", &[input.into(), Input::I64(i)], &[])?;
            self.cast(&word, DataType::Uint64)
        };
        let mut counter = [read(0)?, read(1)?, read(2)?, read(3)?];
        let mut keys = [read(4)?, read(5)?];
        let mask = scalar(self, u32::MAX.into())?;
        let shift = scalar(self, 32)?;
        // Derive a published successor from the scalar starting counter,
        // before the lanes are expanded to independent block offsets.
        let next = if successor {
            let count = match blocks {
                Some(limit) => self.onnx(
                    "Cast",
                    &[limit],
                    &[("to", Attribute::Int(DataType::Uint64.to_onnx().into()))],
                )?,
                None => scalar(self, 1)?,
            };
            let [next_low, next_high] = advance(self, &counter, &count, &mask, &shift)?;
            Some(words(
                self,
                &[
                    next_low,
                    next_high,
                    counter[2].clone(),
                    counter[3].clone(),
                    keys[0].clone(),
                    keys[1].clone(),
                ],
            )?)
        } else {
            None
        };
        if let Some(limit) = blocks {
            let offsets = self.onnx("Range", &[Input::I64(0), limit, Input::I64(1)], &[])?;
            let offsets = self.cast(&offsets, DataType::Uint64)?;
            [counter[0], counter[1]] = advance(self, &counter, &offsets, &mask, &shift)?;
        }
        let multipliers = [scalar(self, 0xd251_1f53)?, scalar(self, 0xcd9e_8d57)?];
        let weyl = [scalar(self, 0x9e37_79b9)?, scalar(self, 0xbb67_ae85)?];
        // Widen each 32x32 product so every ONNX integer operation is exact.
        for round in 0..10 {
            let p0 = self.mul(&counter[0], &multipliers[0])?;
            let p1 = self.mul(&counter[2], &multipliers[1])?;
            let h0 = high(self, &p0, &shift)?;
            let h1 = high(self, &p1, &shift)?;
            counter = [
                xor3(self, &h1, &counter[1], &keys[0])?,
                low(self, &p1, &mask)?,
                xor3(self, &h0, &counter[3], &keys[1])?,
                low(self, &p0, &mask)?,
            ];
            if round != 9 {
                for (key, step) in keys.iter_mut().zip(&weyl) {
                    let sum = self.add(key, step)?;
                    *key = low(self, &sum, &mask)?;
                }
            }
        }
        let mut raw = words(self, &counter)?;
        if blocks.is_some() {
            raw = self.reshape_to(&raw, &[-1])?;
        }
        let samples = match distribution {
            RngDistribution::Raw => raw,
            RngDistribution::Uniform => self.uniform(&raw)?,
            RngDistribution::Normal => self.normal(&raw)?,
        };
        Ok((samples, next))
    }

    fn uniform(&mut self, raw: &Value) -> Result<Value> {
        let bits = self.cast(raw, DataType::Uint64)?;
        let shift = scalar(self, 8)?;
        let top = high(self, &bits, &shift)?;
        let values = self.cast(&top, DataType::Float32)?;
        self.onnx(
            "Mul",
            &[(&values).into(), Input::F32(1.0 / 16_777_216.0)],
            &[],
        )
    }

    fn normal(&mut self, raw: &Value) -> Result<Value> {
        let bits = self.cast(raw, DataType::Uint64)?;
        let shift = scalar(self, 9)?;
        let top = high(self, &bits, &shift)?;
        let values = self.cast(&top, DataType::Float32)?;
        // All 23-bit bin midpoints are exact in FP32 and strictly inside
        // (0,1), including the first and last bin. No rejection or log(0).
        let mid = self.onnx("Add", &[(&values).into(), Input::F32(0.5)], &[])?;
        let u = self.onnx("Mul", &[(&mid).into(), Input::F32(1.0 / 8_388_608.0)], &[])?;
        let pairs = self.reshape_to(&u, &[-1, 2])?;
        let mut lane = |i| {
            self.onnx(
                "Gather",
                &[(&pairs).into(), Input::I64(i)],
                &[("axis", Attribute::Int(1))],
            )
        };
        let r = lane(0)?;
        let theta = lane(1)?;
        let log = self.unary("Log", &r)?;
        let squared = self.onnx("Mul", &[(&log).into(), Input::F32(-2.)], &[])?;
        let radius = self.unary("Sqrt", &squared)?;
        let angle = self.onnx(
            "Mul",
            &[(&theta).into(), Input::F32(std::f32::consts::TAU)],
            &[],
        )?;
        let cos = self.unary("Cos", &angle)?;
        let sin = self.unary("Sin", &angle)?;
        let x = self.mul(&radius, &cos)?;
        let y = self.mul(&radius, &sin)?;
        let pairs = stack(self, &[x, y])?;
        self.reshape_to(&pairs, &[-1])
    }
}
