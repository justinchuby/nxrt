//! Portable Philox4x32-10 blocks and FP32 distribution transforms.
use super::{Edge, Port, group, invalid};
use crate::{
    Result,
    builder::{GraphBuilder, Input, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, TensorData};
use nxrt_metadata::{StateAliasing, StateKind, StateUpdate};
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

/// A graph-local version of the caller's explicit Philox stream.
#[derive(Clone, Debug)]
pub struct RngState(Edge<1>);

impl GraphBuilder {
    /// Declares caller-supplied state; there is deliberately no implicit seed.
    pub fn rng_input(&mut self, name: &str, input: &str, next: &str) -> Result<RngState> {
        let group = group(
            name.into(),
            StateKind::Recurrent,
            "explicit",
            StateUpdate::Replace,
            StateAliasing::Forbidden,
            None,
        );
        self.declare(
            group,
            [Port {
                input: input.into(),
                output: next.into(),
                shape: vec![WORDS.into()],
                dtype: DataType::Uint32,
                role: None,
                layer: None,
                batch_axis: None,
                initial: None,
                empty_axis: None,
                growth: None,
            }],
        )
        .map(RngState)
    }

    pub fn rng_output(&mut self, input: &RngState, next: &RngState) -> Result<()> {
        self.bind(&input.0, &next.0)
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

fn words(op: &mut OpBuilder<'_>, values: &[Value]) -> Result<Value> {
    let parts = values
        .iter()
        .map(|v| {
            let word = op.cast(v, DataType::Uint32)?;
            op.onnx("Unsqueeze", &[(&word).into(), Input::Ints(&[0])], &[])
        })
        .collect::<Result<Vec<_>>>()?;
    let inputs = parts.iter().map(Input::Value).collect::<Vec<_>>();
    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(0))])
}

impl OpBuilder<'_> {
    /// Draw exactly four raw UINT32 lanes, in Random123 order. Each call
    /// consumes one block, even if samples are unused. The block index wraps
    /// modulo 2^64 independently of the stream selector; never reuse an
    /// exhausted stream. There is no distribution transform in this profile.
    pub fn rng_draw_block(&mut self, state: &RngState) -> Result<(Value, RngState)> {
        self.builder.check_write(&state.0)?;
        let [input] = &state.0.values;
        let mut read = |i| {
            let word = self.onnx("Gather", &[input.into(), Input::I64(i)], &[])?;
            self.cast(&word, DataType::Uint64)
        };
        let mut counter = [read(0)?, read(1)?, read(2)?, read(3)?];
        let mut keys = [read(4)?, read(5)?];
        let mask = scalar(self, u32::MAX.into())?;
        let shift = scalar(self, 32)?;
        let one = scalar(self, 1)?;
        let add_low = self.add(&counter[0], &one)?;
        let next_low = low(self, &add_low, &mask)?;
        let carry = high(self, &add_low, &shift)?;
        let add_high = self.add(&counter[1], &carry)?;
        let next_high = low(self, &add_high, &mask)?;
        let next = words(
            self,
            &[
                next_low,
                next_high,
                counter[2].clone(),
                counter[3].clone(),
                keys[0].clone(),
                keys[1].clone(),
            ],
        )?;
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
        Ok((words(self, &counter)?, RngState(state.0.successor([next]))))
    }

    /// Four FP32 values in [0,1) using the high 24 bits of each Philox lane.
    /// Consumes exactly one block. Slicing the output discards unused lanes.
    pub fn rng_uniform_block(&mut self, state: &RngState) -> Result<(Value, RngState)> {
        let (raw, next) = self.rng_draw_block(state)?;
        let bits = self.cast(&raw, DataType::Uint64)?;
        let shift = scalar(self, 8)?;
        let top = high(self, &bits, &shift)?;
        let values = self.cast(&top, DataType::Float32)?;
        let unit = self.onnx(
            "Mul",
            &[(&values).into(), Input::F32(1.0 / 16_777_216.0)],
            &[],
        )?;
        Ok((unit, next))
    }

    /// Four standard normal FP32 samples, one block, no retained variates.
    /// Box-Muller uses adjacent lanes as radius and angle. Transcendentals
    /// may differ in the last bits across providers. State advance is exact.
    pub fn rng_normal_block(&mut self, state: &RngState) -> Result<(Value, RngState)> {
        let (raw, next) = self.rng_draw_block(state)?;
        let bits = self.cast(&raw, DataType::Uint64)?;
        let shift = scalar(self, 9)?;
        let top = high(self, &bits, &shift)?;
        let values = self.cast(&top, DataType::Float32)?;
        // All 23-bit bin midpoints are exact in FP32 and strictly inside
        // (0,1), including the first and last bin. No rejection or log(0).
        let mid = self.onnx("Add", &[(&values).into(), Input::F32(0.5)], &[])?;
        let u = self.onnx("Mul", &[(&mid).into(), Input::F32(1.0 / 8_388_608.0)], &[])?;
        let r = self.onnx("Gather", &[(&u).into(), Input::Ints(&[0, 2])], &[])?;
        let theta = self.onnx("Gather", &[(&u).into(), Input::Ints(&[1, 3])], &[])?;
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
        let parts = self.onnx(
            "Concat",
            &[(&x).into(), (&y).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let samples = self.onnx(
            "Gather",
            &[(&parts).into(), Input::Ints(&[0, 2, 1, 3])],
            &[],
        )?;
        Ok((samples, next))
    }
}
