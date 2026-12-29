use super::{BundleField, BundleSpec, StateBundle, invalid};
use crate::{
    Result,
    builder::{GraphBuilder, Input, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType};
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug)]
pub enum WindowTail {
    Drop,
    ZeroPad,
}

/// One Float32 stream, axis 0, with frame origin at sample zero.
/// This profile has no gaps; hop must not exceed width.
#[derive(Clone, Copy, Debug)]
pub struct WindowSpec {
    pub width: NonZeroUsize,
    pub hop: NonZeroUsize,
    pub tail: WindowTail,
}

/// A bounded overlap buffer plus its sample cursor, next origin and EOS flag.
#[derive(Clone, Debug)]
pub struct WindowState {
    edge: StateBundle,
    spec: WindowSpec,
}

pub struct WindowOutput {
    pub frames: Value,
    pub origins: Value,
    /// False for malformed state, position overflow, or positive input after
    /// EOS. Rejected calls emit no frames and return all four inputs unchanged.
    pub accepted: Value,
    pub next: WindowState,
}

impl GraphBuilder {
    /// Declare one checkpoint for a stream with the specified width and hop.
    pub fn window_state_input(&mut self, name: &str, spec: WindowSpec) -> Result<WindowState> {
        if spec.hop > spec.width || spec.width.get() > i64::MAX as usize / 2 {
            return Err(invalid(format!(
                "streaming window requires 1 <= hop <= width <= INT64_MAX/2; got hop {} and width {}",
                spec.hop, spec.width
            )));
        }
        // Hop determines which origins are reachable. Tail policy changes
        // only the final emitted frames, so both policies can resume a prefix.
        let scalar = |name: &str, dtype| BundleField {
            name: name.into(),
            dtype,
            shape: vec![],
        };
        let edge = self.bundle_input(
            name,
            BundleSpec {
                schema: format!("pkg.nxrt.window.v1.w{}.h{}", spec.width, spec.hop),
                fields: vec![
                    BundleField {
                        name: "overlap".into(),
                        dtype: DataType::Float32,
                        shape: vec![(spec.width.get() - 1).into()],
                    },
                    scalar("cursor", DataType::Int64),
                    scalar("origin", DataType::Int64),
                    scalar("ended", DataType::Bool),
                ],
            },
        )?;
        Ok(WindowState { edge, spec })
    }

    /// Return a complete checkpoint. Inspect accepted before publishing it.
    pub fn window_state_output(&mut self, name: &str, next: &WindowState) -> Result<()> {
        self.bundle_output(name, &next.edge)
    }
}

impl OpBuilder<'_> {
    /// Append to a stream, optionally declaring EOS after the chunk. A zero
    /// length chunk by itself is not EOS, and repeated flush emits nothing.
    pub fn window_push(
        &mut self,
        chunk: &Value,
        state: &WindowState,
        end_of_stream: &Value,
    ) -> Result<WindowOutput> {
        for (value, dtype, rank, name) in [
            (chunk, DataType::Float32, 1, "chunk"),
            (end_of_stream, DataType::Bool, 0, "end_of_stream"),
        ] {
            if !self
                .type_info(value)?
                .is_some_and(|ty| ty.dtype == dtype && ty.rank() == rank)
            {
                return Err(invalid(format!(
                    "streaming window {name} requires rank {rank} and {dtype:?}"
                )));
            }
        }
        let width = state.spec.width.get() as i64;
        let hop = state.spec.hop.get() as i64;
        let fields = state.edge.read(self)?;
        let [overlap, cursor, origin, ended] = fields.as_slice() else {
            unreachable!("WindowState declares four fields")
        };
        let chunk_shape = self.shape(chunk)?;
        let count = self.onnx("Gather", &[(&chunk_shape).into(), Input::I64(0)], &[])?;
        let positive_origin = self.onnx("GreaterOrEqual", &[origin.into(), Input::I64(0)], &[])?;
        let cursor_order = self.onnx("GreaterOrEqual", &[cursor.into(), origin.into()], &[])?;
        let ordered = self.onnx(
            "And",
            &[(&positive_origin).into(), (&cursor_order).into()],
            &[],
        )?;
        let safe_origin = select(self, &ordered, origin.into(), Input::I64(0))?;
        let safe_cursor = select(self, &ordered, cursor.into(), Input::I64(0))?;
        let retained = self.sub(&safe_cursor, &safe_origin)?;
        let bounded = self.onnx("Less", &[(&retained).into(), Input::I64(width)], &[])?;
        let phase = self.onnx("Mod", &[(&safe_origin).into(), Input::I64(hop)], &[])?;
        let on_phase = self.onnx("Equal", &[(&phase).into(), Input::I64(0)], &[])?;
        // A positive origin implies we emitted the previous frame. It
        // ended at origin - hop + width, so the cursor must have reached
        // that point. Compare the overlap to avoid adding to a large cursor.
        let on_phase = if width > hop {
            let first = self.onnx("Equal", &[(&safe_origin).into(), Input::I64(0)], &[])?;
            let complete = self.onnx(
                "GreaterOrEqual",
                &[(&retained).into(), Input::I64(width - hop)],
                &[],
            )?;
            let reachable = self.onnx("Or", &[(&first).into(), (&complete).into()], &[])?;
            self.onnx("And", &[(&on_phase).into(), (&reachable).into()], &[])?
        } else {
            on_phase
        };
        let drained = self.onnx("Equal", &[(&retained).into(), Input::I64(0)], &[])?;
        // Some CPU backends implement Where only for numeric results.
        // A closed stream must be drained, an open one must be on phase.
        let open = self.unary("Not", ended)?;
        let closed_ok = self.onnx("And", &[ended.into(), (&drained).into()], &[])?;
        let open_ok = self.onnx("And", &[(&open).into(), (&on_phase).into()], &[])?;
        let correct_phase = self.onnx("Or", &[(&closed_ok).into(), (&open_ok).into()], &[])?;
        let valid = self.onnx("And", &[(&ordered).into(), (&bounded).into()], &[])?;
        let valid = self.onnx("And", &[(&valid).into(), (&correct_phase).into()], &[])?;
        let remaining = self.onnx(
            "Sub",
            &[Input::I64(i64::MAX - width), (&safe_cursor).into()],
            &[],
        )?;
        let fits = self.onnx("LessOrEqual", &[(&count).into(), (&remaining).into()], &[])?;
        let empty = self.onnx("Equal", &[(&count).into(), Input::I64(0)], &[])?;
        let can_consume = self.onnx("And", &[(&open).into(), (&fits).into()], &[])?;
        let allowed = self.onnx("Or", &[(&can_consume).into(), (&empty).into()], &[])?;
        let accepted = self.onnx("And", &[(&valid).into(), (&allowed).into()], &[])?;
        let apply = self.onnx("And", &[(&accepted).into(), (&open).into()], &[])?;
        let keep = select(self, &apply, (&retained).into(), Input::I64(0))?;
        let used = select(self, &apply, (&count).into(), Input::I64(0))?;
        let history = slice(self, overlap, Input::Ints(&[0]), &keep)?;
        let chunk = slice(self, chunk, Input::Ints(&[0]), &used)?;
        let joined = self.onnx(
            "Concat",
            &[(&history).into(), (&chunk).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let total = self.add(&keep, &used)?;
        let complete_bound = self.onnx("Sub", &[(&total).into(), Input::I64(width - 1)], &[])?;
        let bound = self.onnx("Max", &[(&complete_bound).into(), Input::I64(0)], &[])?;
        let rounded = self.onnx("Add", &[(&bound).into(), Input::I64(hop - 1)], &[])?;
        let full = self.onnx("Div", &[(&rounded).into(), Input::I64(hop)], &[])?;
        let advance = self.onnx("Mul", &[(&full).into(), Input::I64(hop)], &[])?;
        let flushing = self.onnx("And", &[(&apply).into(), end_of_stream.into()], &[])?;
        let frame_end = if matches!(state.spec.tail, WindowTail::ZeroPad) {
            let pending = self.sub(&total, &advance)?;
            let partial = self.onnx("Greater", &[(&pending).into(), Input::I64(0)], &[])?;
            let emit = self.onnx("And", &[(&flushing).into(), (&partial).into()], &[])?;
            let extra = select(self, &emit, Input::I64(1), Input::I64(0))?;
            self.add(&advance, &extra)?
        } else {
            advance.clone()
        };
        let starts = self.onnx(
            "Range",
            &[Input::I64(0), (&frame_end).into(), Input::I64(hop)],
            &[],
        )?;
        let origins = self.add(&starts, &safe_origin)?;
        let row = self.onnx("Unsqueeze", &[(&starts).into(), Input::Ints(&[1])], &[])?;
        let offsets = self.onnx(
            "Range",
            &[Input::I64(0), Input::I64(width), Input::I64(1)],
            &[],
        )?;
        let indices = self.add(&row, &offsets)?;
        let frame_input = if matches!(state.spec.tail, WindowTail::ZeroPad) {
            self.onnx(
                "Pad",
                &[(&joined).into(), Input::Ints(&[0, width - 1])],
                &[],
            )?
        } else {
            joined.clone()
        };
        let frames = self.onnx("Gather", &[(&frame_input).into(), (&indices).into()], &[])?;
        let tail_end = select(self, &flushing, (&advance).into(), (&total).into())?;
        let start = vector(self, &advance)?;
        let tail = slice(self, &joined, (&start).into(), &tail_end)?;
        let len = self.sub(&tail_end, &advance)?;
        let pad = self.onnx("Sub", &[Input::I64(width - 1), (&len).into()], &[])?;
        let pad = vector(self, &pad)?;
        let pads = self.onnx(
            "Concat",
            &[Input::Ints(&[0]), (&pad).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let tail = self.onnx("Pad", &[(&tail).into(), (&pads).into()], &[])?;
        // Dynamic pads hide the fixed extent from shape inference. A
        // singleton overlap would broadcast without constraining that extent.
        let tail = self.onnx(
            "Reshape",
            &[(&tail).into(), Input::Ints(&[width - 1])],
            &[("allowzero", Attribute::Int(1))],
        )?;
        let new_cursor = self.add(&safe_cursor, &used)?;
        let new_origin = self.add(&safe_origin, &advance)?;
        let new_origin = select(self, &flushing, (&new_cursor).into(), (&new_origin).into())?;
        let overlap = select(self, &apply, (&tail).into(), overlap.into())?;
        let cursor = select(self, &apply, (&new_cursor).into(), cursor.into())?;
        let origin = select(self, &apply, (&new_origin).into(), origin.into())?;
        let ended = self.onnx("Or", &[ended.into(), (&flushing).into()], &[])?;
        let next = state.edge.replace(
            self,
            &[
                ("overlap", &overlap),
                ("cursor", &cursor),
                ("origin", &origin),
                ("ended", &ended),
            ],
        )?;
        Ok(WindowOutput {
            frames,
            origins,
            accepted,
            next: WindowState {
                edge: next,
                spec: state.spec,
            },
        })
    }
}

fn select(
    op: &mut OpBuilder<'_>,
    condition: &Value,
    yes: Input<'_>,
    no: Input<'_>,
) -> Result<Value> {
    op.onnx("Where", &[condition.into(), yes, no], &[])
}

fn vector(op: &mut OpBuilder<'_>, value: &Value) -> Result<Value> {
    op.onnx("Unsqueeze", &[value.into(), Input::Ints(&[0])], &[])
}

fn slice(op: &mut OpBuilder<'_>, value: &Value, start: Input<'_>, end: &Value) -> Result<Value> {
    let end = vector(op, end)?;
    op.onnx(
        "Slice",
        &[value.into(), start, (&end).into(), Input::Ints(&[0])],
        &[],
    )
}
