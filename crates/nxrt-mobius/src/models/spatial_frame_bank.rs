//! Read selected frame entries and replace one slot in a versioned spatial memory bank.

use super::absolute_seq2seq::unsqueeze;
use crate::{
    MobiusError, Result,
    builder::{BundleField, BundleSpec, GraphBuilder, Input, Limits, Parameter, Value},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct SpatialFrameBank {
    pub capacity: NonZeroUsize,
    pub pixels: NonZeroUsize,
    pub memory_width: NonZeroUsize,
    pub pointer_width: NonZeroUsize,
}

impl SpatialFrameBank {
    pub fn build(&self, temporal_positions: &Parameter, limits: Limits) -> Result<Graph> {
        self.build_graph(true, Some(temporal_positions), limits)
    }

    pub fn build_read(&self, temporal_positions: &Parameter, limits: Limits) -> Result<Graph> {
        self.build_graph(false, Some(temporal_positions), limits)
    }

    pub fn build_write(&self, limits: Limits) -> Result<Graph> {
        self.build_graph(true, None, limits)
    }

    fn build_graph(
        &self,
        write: bool,
        temporal_positions: Option<&Parameter>,
        limits: Limits,
    ) -> Result<Graph> {
        if [
            self.capacity,
            self.pixels,
            self.memory_width,
            self.pointer_width,
        ]
        .iter()
        .any(|dim| i64::try_from(dim.get()).is_err())
        {
            return Err(MobiusError::InvalidArgument(
                "frame bank capacity and field extents must fit ONNX Int64".into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name(match (write, temporal_positions.is_some()) {
            (true, true) => "spatial_frame_bank",
            (true, false) => "spatial_frame_write",
            (false, _) => "spatial_frame_read",
        });
        let batch = graph.symbol("batch")?;
        let spatial = vec![
            self.pixels.get().into(),
            batch,
            self.memory_width.get().into(),
        ];
        let pointer = vec![batch, self.pointer_width.get().into()];
        let entries = [
            (
                "features",
                "frame_features",
                DataType::BFloat16,
                spatial.clone(),
            ),
            ("positions", "frame_positions", DataType::Float32, spatial),
            ("pointers", "frame_pointer", DataType::Float32, pointer),
        ];
        let prior = graph.bundle_input(
            "prior_frames",
            BundleSpec {
                schema: "nxrt.spatial_frame_bank.v1".into(),
                fields: entries
                    .iter()
                    .map(|(field, _, dtype, shape)| {
                        let mut shape = shape.clone();
                        shape.insert(0, self.capacity.get().into());
                        BundleField {
                            name: (*field).into(),
                            dtype: *dtype,
                            shape,
                        }
                    })
                    .collect(),
            },
        )?;
        let update = if write {
            Some(graph.input("write_slot", DataType::Int64, vec![1.into()])?)
        } else {
            None
        };
        let reads = if temporal_positions.is_some() {
            let frames = graph.symbol("selected_frames")?;
            let pointer_frames = graph.symbol("selected_pointer_frames")?;
            Some([
                graph.input("read_slots", DataType::Int64, vec![frames])?,
                graph.input("read_pointer_slots", DataType::Int64, vec![pointer_frames])?,
                graph.input("relative_offsets", DataType::Int64, vec![frames])?,
            ])
        } else {
            None
        };
        let mut inputs = Vec::new();
        if write {
            for (field, input, dtype, shape) in entries {
                inputs.push((field, graph.input(input, dtype, shape)?));
            }
        }
        let mut op = graph.ops();
        let fields = prior.read(&mut op)?;
        let gather = |op: &mut crate::builder::OpBuilder<'_>, x: &Value, idx: &Value| {
            op.onnx(
                "Gather",
                &[x.into(), idx.into()],
                &[("axis", Attribute::Int(0))],
            )
        };
        let outputs = if let (Some([selected, selected_pointers, offsets]), Some(temporal)) =
            (reads, temporal_positions)
        {
            let features = gather(&mut op, &fields[0], &selected)?;
            let positions = gather(&mut op, &fields[1], &selected)?;
            let pointers = gather(&mut op, &fields[2], &selected_pointers)?;
            let offsets = op.onnx("Sub", &[(&offsets).into(), Input::I64(1)], &[])?;
            let temporal = read_parameter(&mut op, temporal, DataType::Float32)?;
            let temporal = gather(&mut op, &temporal, &offsets)?;
            let positions = op.add(&positions, &temporal)?;
            Some([features, positions, pointers])
        } else {
            None
        };
        let next = if let Some(update) = update {
            let update = op.reshape_to(&update, &[1, 1])?;
            let mut next_fields = Vec::new();
            for ((field, entry), old) in inputs.iter().zip(fields.iter()) {
                let entry = unsqueeze(&mut op, entry, &[0])?;
                let updated = op.onnx(
                    "ScatterND",
                    &[old.into(), (&update).into(), (&entry).into()],
                    &[],
                )?;
                next_fields.push((*field, updated));
            }
            let bindings = next_fields
                .iter()
                .map(|(name, value)| (*name, value))
                .collect::<Vec<_>>();
            Some(prior.replace(&mut op, &bindings)?)
        } else {
            None
        };
        if let Some([features, positions, pointers]) = outputs {
            graph.output("memory_features", &features)?;
            graph.output("memory_positions", &positions)?;
            graph.output("frame_pointers", &pointers)?;
        }
        if let Some(next) = next {
            graph.bundle_output("next_frames", &next)?;
        }
        graph.finish()
    }
}
