//! The same compile-time declaration drives graph ports, binding budgets
//! and completion. A one-component context is not a log denominator.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    Context,
    LogNormalizer,
}

pub(super) struct Output {
    reader: usize,
    kind: Kind,
    shape: [usize; 4],
}

impl ReaderPorts {
    pub(super) fn output(
        &mut self,
        graph: &mut Graph,
        reader: usize,
        kind: Kind,
        shape: [usize; 4],
    ) -> ValueId {
        let name = port_name(
            match kind {
                Kind::Context => "context",
                Kind::LogNormalizer => "log_normalizer",
            },
            reader,
        );
        let id = graph.create_named_value(name.clone(), DataType::Float32, static_shape(shape));
        graph.add_output(id);
        self.shapes.push((name, DataType::Float32, shape.to_vec()));
        self.outputs.push(Output {
            reader,
            kind,
            shape,
        });
        id
    }
}

impl Output {
    pub(super) fn unpack(
        &self,
        tensor: &Tensor,
        schedule: Schedule,
        base: usize,
        readers: usize,
        batch: &mut (impl QueryBatch + ?Sized),
    ) -> Result<()> {
        let reader = base + self.reader;
        let kind = self.kind;
        ensure!(
            tensor.dtype == DataType::Float32 && tensor.shape == self.shape,
            "paged KV reader {reader} {kind:?} produced {:?} {:?}, check provider for FP32 {:?}",
            tensor.dtype,
            tensor.shape,
            self.shape
        );
        let bytes = tensor.try_as_host_bytes()?;
        // Compilation checked the largest score, context and packed extents.
        let [count, heads, width, components] = self.shape;
        let stride = heads * width * components * size_of::<f32>();
        ensure!(
            bytes.len() == stride * count,
            "invalid paged KV reader {reader} {kind:?} byte length, check provider output storage"
        );
        let mut lanes = bytes.chunks_exact(stride);
        for group in batch.groups() {
            for (lane, contexts) in group.contexts.iter_mut().enumerate() {
                let part = lanes
                    .next()
                    .context("missing paged output lane, check batch layout")?;
                schedule.unpack(part, readers, |offset, values| match kind {
                    Kind::Context => contexts.push(values),
                    Kind::LogNormalizer => {
                        group.normalizers[lane].0[reader + offset] = Some(values)
                    }
                })?;
            }
        }
        ensure!(
            lanes.len() == 0,
            "unexpected extra paged output lanes, check batch layout"
        );
        Ok(())
    }
}
