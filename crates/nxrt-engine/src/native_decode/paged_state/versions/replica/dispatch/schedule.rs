//! Choose a reader schedule before provider compilation and allocation.
use super::*;

/// Distinguish a reusable program from equivalent computations. Sharing
/// one prepared graph does not imply that two readers have the same Q.
#[derive(Clone, Copy)]
pub(super) enum Schedule {
    Joint,
    Packed { kv_heads: usize, heads: usize },
    Serial,
    Repeat,
}

impl Schedule {
    pub(super) fn heads(self, region: &KvRowRegion) -> usize {
        match self {
            Self::Packed { heads, .. } => heads,
            _ => region.query_heads(),
        }
    }

    // Undo the grouped query permutation directly into the caller's
    // per-reader outputs. The context width can differ from the query width.
    pub(super) fn unpack(
        self,
        part: &[u8],
        readers: usize,
        mut emit: impl FnMut(usize, Vec<f32>),
    ) -> Result<()> {
        match self {
            Schedule::Packed { kv_heads, .. } => {
                let width = part.len() / kv_heads / readers;
                for reader in 0..readers {
                    let mut context = Vec::with_capacity(part.len() / readers / size_of::<f32>());
                    for group in part.chunks_exact(width * readers) {
                        let values = &group[reader * width..][..width];
                        context.extend(
                            values
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .copied()
                                .map(f32::from_le_bytes),
                        );
                    }
                    emit(reader, context);
                }
            }
            Schedule::Repeat => {
                for reader in 0..readers {
                    emit(reader, nxrt_ir::read_vec_le::<f32>(part)?);
                }
            }
            Schedule::Joint | Schedule::Serial => emit(0, nxrt_ir::read_vec_le::<f32>(part)?),
        }
        Ok(())
    }

    pub(super) fn runs(self, readers: usize) -> usize {
        if matches!(self, Self::Serial) {
            readers
        } else {
            1
        }
    }
}

impl ReaderPorts {
    fn require_budget(&self, limit: usize) -> Result<()> {
        let total = self.binding_bytes()?;
        ensure!(
            total <= limit,
            "paged reader requires {total} binding bytes, increase the limit from {limit} or reduce the layout"
        );
        Ok(())
    }

    fn binding_bytes(&self) -> Result<usize> {
        self.shapes
            .iter()
            .try_fold(0usize, |total, (name, dtype, shape)| {
                let bytes = nxrt_ir::checked_expected_bytes(*dtype, shape)
                    .filter(|n| *n <= isize::MAX as usize)
                    .with_context(|| {
                        format!("paged binding '{name}' size overflow, reduce the layout")
                    })?;
                total
                    .checked_add(bytes)
                    .context("paged binding total overflow, reduce the layout")
            })
    }
}

pub(super) struct ReaderPlan {
    pub(super) layout: ReplicaLayout,
    pub(super) order: PageOrder,
    pub(super) graph: Graph,
    pub(super) ports: ReaderPorts,
    pub(super) schedule: Schedule,
}

pub(super) fn plan_readers(
    layout: ReplicaLayout,
    layer: LayerTensorConfig,
    size: usize,
    region: &KvRowRegion,
    widest: NonZeroUsize,
    limit: Option<usize>,
) -> Result<ReaderPlan> {
    let plan = |pin_ramps| -> Result<ReaderPlan> {
        let order = PageOrder::select(region, pin_ramps);
        // Existing tensor replicas have already committed their physical
        // layout. Only new bindings can shrink to the proven windows.
        let layout = if limit.is_some() {
            bounded_layout(layout, region, size, widest, order)
        } else {
            layout
        };
        let heads = region.query_heads();
        let width = widest.get();
        let capacity = size * layout.blocks_per_sequence;
        let query_shape = [layout.batch, heads, width, layer.key_width];
        for shape in [
            query_shape,
            [layout.batch, layer.num_kv_heads, capacity, layer.key_width],
            [
                layout.batch,
                layer.num_kv_heads,
                capacity,
                layer.value_width,
            ],
            [layout.batch, heads, width, layer.value_width],
            [layout.batch, heads, width, capacity],
        ] {
            ensure!(
                nxrt_ir::checked_expected_bytes(DataType::Float32, &shape)
                    .is_some_and(|n| n <= isize::MAX as usize),
                "paged Attention shape {shape:?} exceeds addressable memory, reduce batch, heads or page capacity"
            );
        }
        let policies =
            Policy::resolve(region, size, layout.blocks_per_sequence, widest, pin_ramps)?;
        let (graph, ports, schedule) = select(layout, layer, size, region, policies, limit)?;
        Ok(ReaderPlan {
            layout,
            order,
            graph,
            ports,
            schedule,
        })
    };
    // A fixed bias can replace a serial scratch binding with several
    // persistent inputs. Keep the compact dynamic plan under pressure.
    if Policy::can_pin_ramps(region) {
        let candidate = plan(true)?;
        if limit.is_none_or(|max| {
            candidate
                .ports
                .binding_bytes()
                .is_ok_and(|bytes| bytes <= max)
        }) {
            return Ok(candidate);
        }
    }
    let result = plan(false)?;
    if let Some(limit) = limit {
        result.ports.require_budget(limit)?;
    }
    Ok(result)
}

fn select(
    layout: ReplicaLayout,
    layer: LayerTensorConfig,
    size: usize,
    region: &KvRowRegion,
    mut policies: Vec<Policy>,
    limit: Option<usize>,
) -> Result<(Graph, ReaderPorts, Schedule)> {
    let first = policies[0];
    let build = |rules: &[Policy], schedule| -> Result<_> {
        let (g, ports) = reader_graph(layout, layer, size, region, rules, schedule)?;
        Ok((g, ports, schedule))
    };
    // Both packing Q and sharing a staged mask across windows may grow
    // the live outputs. Keep the smaller single-reader program available
    // until we know the bindings fit, before compiling either plan.
    let combine = |rules: &[Policy], schedule| -> Result<_> {
        let (g, ports) = reader_graph(layout, layer, size, region, rules, schedule)?;
        if limit.is_none_or(|max| ports.binding_bytes().is_ok_and(|bytes| bytes <= max)) {
            return Ok((g, ports, schedule));
        }
        build(&[first], Schedule::Serial)
    };
    let common_score = policies.len() > 1 && identical(region.reader_score_sources());
    // A batch of independent queries with the same score rule can use
    // Attention's existing grouped head axis. Every operand other than
    // Q must be independent of the reader, including the logical window.
    let common_end = identical(region.reader_length_sources());
    if common_score
        && common_end
        && identical(region.reader_options())
        && policies.iter().all(|p| p.width == first.width)
    {
        if identical(region.reader_queries()) {
            return build(&[first], Schedule::Repeat);
        }
        if matches!(
            first.score,
            ScorePort::Plain
                | ScorePort::Bounds(_, None | Some(1))
                | ScorePort::Rows(_, 1)
                | ScorePort::Repeated(_, 1)
                | ScorePort::Linear { heads: 1, .. }
        ) {
            // Check the larger Q, context and possible dense score shape
            // before constructing the graph. The ordinary shape is already
            // admitted even when the product of heads and readers is not.
            let largest = layer
                .key_width
                .max(layer.value_width)
                .max(size * layout.blocks_per_sequence);
            let Some(heads) = region
                .query_heads()
                .checked_mul(region.readers())
                .filter(|&h| {
                    nxrt_ir::checked_expected_bytes(
                        DataType::Float32,
                        &[layout.batch, h, first.width, largest],
                    )
                    .is_some_and(|n| n <= isize::MAX as usize)
                })
            else {
                return build(&[first], Schedule::Serial);
            };
            let packed = Schedule::Packed {
                kv_heads: layer.num_kv_heads,
                heads,
            };
            return combine(&[first], packed);
        }
    }
    if policies.len() > 1 && policies.iter().all(|p| *p == first) {
        // Identical kernels can still require separate length bindings
        // or different windows over one mask. Prefer a joint call when
        // the common operand can stay live and the outputs fit.
        if common_score && (!common_end || matches!(first.score, ScorePort::Rows(..))) {
            Policy::share_scores(region, &mut policies);
            if policies.iter().any(Policy::needs_lengths) {
                return combine(&policies, Schedule::Joint);
            }
        }
        return build(&[first], Schedule::Serial);
    }
    Policy::share_scores(region, &mut policies);
    build(&policies, Schedule::Joint)
}
