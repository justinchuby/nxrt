//! Extend the remaining single-token convolutions after token-major and
//! attention selections. A failed output upgrade keeps any input winner.
use super::*;

impl Discovery<'_> {
    pub(super) fn channel_convs(
        &mut self,
        info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) {
        let g = self.layout.graph;
        let l2: HashSet<_> = self
            .projection
            .l2_normalizations
            .values()
            .map(|op| op.x)
            .collect();
        let calls = &mut self.sequence.channel_convs;
        for &id in &self.order {
            let node = g.node(id);
            if !matches!(node.op_type.as_str(), "Slice" | "CausalConvWithState")
                || self.layout.skipped_views.contains(&id)
            {
                continue;
            }
            if node.op_type == "Slice" {
                let Some((conv, view, source)) = conv_input_prefix(g, node) else {
                    continue;
                };
                if self.layout.skipped_views.contains(&conv)
                    || self.sequence.token_major_convs.contains_key(&conv)
                {
                    continue;
                }
                let call = fixed::sequence::Conv::packed(g, g.node(conv), Some(source), None);
                if matches!(fixed::select(g, &call), Some(fixed::Kernel::Conv(_)))
                    && upgrade!(
                        DriftConvInputPrefix,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        conv,
                        [id, view]
                    )
                {
                    calls.insert(conv, call);
                }
                continue;
            }
            if info.max_buffer_arguments < 8
                || self.sequence.token_major_convs.contains_key(&id)
                || !crate::causal_conv::matches(node, g.effective_opset(node).unwrap_or(0))
                || !node.overload.is_empty()
                || node.has_runtime_artifact()
                || half_causal::matches(g, node)
            {
                continue;
            }
            let Some((transpose, slots)) = node
                .outputs()
                .first()
                .copied()
                .flatten()
                .and_then(|v| conv_channel_parts(g, v))
            else {
                continue;
            };
            let views = slots.map(|(_, part, width)| {
                conv_part_reshape(g, part, width).filter(|&(_, out, _)| l2.contains(&out))
            });
            let ports = std::array::from_fn(|i| {
                views[i].map_or((slots[i].1, [1, slots[i].2]), |(_, v, d)| (v, d))
            });
            let prefix = calls.get(&id).and_then(|call| call.inputs()[0]);
            let call = fixed::sequence::Conv::packed(g, node, prefix, Some(ports));
            let members = std::iter::once(transpose)
                .chain(slots.map(|s| s.0))
                .chain(views.iter().flatten().map(|v| v.0));
            if matches!(fixed::select(g, &call), Some(fixed::Kernel::Conv(_)))
                && upgrade!(
                    DriftConvChannelParts,
                    api,
                    self.layout.selection,
                    self.layout.skipped_views,
                    id,
                    members,
                    ports.map(|p| p.0)
                )
            {
                calls.insert(id, call);
            }
        }
    }
}
