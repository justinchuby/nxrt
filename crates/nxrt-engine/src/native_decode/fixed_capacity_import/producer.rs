//! Producer-only proof: both graphs are built from one admitted source and one
//! set of build inputs except for the context ceiling.
#[cfg(test)]
#[path = "../../../../onnx-gguf-importer/tests/support/admitted_gguf_source.rs"]
mod admitted_source;
#[cfg(test)]
#[allow(dead_code)]
#[path = "../../../../onnx-gguf-importer/tests/support/qwen4exp_fixture.rs"]
mod fixture;
#[cfg(test)]
use nxrt_ir::DataType;
use nxrt_ir::graph_io::{GraphTensorInfo, ModelGraphInfo};
use nxrt_loader::{AdmittedGgufGroup, AdmittedWeightSource, KeyedWeightFile};
#[cfg(test)]
use nxrt_metadata::SequenceInputKind;
use nxrt_metadata::{
    ShapeRecurrence, StateAliasing, StateKind, StatePortRole, StateUpdate, TensorDimension,
};
use nxrt_mobius::{builder::Limits, models::decoder::BuiltModel};
#[cfg(test)]
use nxrt_session::{DevicePreference, InferenceSession};
use onnx_gguf_importer as gguf;
use onnx_gguf_importer::BuildOptions;
use std::num::NonZeroUsize;

#[cfg(test)]
pub(super) fn write_fixture(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("fixed-capacities.gguf");
    std::fs::write(
        &path,
        fixture::SyntheticQwen4Fixture::new()
            .with_indexer_budget(2048, 4)
            .single_file(),
    )
    .unwrap();
    path
}

#[cfg(test)]
pub(super) fn open_fixture(dir: &std::path::Path) -> AdmittedWeightSource {
    admitted_source::open(&write_fixture(dir))
}

pub(super) struct CapacityPair {
    keyed_files: Vec<KeyedWeightFile>,
    old: BuiltModel,
    new: BuiltModel,
    max_nodes: usize,
    max_inline_bytes: usize,
}

// One group can carry one layer or an entire stack. Pair by declared
// layer and role, never by adjacency. The plan separately checks every
// destination binding against its source and both concrete graphs.
fn validate_kv_pairs(group: &nxrt_metadata::DecoderStateGroup) -> Result<(), String> {
    let mut layers = std::collections::BTreeMap::new();
    let invalid = || {
        format!(
            "fixed attention group '{}' needs exactly one key and value per layer. Declare both roles and a layer for each pair in a multi-layer group",
            group.name
        )
    };
    for port in &group.ports {
        let lane = match port.role {
            Some(StatePortRole::Key) => 0,
            Some(StatePortRole::Value) => 1,
            _ => return Err(invalid()),
        };
        let pair = layers.entry(port.layer).or_insert([false; 2]);
        if std::mem::replace(&mut pair[lane], true) {
            return Err(invalid());
        }
    }
    if layers.is_empty()
        || layers.len() > 1 && layers.contains_key(&None)
        || layers.values().any(|pair| *pair != [true, true])
    {
        return Err(invalid());
    }
    Ok(())
}

impl CapacityPair {
    pub(super) fn with_logical_prefix(mut self) -> Result<Self, String> {
        for model in [&mut self.old, &mut self.new] {
            nxrt_ir::state::lower_fixed_attention_prefix(
                &mut model.graph,
                model.max_sequence_length,
            )?;
            let inline_bytes = model.graph.initializers().values().try_fold(
                0usize,
                |total, weight| match weight {
                    nxrt_ir::WeightRef::Inline(value) => total.checked_add(value.data.len()),
                    _ => Some(total),
                },
            );
            if model.graph.nodes().len() > self.max_nodes
                || inline_bytes.is_none_or(|bytes| bytes > self.max_inline_bytes)
            {
                return Err("logical-prefix graph exceeds the prepared node or inline byte limit; increase the original graph limits or request a smaller ceiling".into());
            }
        }
        Ok(self)
    }

    #[cfg(test)]
    pub(super) fn with_qk_observers(mut self) -> Result<Self, String> {
        for model in [&mut self.old, &mut self.new] {
            let graph = &mut model.graph;
            let attention = graph
                .nodes()
                .values()
                .filter(|node| node.domain().is_empty() && node.op_type == "Attention")
                .map(|node| node.id())
                .collect::<Vec<_>>();
            if attention.is_empty() {
                return Err("QK arithmetic control requires fixed Attention nodes".into());
            }
            for id in attention {
                let mut node = graph.node(id).clone();
                if node.outputs().len() != 1 {
                    return Err(format!(
                        "QK control expected one Attention output at {id:?}"
                    ));
                }
                let shape = |index: usize| {
                    node.inputs().get(index).copied().flatten().map(|value| {
                        let value = graph.value(value);
                        (value.dtype(), value.shape().to_vec())
                    }).filter(|(dtype, shape)| *dtype == DataType::Float32 && shape.len() == 4)
                    .map(|(_, shape)| shape)
                    .ok_or_else(|| format!("QK control requires rank-four Float32 Attention input {index} at {id:?}"))
                };
                let q = shape(0)?;
                let k = shape(1)?;
                let v = shape(2)?;
                let qk = vec![q[0], q[1], q[2], k[2]];
                for (suffix, shape) in [("key", k), ("value", v), ("qk", qk)] {
                    let output = graph.create_named_value(
                        format!("capacity_control_{id:?}_{suffix}"),
                        DataType::Float32,
                        shape,
                    );
                    node.push_output(Some(output));
                    graph.add_output(output);
                }
                graph.replace_node(id, node);
            }
        }
        Ok(self)
    }

    #[cfg(test)]
    pub(super) fn build(
        source: &AdmittedWeightSource,
        old: usize,
        new: usize,
    ) -> Result<Self, String> {
        Self::build_sources(
            std::slice::from_ref(source),
            BuildOptions {
                context_limit: None,
                sequence_source: SequenceInputKind::TokenIds,
                max_layers: 8,
                max_tensors: 1024,
                max_nodes: 16384,
                max_inline_bytes: 1024 * 1024,
            },
            crate::KvStoragePlan::uniform(
                crate::ImportedKvStorage::Float16,
                crate::ImportedKvStorage::Float16,
            ),
            old,
            new,
        )
    }

    pub(super) fn build_sources(
        sources: &[AdmittedWeightSource],
        options: BuildOptions,
        types: crate::KvStoragePlan,
        old: usize,
        new: usize,
    ) -> Result<Self, String> {
        if old == 0 || old >= new {
            return Err(format!(
                "invalid growth {old} -> {new}; choose increasing fixed capacities within the source and build limits"
            ));
        }
        let total = sources
            .iter()
            .try_fold(0usize, |total, source| {
                total.checked_add(source.bytes().len())
            })
            .ok_or("admitted GGUF source size overflows")?;
        let group = AdmittedGgufGroup::from_sources(sources, sources.len(), total, || Ok(()))
            .map_err(|error| error.to_string())?;
        let build = |capacity| {
            let options = BuildOptions {
                context_limit: NonZeroUsize::new(capacity),
                ..options
            };
            let resolved = gguf::resolve(&group, options, None).map_err(|e| e.to_string())?;
            if capacity > resolved.source_context() {
                return Err(format!(
                    "requested fixed capacity {capacity} exceeds source context {}. Choose buckets within the original model context",
                    resolved.source_context(),
                ));
            }
            let mut model = resolved
                .build_fixed_attention(
                    Limits {
                        max_nodes: options.max_nodes,
                        max_inline_bytes: options.max_inline_bytes,
                    },
                    None,
                )
                .map_err(|e| {
                    format!("build fixed capacity {capacity} for growth {old} -> {new}: {e}")
                })?;
            crate::engine::kv_storage::apply(&mut model.graph, &mut model.decoder, types)?;
            Ok(model)
        };
        let pair = Self {
            keyed_files: group.keyed_files(),
            old: build(old)?,
            new: build(new)?,
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        };
        if pair.old.max_sequence_length != old || pair.new.max_sequence_length != new {
            return Err(
                "producer clamped the requested capacity; select buckets inside the source context"
                    .into(),
            );
        }
        Ok(pair)
    }

    pub(super) fn prepare<T>(
        &self,
        mut bind: impl FnMut(&BuiltModel, &[KeyedWeightFile]) -> Result<T, String>,
    ) -> Result<(TransferPlan, T, T), String> {
        let plan = TransferPlan(self.plan()?);
        let source = bind(&self.old, &self.keyed_files)?;
        let target = bind(&self.new, &self.keyed_files)?;
        Ok((plan, source, target))
    }

    #[cfg(test)]
    pub(super) fn oracle<T>(
        &self,
        bind: impl FnMut(&BuiltModel, InferenceSession) -> Result<T, String>,
    ) -> Result<T, String> {
        self.compile(&self.new, bind)
    }

    #[cfg(test)]
    fn compile<T>(
        &self,
        model: &BuiltModel,
        mut bind: impl FnMut(&BuiltModel, InferenceSession) -> Result<T, String>,
    ) -> Result<T, String> {
        bind(
            model,
            InferenceSession::builder()
                .model_graph_with_keyed_weights(model.graph.clone(), self.keyed_files.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", "none")
                .build()
                .map_err(|error| error.to_string())?,
        )
    }

    fn plan(&self) -> Result<Vec<Transfer>, String> {
        let old_io = self.old.graph_info().map_err(|e| e.to_string())?;
        let new_io = self.new.graph_info().map_err(|e| e.to_string())?;
        if self.old.decoder.hidden_output != self.new.decoder.hidden_output
            || self.old.decoder.hidden_output.as_ref().is_some_and(|name| {
                let contract = |io: &ModelGraphInfo| {
                    io.outputs
                        .iter()
                        .find(|p| &p.name == name)
                        .map(|p| (p.dtype.clone(), p.dimensions.clone()))
                };
                contract(&old_io).is_none() || contract(&old_io) != contract(&new_io)
            })
        {
            return Err("paired graphs disagree on the last hidden output contract".into());
        }
        let old = &self.old.decoder.state_groups;
        let new = &self.new.decoder.state_groups;
        if old.len() != new.len() {
            return Err("state group coverage differs across the paired graphs".into());
        }
        let mut plan = Vec::new();
        for (src, dst) in old.iter().zip(new) {
            if src.name != dst.name
                || src.kind != dst.kind
                || src.layout != dst.layout
                || src.ports.len() != dst.ports.len()
                || src.update != Some(StateUpdate::Replace)
                || src.update != dst.update
                || src.aliasing == StateAliasing::Required
                || dst.aliasing == StateAliasing::Required
            {
                return Err(format!(
                    "state group {} changed its update or layout contract",
                    src.name
                ));
            }
            let axis = match src.kind {
                StateKind::FullAttention if src.layout == "head_major_bnsh" => {
                    validate_kv_pairs(src)?;
                    Some(2)
                }
                StateKind::Recurrent if src.layout == "explicit" => None,
                _ => return Err(format!("no verified transfer for state group {}", src.name)),
            };
            for (a, b) in src.ports.iter().zip(&dst.ports) {
                if a.role != b.role
                    || a.layer != b.layer
                    || a.input != b.input
                    || a.output != b.output
                    || a.batch_axis != Some(0)
                    || a.batch_axis != b.batch_axis
                    || a.contract.dtype != b.contract.dtype
                    || a.recurrence != ShapeRecurrence::Invariant
                    || a.recurrence != b.recurrence
                {
                    return Err(format!(
                        "state port {} changed its semantic binding",
                        a.input
                    ));
                }
                let shape = |port: &nxrt_metadata::DecoderStatePort, io: &ModelGraphInfo| {
                    let shape = port
                        .contract
                        .shape
                        .iter()
                        .map(|d| match d {
                            TensorDimension::Fixed(n) => usize::try_from(*n).ok(),
                            _ => None,
                        })
                        .collect::<Option<Vec<_>>>()?;
                    let matches = |p: &GraphTensorInfo| {
                        p.dtype == port.contract.dtype
                            && p.dimensions
                                .iter()
                                .copied()
                                .eq(shape.iter().copied().map(Some))
                    };
                    if !io.inputs.iter().any(|p| p.name == port.input && matches(p))
                        || !io
                            .outputs
                            .iter()
                            .any(|p| p.name == port.output && matches(p))
                    {
                        return None;
                    }
                    Some(shape)
                };
                let geometry_error = || {
                    format!(
                        "state port {} changed carry geometry or disagrees with its graph",
                        a.input
                    )
                };
                let old_shape = shape(a, &old_io).ok_or_else(geometry_error)?;
                let new_shape = shape(b, &new_io).ok_or_else(geometry_error)?;
                if old_shape.len() != new_shape.len()
                    || old_shape
                        .iter()
                        .zip(&new_shape)
                        .enumerate()
                        .any(|(i, (a, b))| Some(i) != axis && a != b)
                    || axis.is_some_and(|axis| {
                        old_shape.len() != 4
                            || old_shape[axis] != self.old.max_sequence_length
                            || new_shape[axis] != self.new.max_sequence_length
                    })
                {
                    return Err(geometry_error());
                }
                plan.push(Transfer {
                    input: a.input.clone(),
                    output: a.output.clone(),
                    axis,
                    old_shape,
                    new_shape,
                });
            }
        }
        if !plan.iter().any(|p| p.axis.is_some()) {
            return Err("paired graphs have no proved fixed K/V prefix ports".into());
        }
        Ok(plan)
    }
}

#[cfg_attr(test, derive(Clone))]
pub(super) struct TransferPlan(Vec<Transfer>);

impl TransferPlan {
    pub(super) fn slots(&self) -> &[Transfer] {
        &self.0
    }
}

#[cfg_attr(test, derive(Clone))]
pub(super) struct Transfer {
    pub(super) input: String,
    pub(super) output: String,
    pub(super) axis: Option<usize>,
    pub(super) old_shape: Vec<usize>,
    pub(super) new_shape: Vec<usize>,
}

#[cfg(test)]
pub(super) fn check_profile_and_geometry(dir: &std::path::Path) {
    let source = open_fixture(dir);
    let Err(profile) =
        CapacityPair::build(&source, 2051, 2052).and_then(CapacityPair::with_logical_prefix)
    else {
        panic!("dense-to-sparse switch cannot reconstruct indexer history")
    };
    assert!(profile.contains("pooled history"), "{profile}");

    let mut pair = CapacityPair::build(&source, 8, 16).unwrap();
    assert!(!pair.plan().unwrap().is_empty());
    let mut group = pair
        .old
        .decoder
        .state_groups
        .iter()
        .find(|g| g.kind == StateKind::FullAttention)
        .unwrap()
        .clone();
    let mut second = group.ports.clone();
    for port in &mut second {
        port.layer = Some(9);
    }
    group.ports.extend(second);
    group.ports.swap(1, 2);
    validate_kv_pairs(&group).unwrap();
    let mut duplicate = group.clone();
    duplicate.ports[1].role = duplicate.ports[3].role;
    assert!(validate_kv_pairs(&duplicate).is_err());
    group.ports.pop();
    assert!(validate_kv_pairs(&group).is_err());
    let carry = &mut pair
        .new
        .decoder
        .state_groups
        .iter_mut()
        .find(|g| g.kind == StateKind::Recurrent)
        .unwrap()
        .ports[0];
    carry.contract.shape[1] = TensorDimension::Fixed(99);
    assert!(pair.plan().err().unwrap().contains("carry geometry"));
}
