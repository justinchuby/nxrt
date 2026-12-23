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
use nxrt_ir::graph_io::GraphTensorInfo;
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

#[cfg(test)]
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

fn admit(sources: &[AdmittedWeightSource]) -> Result<AdmittedGgufGroup<'_>, String> {
    let total = sources
        .iter()
        .try_fold(0usize, |total, source| {
            total.checked_add(source.bytes().len())
        })
        .ok_or("admitted GGUF source size overflows")?;
    let group = AdmittedGgufGroup::from_sources(sources, sources.len(), total, || Ok(()))
        .map_err(|error| error.to_string())?;
    Ok(group)
}

pub(super) struct FixedGraph {
    pub(super) model: BuiltModel,
    pub(super) producer_limit: usize,
}

fn build(
    group: &AdmittedGgufGroup<'_>,
    options: BuildOptions,
    types: crate::KvStoragePlan,
    capacity: usize,
) -> Result<FixedGraph, String> {
    let options = BuildOptions {
        context_limit: NonZeroUsize::new(capacity),
        ..options
    };
    let resolved = gguf::resolve(group, options, None).map_err(|e| e.to_string())?;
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
        .map_err(|e| format!("build fixed capacity {capacity}: {e}"))?;
    crate::engine::kv_storage::apply(&mut model.graph, &mut model.decoder, types)?;

    if model.max_sequence_length != capacity {
        return Err(
            "producer clamped the requested capacity. Select a capacity inside the source context"
                .into(),
        );
    }
    Ok(FixedGraph {
        model,
        producer_limit: resolved.fixed_attention_capacity_limit(),
    })
}

fn lower(model: &mut BuiltModel, limits: Limits) -> Result<(), String> {
    nxrt_ir::state::lower_fixed_attention_prefix(&mut model.graph, model.max_sequence_length)?;
    let inline_bytes = model
        .graph
        .initializers()
        .values()
        .try_fold(0usize, |total, weight| match weight {
            nxrt_ir::WeightRef::Inline(value) => total.checked_add(value.data.len()),
            _ => Some(total),
        });
    if model.graph.nodes().len() > limits.max_nodes
        || inline_bytes.is_none_or(|bytes| bytes > limits.max_inline_bytes)
    {
        return Err("logical-prefix graph exceeds the prepared node or inline byte limit; increase the original graph limits or request a smaller ceiling".into());
    }

    Ok(())
}

/// Reuse only admitted mappings and the original build policy. Resolution
/// runs for the requested capacity because it can change the topology.
pub(super) fn produce(
    sources: &[AdmittedWeightSource],
    options: BuildOptions,
    types: crate::KvStoragePlan,
    capacity: NonZeroUsize,
) -> Result<(FixedGraph, Vec<KeyedWeightFile>), String> {
    let group = admit(sources)?;
    let mut graph = build(&group, options, types, capacity.get())?;
    lower(
        &mut graph.model,
        Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
    )?;
    Ok((graph, group.keyed_files()))
}

#[cfg(test)]
impl CapacityPair {
    pub(super) fn with_logical_prefix(mut self) -> Result<Self, String> {
        for model in [&mut self.old, &mut self.new] {
            lower(
                model,
                Limits {
                    max_nodes: self.max_nodes,
                    max_inline_bytes: self.max_inline_bytes,
                },
            )?;
        }
        Ok(self)
    }

    pub(super) fn member(&self, capacity: NonZeroUsize) -> (&BuiltModel, &[KeyedWeightFile]) {
        let model = if capacity.get() == self.old.max_sequence_length {
            &self.old
        } else {
            &self.new
        };
        assert_eq!(model.max_sequence_length, capacity.get());
        (model, &self.keyed_files)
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
        let group = admit(sources)?;
        Ok(Self {
            keyed_files: group.keyed_files(),
            old: build(&group, options, types, old)?.model,
            new: build(&group, options, types, new)?.model,
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        })
    }

    pub(super) fn prepare<T>(
        &self,
        mut bind: impl FnMut(&BuiltModel, &[KeyedWeightFile]) -> Result<T, String>,
    ) -> Result<(TransferPlan, T, T), String> {
        let plan = self.plan()?;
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

    fn plan(&self) -> Result<TransferPlan, String> {
        Contract::new(&self.old)?.plan(&Contract::new(&self.new)?)
    }
}

/// Validate even the first member against its graph, before binding. Retain
/// only the capacity-independent signature and its concrete slot count.
pub(super) struct Contract {
    hidden: Option<GraphTensorInfo>,
    ports: Vec<Port>,
    pub(super) capacity: usize,
}

#[derive(PartialEq)]
struct Port {
    group: String,
    role: Option<StatePortRole>,
    layer: Option<usize>,
    input: String,
    output: String,
    dtype: String,
    geometry: Geometry,
}

#[derive(PartialEq)]
enum Geometry {
    HeadMajor {
        batch: usize,
        heads: usize,
        width: usize,
    },
    Carry(Vec<usize>),
}

impl Geometry {
    fn shape(&self, capacity: usize) -> Vec<usize> {
        match self {
            Self::HeadMajor {
                batch,
                heads,
                width,
            } => vec![*batch, *heads, capacity, *width],
            Self::Carry(shape) => shape.clone(),
        }
    }
}

impl Contract {
    pub(super) fn new(model: &BuiltModel) -> Result<Self, String> {
        let capacity = model.max_sequence_length;
        let io = model.graph_info().map_err(|e| e.to_string())?;
        let hidden = model
            .decoder
            .hidden_output
            .as_ref()
            .map(|name| {
                io.outputs
                    .iter()
                    .find(|p| &p.name == name)
                    .cloned()
                    .ok_or_else(|| {
                        format!("declared hidden output {name} is missing from the graph")
                    })
            })
            .transpose()?;
        let mut ports = Vec::new();
        let mut groups = std::collections::BTreeSet::new();
        for group in &model.decoder.state_groups {
            if !groups.insert(&group.name)
                || group.ports.is_empty()
                || group.update != Some(StateUpdate::Replace)
                || group.aliasing == StateAliasing::Required
            {
                return Err(format!(
                    "state group {} must be unique and declare transferable replacement ports",
                    group.name
                ));
            }
            let prefix = match group.kind {
                StateKind::FullAttention if group.layout == "head_major_bnsh" => {
                    validate_kv_pairs(group)?;
                    true
                }
                StateKind::Recurrent if group.layout == "explicit" => false,
                _ => {
                    return Err(format!(
                        "no verified transfer for state group {}",
                        group.name
                    ));
                }
            };
            for port in &group.ports {
                if port.batch_axis != Some(0) || port.recurrence != ShapeRecurrence::Invariant {
                    return Err(format!(
                        "state port {} requires invariant batch-first storage",
                        port.input
                    ));
                }
                let bad_shape = || {
                    format!(
                        "state port {} changed carry geometry or disagrees with its graph",
                        port.input
                    )
                };
                let shape = port
                    .contract
                    .shape
                    .iter()
                    .map(|d| match d {
                        TensorDimension::Fixed(n) => usize::try_from(*n).ok(),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(bad_shape)?;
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
                    return Err(bad_shape());
                }
                let geometry = if prefix {
                    match shape.as_slice() {
                        &[batch, heads, slots, width]
                            if slots == capacity && !shape.contains(&0) =>
                        {
                            Geometry::HeadMajor {
                                batch,
                                heads,
                                width,
                            }
                        }
                        _ => return Err(bad_shape()),
                    }
                } else {
                    Geometry::Carry(shape)
                };
                ports.push(Port {
                    group: group.name.clone(),
                    role: port.role,
                    layer: port.layer,
                    input: port.input.clone(),
                    output: port.output.clone(),
                    dtype: port.contract.dtype.clone(),
                    geometry,
                });
            }
        }
        if !ports
            .iter()
            .any(|p| matches!(p.geometry, Geometry::HeadMajor { .. }))
        {
            return Err("graph has no proved fixed K/V prefix ports".into());
        }
        Ok(Self {
            hidden,
            ports,
            capacity,
        })
    }

    pub(super) fn plan(&self, target: &Self) -> Result<TransferPlan, String> {
        if self.hidden != target.hidden {
            return Err("paired graphs disagree on the last hidden output contract".into());
        }
        if self.ports.len() != target.ports.len() || self.capacity >= target.capacity {
            return Err(
                "growth requires increasing capacity and identical state port coverage".into(),
            );
        }
        let mut plan = Vec::with_capacity(self.ports.len());
        for (port, other) in self.ports.iter().zip(&target.ports) {
            if port != other {
                return Err(format!(
                    "state port {} changed semantic binding or carry geometry",
                    port.input
                ));
            }
            plan.push(Transfer {
                input: port.input.clone(),
                output: port.output.clone(),
                axis: matches!(port.geometry, Geometry::HeadMajor { .. }).then_some(2),
                old_shape: port.geometry.shape(self.capacity),
                new_shape: port.geometry.shape(target.capacity),
            });
        }
        Ok(TransferPlan(plan))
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
    assert!(!pair.plan().unwrap().slots().is_empty());
    let old = Contract::new(&pair.old).unwrap();
    let mut new = Contract::new(&pair.new).unwrap();
    new.ports[0].layer = Some(usize::MAX);
    assert!(old.plan(&new).err().unwrap().contains("semantic binding"));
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
