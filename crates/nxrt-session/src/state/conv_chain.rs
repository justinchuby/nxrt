//! Synchronous multi-filter feedback. Retain one decoded Host representation
//! per initializer and keep all request data outside the compiled programs.
use super::{Result, StateProgram, StateSelection, region::Offer, rejected};
use nxrt_ep_api::{
    EpArtifactNamespace, ExecutionProvider, SharedEpWeightArtifact, SharedWeightGroup,
    SharedWeightSessionGuard, WeightId,
    state_region::{
        ConvChainDispatch, ConvChainOutput, ConvChunk, ConvDispatch, ConvOperands, StateRegion,
    },
};
use nxrt_ir::{
    DeviceId, ValueId, WeightRef,
    state::{ConvChainPlan, ConvChainRegion, ConvRegion},
};
use nxrt_loader::WeightStore;
use std::{collections::HashMap, sync::Arc};

struct Samples(Arc<Vec<f32>>);
impl SharedEpWeightArtifact for Samples {
    fn byte_size(&self) -> usize {
        std::mem::size_of_val(self.0.as_slice())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[derive(Clone)]
struct Parameter {
    id: WeightId,
    samples: Arc<Vec<f32>>,
}

impl Parameter {
    fn acquire(
        owner: &SharedWeightSessionGuard,
        namespace: &EpArtifactNamespace,
        weight: &WeightRef,
        bytes: &[u8],
    ) -> Result<Self> {
        let group = owner.group();
        let id = WeightId::from_bytes(weight.dtype(), weight.dims(), bytes);
        let (artifact, _) =
            group.get_or_compile_ep_weight(owner, namespace, id, || -> Result<_> {
                let samples = nxrt_ir::read_vec_le::<f32>(bytes).map_err(|e| {
                rejected(format!(
                    "Cannot decode FP32 convolution weight {id}: {e}. Check the initializer bytes"
                ))
            })?;
                Ok(Arc::new(Samples(Arc::new(samples))))
            })?;
        let samples = artifact.as_any().downcast_ref::<Samples>().ok_or_else(|| {
            rejected(format!(
                "Incompatible convolution weight artifact {id} in {namespace}. Use a separate weight group"
            ))
        })?;
        group.register_weight(
            owner,
            id,
            weight.dtype(),
            weight.dims().to_vec(),
            bytes.len(),
            None,
        );
        Ok(Self {
            id,
            samples: samples.0.clone(),
        })
    }
}

#[derive(PartialEq)]
struct Filter {
    weights: WeightId,
    bias: Option<WeightId>,
    dilation: usize,
    silu: bool,
}

struct Contract {
    group: SharedWeightGroup,
    batch: usize,
    filters: Vec<Filter>,
}

/// Chronological raw inputs per filter, in the proven feedback order.
pub struct ConvChainState {
    contract: Arc<Contract>,
    histories: Vec<Vec<f32>>,
}

impl ConvChainState {
    pub fn histories(&self) -> &[Vec<f32>] {
        &self.histories
    }
}

enum Execution {
    Whole(StateProgram<ConvChainRegion>),
    Separate(Vec<StateProgram<ConvRegion>>),
}

impl Execution {
    fn select(
        region: ConvChainRegion,
        providers: &[&dyn ExecutionProvider],
    ) -> Result<StateSelection<Self>> {
        let mut declines = Vec::new();
        for &ep in providers {
            // Keep provider priority even if a later provider can fuse.
            if let Some(compiler) = ep.conv_chain_compiler() {
                match Offer::probe_one(std::slice::from_ref(&region), ep, Some(compiler)) {
                    Ok(offer) => {
                        return Ok(StateSelection {
                            declines,
                            program: Some(Self::Whole(offer.compile(region)?)),
                        });
                    }
                    Err(miss) => declines.push(miss),
                }
            }
            match Offer::probe_one(region.stages(), ep, ep.conv_chunk_compiler()) {
                Ok(offer) => {
                    return Ok(StateSelection {
                        declines,
                        program: Some(Self::Separate(offer.compile_all(region.into_stages())?)),
                    });
                }
                Err(miss) => declines.push(miss),
            }
        }
        Ok(StateSelection {
            declines,
            program: None,
        })
    }

    fn stage(&self, i: usize) -> &ConvRegion {
        match self {
            Self::Whole(program) => &program.region().stages()[i],
            Self::Separate(programs) => programs[i].region(),
        }
    }

    fn placement(&self) -> (&str, DeviceId) {
        match self {
            Self::Whole(p) => (p.provider(), p.device()),
            Self::Separate(parts) => (parts[0].provider(), parts[0].device()),
        }
    }
}

struct Stage {
    weights: Parameter,
    bias: Option<Parameter>,
}

/// Immutable programs for a single signal path. Siblings may vary chunk
/// length but must agree on the entire ordered computation and trust scope.
pub struct ConvChain {
    execution: Execution,
    stages: Vec<Stage>,
    contract: Arc<Contract>,
    history_bytes: usize,
    _owner: SharedWeightSessionGuard,
}

pub struct StagedConvChain {
    /// Only accepted samples, compacted per row in [B,C,accepted] order.
    pub signal: Vec<f32>,
    pub state: ConvChainState,
}

impl ConvChain {
    /// Select a single provider for every stage before accessing any bytes.
    /// The limit covers decoded FP32 payloads for distinct initializer ports.
    pub fn select(
        plan: ConvChainPlan<'_>,
        providers: &[&dyn ExecutionProvider],
        store: &WeightStore,
        group: &SharedWeightGroup,
        weight_byte_limit: usize,
    ) -> Result<StateSelection<Self>> {
        let (region, sources) = plan.into_parts();
        let StateSelection { declines, program } = Execution::select(region, providers)?;
        let Some(execution) = program else {
            return Ok(StateSelection {
                declines,
                program: None,
            });
        };
        let batch = execution.stage(0).batch();
        let (provider, device) = execution.placement();
        // Both paths consume the same decoded FP32 parameter representation.
        let namespace = EpArtifactNamespace::new(provider, device, ConvRegion::PROFILE);
        let owner = group.attach_session(ConvRegion::PROFILE);
        let mut remaining = weight_byte_limit;
        // A graph may use the same initializer at every stage. Resolve and
        // hash that exact source descriptor once while the graph is borrowed.
        let mut loaded = HashMap::<ValueId, Parameter>::new();
        let mut load = |(key, weight): (ValueId, &WeightRef)| -> Result<Parameter> {
            if let Some(p) = loaded.get(&key) {
                return Ok(p.clone());
            }
            let bytes = store.bytes(weight).ok_or_else(|| {
                rejected(format!(
                    "CausalConvWithState {key:?} {:?} initializer has no admitted bytes. Resolve its original backing before selecting the chain",
                    weight.dims()
                ))
            })?;
            if nxrt_ir::checked_expected_bytes(weight.dtype(), weight.dims()) != Some(bytes.len()) {
                return Err(rejected(format!(
                    "CausalConvWithState expected FP32 {:?}, found {} initializer bytes. Supply the complete weight range",
                    weight.dims(),
                    bytes.len()
                )));
            }
            remaining = remaining.checked_sub(bytes.len()).ok_or_else(|| {
                rejected(format!(
                    "CausalConvWithState exceeds {weight_byte_limit} initializer bytes at {key:?}. Increase the weight limit or select a smaller chain"
                ))
            })?;
            let p = Parameter::acquire(&owner, &namespace, weight, bytes)?;
            loaded.insert(key, p.clone());
            Ok(p)
        };
        let mut history_bytes = 0usize;
        let mut filters = Vec::with_capacity(sources.len());
        let mut stages = Vec::with_capacity(sources.len());
        for (i, source) in sources.into_iter().enumerate() {
            let r = execution.stage(i);
            let size = r.batch() * r.channels() * r.history() * size_of::<f32>();
            history_bytes = history_bytes.checked_add(size).ok_or_else(|| {
                rejected(
                    "Combined convolution history exceeds addressable memory. Use a smaller chain"
                        .into(),
                )
            })?;
            let weights = load(source.weights)?;
            let bias = source.bias.map(&mut load).transpose()?;
            filters.push(Filter {
                weights: weights.id,
                bias: bias.as_ref().map(|b| b.id),
                dilation: r.dilation(),
                silu: r.silu(),
            });
            stages.push(Stage { weights, bias });
        }
        let contract = Arc::new(Contract {
            group: group.clone(),
            batch,
            filters,
        });
        Ok(StateSelection {
            declines,
            program: Some(Self {
                execution,
                stages,
                contract,
                history_bytes,
                _owner: owner,
            }),
        })
    }

    pub fn regions(&self) -> impl ExactSizeIterator<Item = &ConvRegion> {
        (0..self.stages.len()).map(|i| self.execution.stage(i))
    }

    pub fn provider(&self) -> &str {
        self.execution.placement().0
    }
    pub fn device(&self) -> DeviceId {
        self.execution.placement().1
    }
    pub fn is_fused(&self) -> bool {
        matches!(self.execution, Execution::Whole(_))
    }

    /// Start from explicit raw histories, one [B,C,H] array per stage.
    pub fn initial(&self, histories: Vec<Vec<f32>>) -> Result<ConvChainState> {
        if histories.len() != self.stages.len() {
            return Err(rejected(format!(
                "Expected {} convolution histories, got {}. Bind all feedback pairs in order",
                self.stages.len(),
                histories.len()
            )));
        }
        for (i, (r, data)) in self.regions().zip(&histories).enumerate() {
            let expected = r.batch() * r.channels() * r.history();
            if data.len() != expected {
                return Err(rejected(format!(
                    "Convolution history {i} needs {expected} FP32 samples, got {}. Restore the complete chronological row set",
                    data.len()
                )));
            }
        }
        Ok(ConvChainState {
            contract: self.contract.clone(),
            histories,
        })
    }

    /// Stage one known prefix without publishing. Bound simultaneous signal
    /// outputs (at most two) plus all successor histories. The caller owns
    /// inputs, the old version, weight storage and provider-private workspace.
    pub fn stage(
        &self,
        base: &ConvChainState,
        input: &[f32],
        accepted: usize,
        byte_limit: usize,
    ) -> Result<StagedConvChain> {
        if !Arc::ptr_eq(&self.contract, &base.contract)
            && (!self.contract.group.ptr_eq(&base.contract.group)
                || self.contract.batch != base.contract.batch
                || self.contract.filters != base.contract.filters)
        {
            return Err(rejected("Convolution history belongs to another weight group, filter sequence or batch. Bind a compatible sibling or replay from a fresh history".into()));
        }
        let rows = self.contract.batch * self.execution.stage(0).channels();
        let length = input.len() / rows;
        if !input.len().is_multiple_of(rows) || accepted > length {
            return Err(rejected(format!(
                "Cannot accept {accepted} samples from {} FP32 elements in {rows} rows. Supply complete rows and a prefix within the chunk",
                input.len()
            )));
        }
        let required = std::mem::size_of_val(input)
            .checked_mul(if self.is_fused() {
                1
            } else {
                self.stages.len().min(2)
            })
            .and_then(|n| n.checked_add(self.history_bytes));
        if required.is_none_or(|n| n > byte_limit) {
            return Err(rejected(format!(
                "Convolution chain exceeds the staging limit of {byte_limit} bytes. Increase it or use a shorter chunk"
            )));
        }
        let ConvChainOutput {
            mut signal,
            histories,
        } = match &self.execution {
            Execution::Whole(program) => {
                let operands = self
                    .stages
                    .iter()
                    .zip(&base.histories)
                    .map(|(stage, history)| ConvOperands {
                        weights: &stage.weights.samples,
                        bias: stage.bias.as_ref().map(|b| b.samples.as_slice()),
                        history,
                    })
                    .collect();
                program.dispatch(ConvChainDispatch::bind(
                    program.region(),
                    input,
                    operands,
                    accepted,
                )?)?
            }
            Execution::Separate(programs) => self.run_separate(programs, base, input, accepted)?,
        };
        if accepted < length {
            for row in 0..rows {
                signal.copy_within(row * length..row * length + accepted, row * accepted);
            }
            signal.truncate(rows * accepted);
        }
        Ok(StagedConvChain {
            signal,
            state: ConvChainState {
                contract: self.contract.clone(),
                histories,
            },
        })
    }

    fn run_separate(
        &self,
        programs: &[StateProgram<ConvRegion>],
        base: &ConvChainState,
        input: &[f32],
        accepted: usize,
    ) -> Result<ConvChainOutput> {
        let mut histories = Vec::with_capacity(self.stages.len());
        let mut signal = None;
        for ((stage, past), program) in self.stages.iter().zip(&base.histories).zip(programs) {
            let chunk = ConvChunk {
                input: signal.as_deref().unwrap_or(input),
                weights: &stage.weights.samples,
                bias: stage.bias.as_ref().map(|b| b.samples.as_slice()),
            };
            let call = ConvDispatch::bind(program.region(), chunk, past, 0)?;
            let y = program.dispatch(call)?;
            let mut next = Vec::with_capacity(past.len());
            if !past.is_empty() {
                for span in call.history_after(accepted)?.flatten() {
                    next.extend_from_slice(span);
                }
            }
            histories.push(next);
            signal = Some(y);
        }
        Ok(ConvChainOutput {
            signal: signal.expect("the proof requires a nonempty chain"),
            histories,
        })
    }
}
