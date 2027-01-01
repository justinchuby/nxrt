use super::*;

pub(super) struct DequantizedExpert {
    pub(super) expert: usize,
    pub(super) fc1: Vec<f32>,
    pub(super) fc2: Vec<f32>,
    pub(super) fc3: Option<Vec<f32>>,
    pub(super) _residency: Option<DequantizedExpertResidency>,
    // Payloads above are destroyed before returning their owned Host capacity.
    pub(super) _grant: Option<Arc<DerivedWeightGrant>>,
}

impl DequantizedExpert {
    pub(super) fn view(&self) -> ExpertExecutionView<'_> {
        ExpertExecutionView::Dense {
            expert: self.expert,
            fc1: &self.fc1,
            fc2: &self.fc2,
            fc3: self.fc3.as_deref(),
        }
    }

    pub(super) fn refill(
        &mut self,
        expert: usize,
        fc1: &QuantizedExperts<'_>,
        fc2: &QuantizedExperts<'_>,
        fc3: Option<&QuantizedExperts<'_>>,
    ) -> Result<()> {
        // Resolve every destination geometry before overwriting any projection.
        for (source, len) in [(fc1, self.fc1.len()), (fc2, self.fc2.len())] {
            source.validate_expert_output(expert, len)?;
        }
        match (fc3, self.fc3.as_deref()) {
            (Some(source), Some(output)) => source.validate_expert_output(expert, output.len())?,
            (None, None) => {}
            _ => {
                return Err(error(
                    "serial expert refill changed its FC3 presence; retain the operation's resolved projection set",
                ));
            }
        }
        fc1.dequantize_expert_into(expert, &mut self.fc1)
            .map_err(|source| EpError::Backend {
                operation: "QMoE FC1 refill",
                source: Box::new(source),
            })?;
        fc2.dequantize_expert_into(expert, &mut self.fc2)
            .map_err(|source| EpError::Backend {
                operation: "QMoE FC2 refill",
                source: Box::new(source),
            })?;
        if let (Some(source), Some(output)) = (fc3, &mut self.fc3) {
            source
                .dequantize_expert_into(expert, output)
                .map_err(|source| EpError::Backend {
                    operation: "QMoE FC3 refill",
                    source: Box::new(source),
                })?;
        }
        self.expert = expert;
        Ok(())
    }

    pub(super) fn load(
        expert: usize,
        fc1: &QuantizedExperts<'_>,
        fc2: &QuantizedExperts<'_>,
        fc3: Option<&QuantizedExperts<'_>>,
        track_residency: bool,
        grant: Option<Arc<DerivedWeightGrant>>,
    ) -> Result<Self> {
        Ok(Self {
            expert,
            fc1: fc1.dequantize_expert(expert)?,
            fc2: fc2.dequantize_expert(expert)?,
            fc3: fc3
                .map(|weights| weights.dequantize_expert(expert))
                .transpose()?,
            _residency: track_residency.then(DequantizedExpertResidency::new),
            _grant: grant,
        })
    }
}

pub(super) struct DequantizedExpertResidency;

impl DequantizedExpertResidency {
    pub(super) fn new() -> Self {
        metrics().record_dequantized_expert_materialized();
        Self
    }
}

impl Drop for DequantizedExpertResidency {
    fn drop(&mut self) {
        metrics().record_dequantized_expert_released();
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ExpertCacheKey {
    pub(super) layer_id: u32,
    pub(super) expert: usize,
    pub(super) bits: usize,
    pub(super) block_size: usize,
    pub(super) out_and_in_features: Vec<(usize, usize)>,
    pub(super) source_regions: Vec<ExternalMmapRegion>,
}

impl ExpertCacheKey {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        layer_id: u32,
        expert: usize,
        bits: usize,
        block_size: usize,
        fc1: &QuantizedExpertMetadata,
        fc2: &QuantizedExpertMetadata,
        fc3: Option<&QuantizedExpertMetadata>,
    ) -> Self {
        let mut out_and_in_features = vec![
            (fc1.out_features, fc1.in_features),
            (fc2.out_features, fc2.in_features),
        ];
        let mut source_regions = Vec::with_capacity(
            fc1.mapped_regions.len()
                + fc2.mapped_regions.len()
                + fc3.map_or(0, |weights| weights.mapped_regions.len()),
        );
        source_regions.extend_from_slice(&fc1.mapped_regions);
        source_regions.extend_from_slice(&fc2.mapped_regions);
        if let Some(weights) = fc3 {
            out_and_in_features.push((weights.out_features, weights.in_features));
            source_regions.extend_from_slice(&weights.mapped_regions);
        }
        Self {
            layer_id,
            expert,
            bits,
            block_size,
            out_and_in_features,
            source_regions,
        }
    }
}

/// Policy lookup and payload publication are separate from dense allocation.
pub(super) enum ExpertLease {
    Hit(Arc<DequantizedExpert>),
    Filled(Arc<DequantizedExpert>),
    Transient,
    Refused(nxrt_memory_api::MemoryError),
}

/// The resolved execution choice travels through the prefetch worker too.
pub(super) enum ExpertExecution {
    Dense(Arc<DequantizedExpert>),
    // Box avoids embedding the full payload in ordinary cache/prefetch channel
    // messages while the serial path transfers unique ownership without refcounts.
    OwnedDense(Box<DequantizedExpert>),
    RowStreamed {
        expert: usize,
        reason: nxrt_memory_api::MemoryError,
    },
}

/// A compute-only borrow cannot clone a payload owner or its grant. In
/// particular, a serial window never lends an Arc that could outlive compute.
#[derive(Clone, Copy)]
pub(super) enum ExpertExecutionView<'a> {
    Dense {
        expert: usize,
        fc1: &'a [f32],
        fc2: &'a [f32],
        fc3: Option<&'a [f32]>,
    },
    RowStreamed {
        expert: usize,
        reason: &'a nxrt_memory_api::MemoryError,
    },
}

impl ExpertExecutionView<'_> {
    pub(super) fn expert(self) -> usize {
        match self {
            Self::Dense { expert, .. } | Self::RowStreamed { expert, .. } => expert,
        }
    }
}

impl ExpertExecution {
    pub(super) fn view(&self) -> ExpertExecutionView<'_> {
        match self {
            Self::Dense(weights) => weights.view(),
            Self::OwnedDense(weights) => weights.view(),
            Self::RowStreamed { expert, reason } => ExpertExecutionView::RowStreamed {
                expert: *expert,
                reason,
            },
        }
    }
}

/// Selects bookkeeping for a serial payload; this value owns no capacity.
#[derive(Clone, Copy)]
pub(super) enum SerialExpertSource<'operation, 'cache> {
    Offload(&'operation HostCacheOperation<'cache>),
    Transient(&'operation DerivedWeightMemory),
}

/// One complete expert allowance, kept only across serial zero-retention
/// groups. The first successful load establishes it; declines keep the original
/// per-expert retry order. Holding it between groups intentionally prevents
/// another request from taking this allowance until this operation finishes.
pub(super) struct SerialStreamingWindow<'operation, 'cache> {
    pub(super) source: SerialExpertSource<'operation, 'cache>,
    pub(super) fc1: QuantizedExperts<'operation>,
    pub(super) fc2: QuantizedExperts<'operation>,
    pub(super) fc3: Option<QuantizedExperts<'operation>>,
    pub(super) payload: Option<Box<DequantizedExpert>>,
}

impl<'operation, 'cache> SerialStreamingWindow<'operation, 'cache> {
    pub(super) fn for_transient(
        groups: usize,
        memory: &'operation DerivedWeightMemory,
        fc1: &QuantizedExperts<'operation>,
        fc2: &QuantizedExperts<'operation>,
        fc3: Option<&QuantizedExperts<'operation>>,
    ) -> Result<Option<Self>> {
        if groups <= 1
            || !memory.is_governed()
            || QuantizedExpertMetadata::expanded_bytes(
                fc1.metadata,
                fc2.metadata,
                fc3.map(|fc| fc.metadata),
            )? == 0
        {
            return Ok(None);
        }
        Ok(Some(Self {
            source: SerialExpertSource::Transient(memory),
            fc1: *fc1,
            fc2: *fc2,
            fc3: fc3.copied(),
            payload: None,
        }))
    }

    pub(super) fn with_expert<T>(
        &mut self,
        expert: usize,
        compute: impl for<'weights> FnOnce(ExpertExecutionView<'weights>) -> Result<T>,
    ) -> Result<T> {
        let previous = self.payload.take();
        let memory = match self.source {
            SerialExpertSource::Offload(operation) => &operation.cache.memory,
            SerialExpertSource::Transient(memory) => memory,
        };
        let scope = ExpertMemoryScope::OnDemand(memory);
        let load = || match previous {
            Some(mut payload) => {
                payload.refill(expert, &self.fc1, &self.fc2, self.fc3.as_ref())?;
                Ok(ExpertExecution::OwnedDense(payload))
            }
            None => match self.source {
                SerialExpertSource::Offload(_) => {
                    scope.load(expert, &self.fc1, &self.fc2, self.fc3.as_ref())
                }
                SerialExpertSource::Transient(_) => load_transient_expert(
                    expert,
                    &self.fc1,
                    &self.fc2,
                    self.fc3.as_ref(),
                    memory,
                    false,
                ),
            },
        };
        let execution = match self.source {
            SerialExpertSource::Offload(operation) => lease_route_first_expert_with(
                operation,
                expert,
                &self.fc1,
                &self.fc2,
                self.fc3.as_ref(),
                &scope,
                load,
            )?,
            SerialExpertSource::Transient(_) => load()?,
        };
        let payload = match execution {
            ExpertExecution::OwnedDense(payload) => payload,
            ExpertExecution::Dense(payload) => Box::new(Arc::try_unwrap(payload).map_err(|_| error(
                "serial zero-retention expert unexpectedly has another payload owner; report this internal ownership violation and retry with a fresh session"
            ))?),
            ExpertExecution::RowStreamed { expert, reason } => return compute(ExpertExecutionView::RowStreamed { expert, reason: &reason }),
        };
        // A refill/read failure drops the taken payload before reaching compute.
        // Compute errors preserve complete backing until operation exit; panic
        // unwinds this local owner. No Arc or grant enters the callback.
        let result = compute(payload.view());
        self.payload = Some(payload);
        result
    }
}

/// A streaming-only allowance is never attached to retained state.
/// Cacheable prefetch instead splits one exact payload grant for each initially
/// missing selected expert; active hits are pinned through the operation.
pub(super) enum ExpertMemoryScope<'a> {
    OnDemand(&'a DerivedWeightMemory),
    StreamingWindow(Arc<DerivedWeightGrant>),
    Selected {
        grants: Mutex<BTreeMap<usize, DerivedWeightGrant>>,
        _pins: Vec<Arc<DequantizedExpert>>,
    },
}

pub(super) enum ExpertGrantAdmission {
    Granted(Option<Arc<DerivedWeightGrant>>),
    Declined(nxrt_memory_api::MemoryError),
}

pub(super) fn owned_expert_grant(grant: DerivedWeightGrant) -> Option<Arc<DerivedWeightGrant>> {
    match grant {
        DerivedWeightGrant::Empty | DerivedWeightGrant::Local => None,
        grant => Some(Arc::new(grant)),
    }
}

impl ExpertMemoryScope<'_> {
    pub(super) fn grant(
        &self,
        expert: usize,
        bytes: usize,
        retained: bool,
    ) -> Result<ExpertGrantAdmission> {
        match self {
            Self::OnDemand(memory) => match memory.try_grant(bytes)? {
                WeightAdmission::Granted(grant) => {
                    Ok(ExpertGrantAdmission::Granted(owned_expert_grant(grant)))
                }
                WeightAdmission::Declined(reason) => Ok(ExpertGrantAdmission::Declined(reason)),
            },
            Self::StreamingWindow(grant) => {
                if retained {
                    return Err(error(
                        "a retained QMoE expert cannot borrow a streaming-only grant; prepare individual selected-expert grants before admitting retained payloads",
                    ));
                }
                Ok(ExpertGrantAdmission::Granted(Some(Arc::clone(grant))))
            }
            Self::Selected { grants, .. } => {
                let grant = grants.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&expert)
                    .ok_or_else(|| error(format!("QMoE expert {expert} has no unused preflight payload grant; selected experts must be unique and initially resident entries must stay pinned")))?;
                Ok(ExpertGrantAdmission::Granted(owned_expert_grant(grant)))
            }
        }
    }

    pub(super) fn load(
        &self,
        expert: usize,
        fc1: &QuantizedExperts<'_>,
        fc2: &QuantizedExperts<'_>,
        fc3: Option<&QuantizedExperts<'_>>,
    ) -> Result<ExpertExecution> {
        match self.grant(
            expert,
            QuantizedExpertMetadata::expanded_bytes(
                fc1.metadata,
                fc2.metadata,
                fc3.map(|weights| weights.metadata),
            )?,
            false,
        )? {
            ExpertGrantAdmission::Granted(grant) => Ok(ExpertExecution::Dense(Arc::new(
                DequantizedExpert::load(expert, fc1, fc2, fc3, true, grant)?,
            ))),
            ExpertGrantAdmission::Declined(reason) => {
                Ok(ExpertExecution::RowStreamed { expert, reason })
            }
        }
    }
}

pub(super) fn load_transient_expert(
    expert: usize,
    fc1: &QuantizedExperts<'_>,
    fc2: &QuantizedExperts<'_>,
    fc3: Option<&QuantizedExperts<'_>>,
    memory: &DerivedWeightMemory,
    track_residency: bool,
) -> Result<ExpertExecution> {
    match memory.try_grant(QuantizedExpertMetadata::expanded_bytes(
        fc1.metadata,
        fc2.metadata,
        fc3.map(|weights| weights.metadata),
    )?)? {
        WeightAdmission::Granted(grant) => {
            Ok(ExpertExecution::Dense(Arc::new(DequantizedExpert::load(
                expert,
                fc1,
                fc2,
                fc3,
                track_residency,
                owned_expert_grant(grant),
            )?)))
        }
        WeightAdmission::Declined(reason) => Ok(ExpertExecution::RowStreamed { expert, reason }),
    }
}
