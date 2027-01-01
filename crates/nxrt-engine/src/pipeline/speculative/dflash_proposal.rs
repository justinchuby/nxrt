use super::*;

impl WorkflowRuntime {
    /// Materialize one target-hidden-conditioned DFlash proposal block.
    ///
    /// Shared batching is intentionally not claimed: this path admits exactly
    /// one request row and tells a batching caller to execute rows in isolation
    /// before the proposer mutates draft-private state. The same contract and
    /// component dispatch are used for every isolated row.
    pub(crate) fn propose_dflash(
        &self,
        run: &PipelineTensors,
        options: DFlashProposalOptions,
    ) -> anyhow::Result<DFlashProposal> {
        self.require_execution_admitted()?;
        let contract = self
            .plan
            .speculative
            .as_ref()
            .context("package declares no speculative contract")?;
        let plan = DFlashPlan::resolve(contract, &self.plan.workflow)?;
        anyhow::ensure!(
            options.width >= 1,
            "DFlash proposal width must be at least 1"
        );
        anyhow::ensure!(
            options.width <= contract.max_proposal_width,
            "requested DFlash proposal width {} exceeds max_proposal_width {}",
            options.width,
            contract.max_proposal_width
        );
        if matches!(options.mode, DFlashProposalMode::Sampling { .. }) {
            anyhow::ensure!(
                plan.has_sampling_probabilities(),
                "DFlash sampling requires declared proposal probabilities, but contract \
                 version {} exposes neither full-vocabulary probabilities nor a DFlash 2 \
                 selector distribution; use greedy execution or re-export the proposer",
                plan.version
            );
        }

        let proposer = self
            .plan
            .workflow
            .components
            .get(&contract.proposer)
            .expect("metadata validation admitted the proposer");
        let residency = self.component_execution_residency()?;
        let ops = super::super::device_ops::tensor_ops_for_residency(residency)?;

        let mut hidden_sources = Vec::with_capacity(plan.conditioning.sources.len());
        let mut conditioning_trace = Vec::with_capacity(plan.conditioning.sources.len());
        let mut batch = None;
        let mut context = None;
        let mut hidden_total = 0usize;
        let mut hidden_dtype = None;
        for source in &plan.conditioning.sources {
            let value_name = plan.target_outputs.get(&source.output).with_context(|| {
                format!(
                    "DFlash conditioning source {}::{} has no workflow output binding",
                    source.component, source.output
                )
            })?;
            let value = run.get(value_name).with_context(|| {
                format!(
                    "DFlash conditioning source {}::{} expects workflow value '{value_name}', \
                     which the target pass did not produce",
                    source.component, source.output
                )
            })?;
            let shape = value.shape();
            anyhow::ensure!(
                shape.len() == 3,
                "DFlash conditioning source {}::{} has shape {shape:?}; expected \
                 [batch, sequence, hidden]",
                source.component,
                source.output
            );
            let source_batch = usize::try_from(shape[0]).context("negative DFlash batch extent")?;
            let source_context =
                usize::try_from(shape[1]).context("negative DFlash context extent")?;
            let source_hidden =
                usize::try_from(shape[2]).context("negative DFlash hidden extent")?;
            if let Some(expected) = batch {
                anyhow::ensure!(
                    source_batch == expected,
                    "DFlash conditioning source {}::{} has batch {source_batch}, expected \
                     {expected}",
                    source.component,
                    source.output
                );
            } else {
                batch = Some(source_batch);
            }
            if let Some(expected) = context {
                anyhow::ensure!(
                    source_context == expected,
                    "DFlash conditioning source {}::{} has sequence {source_context}, expected \
                     {expected}",
                    source.component,
                    source.output
                );
            } else {
                context = Some(source_context);
            }
            if let Some(expected) = hidden_dtype {
                anyhow::ensure!(
                    value.dtype() == expected,
                    "DFlash conditioning source {}::{} has {:?}, expected {expected:?}; \
                     concatenate inputs must share one tensor currency",
                    source.component,
                    source.output,
                    value.dtype()
                );
            } else {
                hidden_dtype = Some(value.dtype());
            }
            hidden_total = hidden_total
                .checked_add(source_hidden)
                .context("DFlash conditioning hidden width overflow")?;
            conditioning_trace.push(DFlashConditioningTrace {
                source: format!("{}::{}", source.component, source.output),
                shape: shape.to_vec(),
            });
            hidden_sources.push(ops.adopt(value).with_context(|| {
                format!(
                    "bring DFlash conditioning source {}::{} onto {residency}",
                    source.component, source.output
                )
            })?);
        }
        let batch = batch.context("DFlash declares no target hidden conditioning sources")?;
        let context = context.context("DFlash target hidden context is unavailable")?;
        anyhow::ensure!(
            batch == 1,
            "shared DFlash proposal batching is not supported for batch {batch}; decline the \
             shared optimization before mutation and execute each request row in isolation"
        );
        anyhow::ensure!(
            context > 0,
            "DFlash conditioning requires at least one accepted target-hidden position"
        );
        let hidden_dtype = hidden_dtype.expect("a non-empty source list has a dtype");
        let conditioning = ops.zeros(
            &[
                i64::try_from(batch).context("DFlash batch exceeds i64")?,
                i64::try_from(context).context("DFlash context exceeds i64")?,
                i64::try_from(hidden_total).context("DFlash hidden width exceeds i64")?,
            ],
            hidden_dtype,
        )?;
        let mut hidden_offset = 0usize;
        for source in &hidden_sources {
            ops.scatter_into_last_axis(&conditioning, hidden_offset, source)?;
            hidden_offset += usize::try_from(
                *source
                    .shape()
                    .last()
                    .context("DFlash hidden source has rank zero")?,
            )
            .context("negative DFlash hidden width")?;
        }

        let block_len = proposer
            .ports
            .inputs
            .get(&plan.block.noise_embeddings_input)
            .and_then(|contract| contract.shape.get(1))
            .and_then(|dimension| match dimension {
                nxrt_metadata::TensorDimension::Fixed(extent) => usize::try_from(*extent).ok(),
                nxrt_metadata::TensorDimension::Symbol(_) | nxrt_metadata::TensorDimension::Any => {
                    None
                }
            })
            .with_context(|| {
                format!(
                    "DFlash proposer '{}' noise input '{}' must declare a fixed block extent; \
                     proposal width is runtime policy within that structural capacity",
                    contract.proposer, plan.block.noise_embeddings_input
                )
            })?;
        anyhow::ensure!(
            plan.block.first_candidate_position + options.width <= block_len,
            "requested DFlash width {} does not fit declared block extent {block_len} with first \
             candidate position {}",
            options.width,
            plan.block.first_candidate_position
        );
        let embedding =
            self.embedding_table_resident(&plan.shared_weights.input_embedding, residency)?;
        anyhow::ensure!(
            options.anchor_token >= 0 && (options.anchor_token as usize) < embedding.vocab_size(),
            "DFlash anchor token {} is outside shared target vocabulary {}",
            options.anchor_token,
            embedding.vocab_size()
        );
        anyhow::ensure!(
            (plan.block.mask_token_id as usize) < embedding.vocab_size(),
            "DFlash mask token {} is outside shared target vocabulary {}",
            plan.block.mask_token_id,
            embedding.vocab_size()
        );
        let mut noise_ids = vec![i64::from(plan.block.mask_token_id); block_len];
        noise_ids[plan.block.anchor_position] = options.anchor_token;
        let gathered = ops.gather_rows(embedding.value(), &noise_ids)?;
        let noise_embeddings = alias_with_shape(
            gathered,
            &[
                1,
                i64::try_from(block_len).context("DFlash block length exceeds i64")?,
                i64::try_from(embedding.hidden_size())
                    .context("DFlash embedding width exceeds i64")?,
            ],
        )
        .map_err(|error| anyhow::anyhow!("shape DFlash noise embeddings: {error}"))?;
        let masked_positions = Value::from_raw_bytes(
            (0..block_len)
                .map(|position| u8::from(position >= plan.block.first_candidate_position))
                .collect(),
            &[1, block_len as i64],
            DataType::Bool,
        )?;
        let total_positions = context
            .checked_add(block_len)
            .context("DFlash position length overflow")?;
        let position_ids = Value::from_slice_i64(
            &(0..total_positions)
                .map(|offset| {
                    options
                        .context_start_position
                        .checked_add(offset as i64)
                        .context("DFlash absolute position overflow")
                })
                .collect::<anyhow::Result<Vec<_>>>()?,
            &[1, total_positions as i64],
        )?;
        let attention_contract = proposer
            .ports
            .inputs
            .get(&plan.block.attention_mask_input)
            .expect("metadata validation admitted the attention-mask input");
        let attention_mask = match attention_contract.dtype.as_str() {
            "bool" => Value::from_raw_bytes(
                vec![1; total_positions],
                &[1, total_positions as i64],
                DataType::Bool,
            )?,
            "int64" => {
                Value::from_slice_i64(&vec![1; total_positions], &[1, total_positions as i64])?
            }
            dtype => anyhow::bail!(
                "DFlash attention mask port '{}' has unsupported dtype {dtype}; metadata \
                 admission should have required bool or int64",
                plan.block.attention_mask_input
            ),
        };
        let output_projection = self.shared_initializer(&plan.shared_weights.output_projection)?;
        let projection_shape = output_projection.shape();
        let expected_projection = match plan.shared_weights.output_projection.layout {
            nxrt_metadata::MaskedBlockProjectionLayout::HiddenVocabulary => {
                [embedding.hidden_size(), embedding.vocab_size()]
            }
            nxrt_metadata::MaskedBlockProjectionLayout::VocabularyHidden => {
                [embedding.vocab_size(), embedding.hidden_size()]
            }
        };
        anyhow::ensure!(
            projection_shape == [expected_projection[0] as i64, expected_projection[1] as i64],
            "DFlash shared output projection '{}' has shape {projection_shape:?}, but layout \
             {:?} and embedding [{}, {}] require [{}, {}]",
            plan.shared_weights.output_projection.initializer,
            plan.shared_weights.output_projection.layout,
            embedding.vocab_size(),
            embedding.hidden_size(),
            expected_projection[0],
            expected_projection[1]
        );

        let overridden = [
            plan.conditioning.proposer_input.as_str(),
            plan.block.noise_embeddings_input.as_str(),
            plan.block.masked_positions_input.as_str(),
            plan.block.position_ids_input.as_str(),
            plan.block.attention_mask_input.as_str(),
            plan.shared_weights
                .output_projection
                .proposer_input
                .as_str(),
        ]
        .into_iter()
        .collect::<std::collections::HashSet<_>>();
        let mut owned_inputs = Vec::new();
        for (port, value_name) in &plan.proposer_bindings {
            if overridden.contains(port.as_str()) {
                continue;
            }
            let value = run.get(value_name).with_context(|| {
                format!(
                    "DFlash proposer '{}' input '{port}' references unavailable workflow value \
                     '{value_name}'",
                    contract.proposer
                )
            })?;
            owned_inputs.push((port.clone(), clone_value(value)?));
        }
        owned_inputs.extend([
            (plan.conditioning.proposer_input.clone(), conditioning),
            (plan.block.noise_embeddings_input.clone(), noise_embeddings),
            (plan.block.masked_positions_input.clone(), masked_positions),
            (plan.block.position_ids_input.clone(), position_ids),
            (plan.block.attention_mask_input.clone(), attention_mask),
            (
                plan.shared_weights.output_projection.proposer_input.clone(),
                clone_value(&output_projection)?,
            ),
        ]);
        let input_refs = owned_inputs
            .iter()
            .map(|(port, value)| (port.as_str(), value))
            .collect::<Vec<_>>();
        let produced = self.invoke_component_values(
            &contract.proposer,
            &input_refs,
            &plan.proposer_outputs,
            &std::collections::HashMap::new(),
            1,
        )?;
        let mut proposer_outputs = PipelineTensors::new();
        for (port, value) in produced {
            proposer_outputs.insert(port, value);
        }

        let candidate_value = proposer_outputs
            .get(&plan.outputs.candidate_tokens)
            .with_context(|| {
                format!(
                    "DFlash proposer '{}' did not produce candidate_tokens output '{}'",
                    contract.proposer, plan.outputs.candidate_tokens
                )
            })?;
        let candidate_shape = candidate_value.shape();
        anyhow::ensure!(
            candidate_shape.len() == 2 && candidate_shape[0] == 1,
            "DFlash candidate_tokens has shape {candidate_shape:?}; isolated execution requires \
             [1, proposal]"
        );
        let proposal_extent =
            usize::try_from(candidate_shape[1]).context("negative DFlash proposal extent")?;
        anyhow::ensure!(
            proposal_extent >= options.width,
            "DFlash proposer produced {proposal_extent} candidates for requested width {}",
            options.width
        );
        let mut tokens = candidate_value.to_vec_i64()?[..options.width].to_vec();
        for (position, token) in tokens.iter().copied().enumerate() {
            anyhow::ensure!(
                token >= 0 && (token as usize) < embedding.vocab_size(),
                "DFlash proposer emitted candidate token {token} at position {position}, outside \
                 shared target vocabulary {}",
                embedding.vocab_size()
            );
        }

        let mut probabilities =
            self.dflash_proposal_probabilities(&plan, &proposer_outputs, embedding.vocab_size())?;
        if let Some(probabilities) = &probabilities {
            anyhow::ensure!(
                probabilities.proposal_len() >= options.width,
                "DFlash proposer probabilities cover {} positions, requested {}",
                probabilities.proposal_len(),
                options.width
            );
            anyhow::ensure!(
                probabilities.vocabulary() == embedding.vocab_size(),
                "DFlash proposer probabilities use vocabulary {}, but the shared target \
                 embedding declares {}",
                probabilities.vocabulary(),
                embedding.vocab_size()
            );
        }

        let verification_seed = match options.mode {
            DFlashProposalMode::Greedy => 0,
            DFlashProposalMode::Sampling { seed } => {
                let probabilities = probabilities
                    .as_ref()
                    .context("DFlash sampling passed admission without a proposal distribution")?;
                let mut rng = StdRng::seed_from_u64(seed);
                for (position, token) in tokens.iter_mut().enumerate() {
                    let row = probabilities.row(position)?;
                    *token = sample_probability_row(&row, rng.random())? as i64;
                }
                rng.random()
            }
        };

        if let Some(position) = tokens
            .iter()
            .position(|token| options.eos_token_ids.contains(token))
        {
            tokens.truncate(position + 1);
            if let Some(probabilities) = &mut probabilities {
                probabilities.truncate(position + 1);
            }
        } else if let Some(probabilities) = &mut probabilities {
            probabilities.truncate(options.width);
        }

        Ok(DFlashProposal {
            tokens,
            probabilities,
            proposer_outputs,
            conditioning_trace,
            verification_seed,
        })
    }

    pub(super) fn dflash_proposal_probabilities(
        &self,
        plan: &DFlashPlan<'_>,
        outputs: &PipelineTensors,
        vocabulary: usize,
    ) -> anyhow::Result<Option<DFlashProposalProbabilities>> {
        if let MaskedBlockStructure::SelectorConvolutionV1 { selector, .. } = plan.structure {
            let Some(probability_port) = &selector.conditional_probabilities_output else {
                return Ok(None);
            };
            let ids = outputs
                .get(&selector.candidate_ids_output)
                .with_context(|| {
                    format!(
                        "DFlash 2 proposer did not produce selector candidate ids '{}'",
                        selector.candidate_ids_output
                    )
                })?;
            let probabilities = outputs.get(probability_port).with_context(|| {
                format!(
                    "DFlash 2 proposer did not produce selector conditional probabilities \
                     '{probability_port}'"
                )
            })?;
            let ids_shape = ids.shape();
            let probability_shape = probabilities.shape();
            anyhow::ensure!(
                ids_shape == probability_shape
                    && ids_shape.len() == 3
                    && ids_shape[0] == 1
                    && ids_shape[2] == selector.top_k as i64,
                "DFlash 2 selector ids/probabilities must both be [1, proposal, top_k={}], got \
                 {ids_shape:?} and {probability_shape:?}",
                selector.top_k
            );
            let proposal =
                usize::try_from(ids_shape[1]).context("negative DFlash 2 proposal extent")?;
            let candidate_ids = ids.to_vec_i64()?;
            let values = probabilities.to_vec_f32()?;
            validate_probability_rows(&values, proposal, selector.top_k, probability_port)?;
            return Ok(Some(DFlashProposalProbabilities::SparseCandidates {
                candidate_ids,
                values,
                proposal,
                candidates: selector.top_k,
                vocabulary,
            }));
        }
        if let Some(port) = &plan.outputs.proposal_probabilities {
            let value = outputs.get(port).with_context(|| {
                format!("DFlash proposer did not produce declared proposal probabilities '{port}'")
            })?;
            let shape = value.shape();
            anyhow::ensure!(
                shape.len() == 3 && shape[0] == 1,
                "DFlash proposal probabilities '{port}' have shape {shape:?}; expected \
                 [1, proposal, vocabulary]"
            );
            let proposal =
                usize::try_from(shape[1]).context("negative DFlash proposal probability extent")?;
            let declared_vocabulary = usize::try_from(shape[2])
                .context("negative DFlash probability vocabulary extent")?;
            anyhow::ensure!(
                declared_vocabulary == vocabulary,
                "DFlash proposal probabilities '{port}' declare vocabulary \
                 {declared_vocabulary}, but shared target weights declare {vocabulary}"
            );
            let values = value.to_vec_f32()?;
            validate_probability_rows(&values, proposal, vocabulary, port)?;
            return Ok(Some(DFlashProposalProbabilities::FullVocabulary {
                values,
                proposal,
                vocabulary,
            }));
        }
        Ok(None)
    }
}
