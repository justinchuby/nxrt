use super::Config;
use crate::registry::ModelProfile;
use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy)]
pub(crate) enum ExpertPolicy {
    None,
    Mixtral,
    Qwen { shared: bool },
    Olmoe,
    Granite { shared: bool },
}

#[derive(Clone, Copy)]
pub(crate) enum ExpertLayout {
    Standard(SplitExpertLayout),
    GraniteBanks,
}

#[derive(Clone, Copy)]
pub(crate) enum SharedExpertLayout {
    Concatenated(usize),
    SigmoidGate(usize),
}

#[derive(Clone, Copy)]
pub(crate) enum SplitExpertLayout {
    BlockSparse,
    Mlp,
}

impl SplitExpertLayout {
    pub(crate) fn router(self) -> &'static str {
        match self {
            Self::BlockSparse => "block_sparse_moe.gate",
            Self::Mlp => "mlp.gate",
        }
    }

    pub(crate) fn prefix(self) -> &'static str {
        match self {
            Self::BlockSparse => "block_sparse_moe.experts",
            Self::Mlp => "mlp.experts",
        }
    }

    pub(crate) fn roles(self) -> [&'static str; 3] {
        match self {
            Self::BlockSparse => ["w1", "w3", "w2"],
            Self::Mlp => ["gate_proj", "up_proj", "down_proj"],
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Experts {
    pub count: usize,
    pub selected: usize,
    pub intermediate: usize,
    pub shared: Option<SharedExpertLayout>,
    pub renormalize: bool,
    pub layout: ExpertLayout,
}

impl Config {
    pub(super) fn layer_experts(&self, profile: &ModelProfile) -> Result<Vec<Option<Experts>>> {
        let class = profile.class;
        let qwen_fields = self.num_experts.is_some()
            || self.moe_intermediate_size.is_some()
            || self.decoder_sparse_step.is_some()
            || self.mlp_only_layers.is_some()
            || self.norm_topk_prob.is_some();
        let mixtral_fields = self.num_local_experts.is_some() || self.router_jitter_noise.is_some();
        let qwen_shared = matches!(profile.experts, ExpertPolicy::Qwen { shared: true });
        ensure!(
            qwen_shared || self.shared_expert_intermediate_size.is_none(),
            "shared_expert_intermediate_size is not part of {class}; restore its original checkpoint config"
        );
        let shared = match self.shared_intermediate_size {
            None if qwen_shared => {
                let width = self.shared_expert_intermediate_size.unwrap_or(5632);
                ensure!(
                    width > 0,
                    "shared_expert_intermediate_size must be positive for {class}; supply the original shared expert width"
                );
                Some(SharedExpertLayout::SigmoidGate(width))
            }
            None => None,
            Some(width) => {
                ensure!(
                    matches!(profile.experts, ExpertPolicy::Granite { shared: true }),
                    "shared_intermediate_size is not part of {class}; restore its original checkpoint config"
                );
                let width = width.context(
                    "shared_intermediate_size cannot be null; supply the original shared width or zero for no shared MLP",
                )?;
                (width != 0).then_some(SharedExpertLayout::Concatenated(width))
            }
        };
        let mut schedule = vec![None; self.num_hidden_layers];
        let (expert_field, count, selected, intermediate, renormalize, step, dense_layers, layout) =
            match profile.experts {
                ExpertPolicy::Mixtral => {
                    ensure!(
                        !qwen_fields,
                        "Qwen expert fields are unsupported for {class}; restore num_local_experts and the original Mixtral routing config"
                    );
                    (
                        "num_local_experts",
                        self.num_local_experts.unwrap_or(8),
                        self.num_experts_per_tok.unwrap_or(2),
                        self.intermediate_size,
                        true,
                        1,
                        &[][..],
                        ExpertLayout::Standard(SplitExpertLayout::BlockSparse),
                    )
                }
                ExpertPolicy::Qwen { shared } => {
                    ensure!(
                        !mixtral_fields,
                        "Mixtral expert fields are unsupported for {class}; restore num_experts and the original Qwen3 MoE routing config"
                    );
                    (
                        "num_experts",
                        self.num_experts.unwrap_or(if shared { 60 } else { 128 }),
                        self.num_experts_per_tok
                            .unwrap_or(if shared { 4 } else { 8 }),
                        self.moe_intermediate_size
                            .unwrap_or(if shared { 1408 } else { 768 }),
                        self.norm_topk_prob.unwrap_or(false),
                        self.decoder_sparse_step.unwrap_or(1),
                        self.mlp_only_layers.as_deref().unwrap_or(&[]),
                        ExpertLayout::Standard(SplitExpertLayout::Mlp),
                    )
                }
                ExpertPolicy::Olmoe => {
                    ensure!(
                        self.moe_intermediate_size.is_none()
                            && self.decoder_sparse_step.is_none()
                            && self.mlp_only_layers.is_none()
                            && self.router_jitter_noise.is_none(),
                        "OLMoE routes every layer at its intermediate_size; remove fields from other expert layouts"
                    );
                    ensure!(
                        self.num_experts
                            .zip(self.num_local_experts)
                            .is_none_or(|(a, b)| a == b),
                        "OLMoE num_experts disagrees with num_local_experts; restore the original grouped expert count"
                    );
                    (
                        "num_experts",
                        self.num_experts.or(self.num_local_experts).unwrap_or(64),
                        self.num_experts_per_tok.unwrap_or(8),
                        self.intermediate_size,
                        self.norm_topk_prob.unwrap_or(false),
                        1,
                        &[][..],
                        ExpertLayout::Standard(SplitExpertLayout::Mlp),
                    )
                }
                ExpertPolicy::Granite { .. } => {
                    ensure!(
                        !qwen_fields && self.router_jitter_noise.is_none(),
                        "Granite MoE expects num_local_experts and its original selected-logit routing; remove fields from other expert layouts"
                    );
                    (
                        "num_local_experts",
                        self.num_local_experts.unwrap_or(8),
                        self.num_experts_per_tok.unwrap_or(2),
                        self.intermediate_size,
                        false,
                        1,
                        &[][..],
                        ExpertLayout::GraniteBanks,
                    )
                }
                ExpertPolicy::None => {
                    ensure!(
                        !qwen_fields
                            && !mixtral_fields
                            && self.num_experts_per_tok.is_none()
                            && self.output_router_logits.is_none()
                            && self.router_aux_loss_coef.is_none(),
                        "expert/router fields are unsupported for {class}; restore a dense config without expert settings"
                    );
                    return Ok(schedule);
                }
            };
        ensure!(
            !self.output_router_logits.unwrap_or(false),
            "output_router_logits=true is unsupported for the {class} inference signature; request logits and KV only"
        );
        ensure!(
            step > 0,
            "decoder_sparse_step=0 is invalid for {class}; declare a positive interval"
        );
        let mut dense = vec![false; self.num_hidden_layers];
        for &index in dense_layers {
            ensure!(
                index < dense.len() && !dense[index],
                "mlp_only_layers contains invalid or repeated layer {index} for {class}; declare each dense layer once within num_hidden_layers"
            );
            dense[index] = true;
        }
        if count == 0 && matches!(profile.experts, ExpertPolicy::Qwen { .. }) {
            return Ok(schedule);
        }
        ensure!(
            selected > 0 && selected <= count && i64::try_from(count).is_ok(),
            "{class} num_experts_per_tok={selected} must be positive and at most {expert_field}={count}; restore the original router geometry"
        );
        ensure!(
            intermediate > 0,
            "{class} expert intermediate width must be positive; restore the original expert projection geometry"
        );
        let experts = Some(Experts {
            count,
            selected,
            intermediate,
            shared,
            renormalize,
            layout,
        });
        for (index, slot) in schedule.iter_mut().enumerate() {
            if !dense[index] && (index + 1).is_multiple_of(step) {
                *slot = experts;
            }
        }
        Ok(schedule)
    }
}
