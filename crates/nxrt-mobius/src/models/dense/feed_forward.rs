use super::*;

pub(crate) fn feed_forward(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &FeedForwardWeights,
    activation: Activation,
    hidden: usize,
    used: &mut BTreeSet<String>,
) -> Result<(FeedForwardModule, usize)> {
    feed_forward_with(tensors, role, activation, hidden, used, |w, used| {
        source_affine(tensors, w, used)
    })
}

pub(super) fn routed_with_shared<R>(
    tensors: &BTreeMap<String, TensorBinding>,
    routed: R,
    hidden: usize,
    weights: &DenseSharedWeights,
    used: &mut BTreeSet<String>,
    affine: &mut impl FnMut(&LinearWeights, &mut BTreeSet<String>) -> Result<Linear>,
) -> Result<RoutedWithShared<R>> {
    let up = affine(&weights.up, used)?;
    let down = affine(&weights.down, used)?;
    let width = down.input_width();
    let gated = weights.gate.is_some() || width.checked_mul(2) == Some(up.output_width());
    let (shared, scalar_gate) = if gated {
        let pair = match &weights.gate {
            Some(gate) => nn::ProjectionPair::separate(affine(gate, used)?, up)?,
            None => nn::ProjectionPair::concatenated(up, [width, width])?,
        };
        let shared =
            GatedMlp::with_options(pair, down, weights.activation, None, weights.swiglu_clamp)?;
        let scalar_gate = weights
            .scalar_gate
            .as_ref()
            .map(|name| -> Result<_> {
                let p = source_parameter(tensors, name)?;
                used.insert(name.clone());
                if p.binding().logical_shape == [1, hidden] {
                    Ok(nn::SharedGate::Matrix(Linear::new(
                        p,
                        None,
                        DataType::Float32,
                    )?))
                } else {
                    Ok(nn::SharedGate::Vector(p))
                }
            })
            .transpose()?;
        (nn::SharedBranch::Gated(shared), scalar_gate)
    } else {
        (
            nn::SharedBranch::Plain(Mlp::new(up, down, weights.activation)?),
            None,
        )
    };
    RoutedWithShared::with_gate(hidden, routed, shared, scalar_gate, DataType::Float32)?
        .with_sum_scale(weights.sum_scale)
}

pub(super) fn feed_forward_with(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &FeedForwardWeights,
    activation: Activation,
    hidden: usize,
    used: &mut BTreeSet<String>,
    mut affine: impl FnMut(&LinearWeights, &mut BTreeSet<String>) -> Result<Linear>,
) -> Result<(FeedForwardModule, usize)> {
    match role {
        FeedForwardWeights::Plain { up, down } => {
            let up = affine(up, used)?;
            let down = affine(down, used)?;
            require(
                "plain MLP residual",
                up.input_width() == hidden && down.output_width() == hidden,
                "plain MLP input/output must match the residual hidden width",
            )?;
            let width = up.output_width();
            Ok((
                FeedForwardModule::Plain(Mlp::new(up, down, activation)?),
                width,
            ))
        }
        FeedForwardWeights::Gated { gate_up, down } => {
            let down = affine(down, used)?;
            let width = down.input_width();
            let pair = match gate_up {
                GateUpWeights::Separate { gate, up } => {
                    crate::nn::ProjectionPair::separate(affine(gate, used)?, affine(up, used)?)?
                }
                GateUpWeights::Concatenated { projection } => {
                    crate::nn::ProjectionPair::concatenated(
                        affine(projection, used)?,
                        [width, width],
                    )?
                }
            };
            require(
                "feed forward residual",
                pair.input_width() == hidden && down.output_width() == hidden,
                "gated MLP input/output widths must match the residual hidden width",
            )?;
            Ok((
                FeedForwardModule::Gated(Box::new(GatedMlp::new(pair, down, activation)?)),
                width,
            ))
        }
        FeedForwardWeights::GatedSubNorm {
            gate_up,
            sub_norm,
            sub_norm_epsilon,
            down,
        } => {
            let down = affine(down, used)?;
            let width = down.input_width();
            let pair = match gate_up {
                GateUpWeights::Separate { gate, up } => {
                    crate::nn::ProjectionPair::separate(affine(gate, used)?, affine(up, used)?)?
                }
                GateUpWeights::Concatenated { projection } => {
                    crate::nn::ProjectionPair::concatenated(
                        affine(projection, used)?,
                        [width, width],
                    )?
                }
            };
            require(
                "feed forward residual",
                pair.input_width() == hidden && down.output_width() == hidden,
                "gated MLP input/output widths must match the residual hidden width",
            )?;
            let sub_norm_param = source_parameter(tensors, sub_norm)?;
            used.insert(sub_norm.clone());
            let sub_norm = RmsNorm::new(sub_norm_param, *sub_norm_epsilon, DataType::Float32)?;
            Ok((
                FeedForwardModule::Gated(Box::new(GatedMlp::with_sub_norm(
                    pair,
                    down,
                    activation,
                    Some(sub_norm),
                )?)),
                width,
            ))
        }
        FeedForwardWeights::Routed(weights) => {
            let router = affine(&weights.router, used)?;
            let gate = ExpertLinear::new(source_parameter(tensors, &weights.gate)?)?;
            let up = ExpertLinear::new(source_parameter(tensors, &weights.up)?)?;
            let down = ExpertLinear::new(source_parameter(tensors, &weights.down)?)?;
            require(
                "expert count",
                weights.experts == gate.experts(),
                "declared expert count differs from actual original bank geometry",
            )?;
            require(
                "routed residual",
                router.input_width() == hidden,
                "router input width must match the actual residual hidden width",
            )?;
            let width = gate.output_width();
            let module = RoutedMlp::new(
                router,
                ExpertGateUp::separate(gate, up)?,
                down,
                activation,
                weights.routing,
            )?;
            for name in [&weights.gate, &weights.up, &weights.down] {
                used.insert(name.clone());
            }
            Ok((FeedForwardModule::Routed(Box::new(module)), width))
        }
        FeedForwardWeights::RoutedSplit {
            router,
            experts,
            routing,
            shared,
        } => {
            let router = affine(router, used)?;
            require(
                "split-expert router",
                router.input_width() == hidden,
                "routing input must match the decoder hidden width",
            )?;
            let mut parameter = |key: &str| {
                let source = source_parameter(tensors, key)?;
                used.insert(key.to_owned());
                Ok::<_, MobiusError>(source)
            };
            let experts = experts
                .iter()
                .map(|expert| {
                    Ok(SplitExpert {
                        gate: parameter(&expert.gate)?,
                        up: parameter(&expert.up)?,
                        down: parameter(&expert.down)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let module = SplitRoutedMlp::new(router, experts, *routing, activation)?;
            let width = module.intermediate_width();
            let module = if let Some(shared) = shared {
                FeedForwardModule::RoutedSplitShared(Box::new(routed_with_shared(
                    tensors,
                    module,
                    hidden,
                    shared,
                    used,
                    &mut affine,
                )?))
            } else {
                FeedForwardModule::RoutedSplit(Box::new(module))
            };
            Ok((module, width))
        }
        FeedForwardWeights::RoutedCustom(weights) => {
            let router = affine(&weights.router, used)?;
            let up_bias = weights
                .up_bias
                .as_deref()
                .map(|n| {
                    used.insert(n.into());
                    source_parameter(tensors, n)
                })
                .transpose()?;
            let up = ExpertLinear::with_bias(source_parameter(tensors, &weights.up)?, up_bias)?;
            used.insert(weights.up.clone());
            let down_bias = weights
                .down_bias
                .as_deref()
                .map(|n| {
                    used.insert(n.into());
                    source_parameter(tensors, n)
                })
                .transpose()?;
            let down =
                ExpertLinear::with_bias(source_parameter(tensors, &weights.down)?, down_bias)?;
            used.insert(weights.down.clone());
            let gate_up = if weights.gate_up_fused {
                ExpertGateUp::concatenated(up, down.input_width())?
            } else if let Some(gate_name) = &weights.gate {
                let gate_bias = weights
                    .gate_bias
                    .as_deref()
                    .map(|n| {
                        used.insert(n.into());
                        source_parameter(tensors, n)
                    })
                    .transpose()?;
                let gate =
                    ExpertLinear::with_bias(source_parameter(tensors, gate_name)?, gate_bias)?;
                used.insert(gate_name.clone());
                ExpertGateUp::separate(gate, up)?
            } else {
                ExpertGateUp::plain(up)
            };
            let selection_bias = weights
                .selection_bias
                .as_deref()
                .map(|n| {
                    used.insert(n.into());
                    source_parameter(tensors, n)
                })
                .transpose()?;
            require(
                "expert count",
                weights.experts == gate_up.experts(),
                "declared expert count differs from actual original bank geometry",
            )?;
            require(
                "routed residual",
                router.input_width() == hidden,
                "router input width must match the actual residual hidden width",
            )?;
            let width = gate_up.intermediate_width();
            let latent_down = weights
                .latent_down
                .as_ref()
                .map(|w| affine(w, used))
                .transpose()?;
            let latent_up = weights
                .latent_up
                .as_ref()
                .map(|w| affine(w, used))
                .transpose()?;
            let routed = RoutedMlp::with_full_options(
                router,
                gate_up,
                down,
                weights.activation,
                weights.routing,
                weights.score,
                selection_bias,
                weights.group_routing,
                weights.weight_placement,
                latent_down,
                latent_up,
            )?;
            if let Some(shared) = &weights.shared {
                let module =
                    routed_with_shared(tensors, routed, hidden, shared, used, &mut affine)?;
                Ok((FeedForwardModule::RoutedShared(Box::new(module)), width))
            } else {
                Ok((FeedForwardModule::Routed(Box::new(routed)), width))
            }
        }
        FeedForwardWeights::XIelu {
            up,
            down,
            alpha_p,
            alpha_n,
            beta,
            eps,
        } => {
            let up = affine(up, used)?;
            let down = affine(down, used)?;
            require(
                "xIELU MLP residual",
                up.input_width() == hidden && down.output_width() == hidden,
                "xIELU MLP input/output must match the residual hidden width",
            )?;
            let mut resolve_scalar = |src: &XIeluScalarSource| -> Result<XIeluScalar> {
                match src {
                    XIeluScalarSource::Tensor(name) => {
                        let p = source_parameter(tensors, name)?;
                        used.insert(name.clone());
                        Ok(XIeluScalar::Parameter(p))
                    }
                    XIeluScalarSource::Scalar(v) => Ok(XIeluScalar::Scalar(*v)),
                }
            };
            let width = up.output_width();
            Ok((
                FeedForwardModule::XIelu(XIeluMlp::new(
                    up,
                    down,
                    resolve_scalar(alpha_p)?,
                    resolve_scalar(alpha_n)?,
                    resolve_scalar(beta)?,
                    resolve_scalar(eps)?,
                    DataType::Float32,
                )?),
                width,
            ))
        }
    }
}
