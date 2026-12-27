use nxrt_ir::Attribute;

use crate::{
    MobiusError, Result,
    builder::{Input, OpBuilder, Operator, Value},
};

/// Resolved layout of the query, key, and value operands of [`sdpa`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdpaLayout {
    /// `[batch, sequence, heads * width]`; K and V share the KV head count.
    Packed { query_heads: i64, kv_heads: i64 },
    /// `[batch, heads, sequence, width]`; head counts come from the tensors.
    ExplicitHeads,
}

/// A finite positive scale for the ONNX Float32 `scale` attribute.
#[derive(Clone, Copy, Debug)]
pub struct SdpaScale(f32);

impl SdpaScale {
    /// Resolve a scale in the attribute's precision. Leave the option unset to
    /// use the operator's default, or handle signed and zero scales separately.
    pub fn new(scale: f32) -> Result<Self> {
        if scale > 0.0 && scale.is_finite() {
            Ok(Self(scale))
        } else {
            Err(MobiusError::InvalidArgument(format!(
                "stateless Attention scale {scale} must be finite and positive; omit it for the default or lower source scaling separately"
            )))
        }
    }
}

/// Options for one-output standard ONNX Attention without cache inputs.
pub struct SdpaOptions<'a, V> {
    pub layout: SdpaLayout,
    /// An already resolved boolean visibility mask or additive score bias.
    pub mask: Option<&'a V>,
    /// `None` keeps ONNX's default inverse square root of the query head width.
    pub scale: Option<SdpaScale>,
    /// `Some(true)` uses ONNX's right-aligned causal mask; `None` omits the
    /// attribute (non-causal). For a different alignment, supply an explicit mask.
    pub right_aligned_causal: Option<bool>,
}

/// Emit a standard Attention node into the single graph owning the operands.
pub trait SdpaOps {
    type Value;

    fn emit_sdpa(
        &mut self,
        operator: Operator<'_>,
        inputs: &[&Self::Value],
        attributes: &[(&str, Attribute)],
    ) -> Result<Self::Value>;
}

/// Emit one opset-29 Attention output for already bound Q, K, and V.
///
/// The caller resolves source semantics and checks that the operands match
/// the chosen layout. This operation does not broadcast batches, reshape
/// tensors, transform a source scale, or bind KV state.
pub fn sdpa<G: SdpaOps>(
    graph: &mut G,
    query: &G::Value,
    key: &G::Value,
    value: &G::Value,
    options: SdpaOptions<'_, G::Value>,
) -> Result<G::Value> {
    sdpa_with_window(graph, query, key, value, options, None)
}

/// Inclusive left and right distances use the standard Attention attributes.
/// Omit both bounds for unrestricted attention.
pub fn sdpa_with_window<G: SdpaOps>(
    graph: &mut G,
    query: &G::Value,
    key: &G::Value,
    value: &G::Value,
    options: SdpaOptions<'_, G::Value>,
    window: Option<[usize; 2]>,
) -> Result<G::Value> {
    let mut attributes = Vec::new();
    if let Some(bounds) = window {
        for (key, n) in ["left_window_size", "right_window_size"]
            .into_iter()
            .zip(bounds)
        {
            let n = i64::try_from(n)
                .map_err(|_| MobiusError::InvalidArgument(format!("{key} exceeds Int64")))?;
            attributes.push((key, Attribute::Int(n)));
        }
    }

    if let Some(is_causal) = options.right_aligned_causal {
        attributes.push(("is_causal", Attribute::Int(i64::from(is_causal))));
    }
    if let SdpaLayout::Packed {
        query_heads,
        kv_heads,
    } = options.layout
    {
        if query_heads <= 0 || kv_heads <= 0 || query_heads % kv_heads != 0 {
            return Err(MobiusError::InvalidArgument(format!(
                "stateless Attention query head count {query_heads} must be a positive multiple of a positive KV head count (got {kv_heads}); declare the packed tensor head counts"
            )));
        }
        attributes.extend([
            ("q_num_heads", Attribute::Int(query_heads)),
            ("kv_num_heads", Attribute::Int(kv_heads)),
        ]);
    }
    if let Some(SdpaScale(scale)) = options.scale {
        attributes.push(("scale", Attribute::Float(scale)));
    }
    let mut inputs = vec![query, key, value];
    inputs.extend(options.mask);
    graph.emit_sdpa(Operator::onnx("Attention"), &inputs, &attributes)
}

impl SdpaOps for OpBuilder<'_> {
    type Value = Value;

    fn emit_sdpa(
        &mut self,
        operator: Operator<'_>,
        inputs: &[&Value],
        attributes: &[(&str, Attribute)],
    ) -> Result<Value> {
        let inputs: Vec<_> = inputs.iter().copied().map(Input::Value).collect();
        self.op(operator, &inputs, attributes)
    }
}
