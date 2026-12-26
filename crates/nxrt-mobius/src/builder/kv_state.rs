//! Functional state edges. Keep the inner handle private so an opaque
//! version can never be passed to an ordinary tensor builder by accident.
use super::*;
use crate::state::rank4;
use nxrt_ir::state::{DOMAIN, KvAttentionOptions, VERSION, kv_cache_type};

/// A graph-local immutable KVCache version. Cloning the handle names the
/// same SSA edge. Only an append defines a successor.
#[derive(Clone, Debug)]
pub struct KvState {
    edge: Value,
    value_width: DimExpr,
}

impl GraphBuilder {
    /// Declare a native graph input. The caller supplies history at invocation.
    /// No sequence axis, capacity, storage type or group is required here.
    pub fn kv_state_input(&mut self, name: &str) -> Result<KvState> {
        if self.graph.symbol_constraints.len() >= INFERENCE_FLOOR as usize {
            return Err(invalid("too many declared symbols for KV value width"));
        }
        let edge = self.opaque_input(name, kv_cache_type())?;
        // A read of the original version may have no local V producer.
        let value_width = Dim::Symbolic(self.graph.create_symbol(None)).into();
        Ok(KvState { edge, value_width })
    }

    /// Expose a successor directly. No implicit binding back to its parent.
    pub fn kv_state_output(&mut self, name: &str, state: &KvState) -> Result<()> {
        self.require_state_output(&state.edge)?;
        self.output(name, &state.edge)
    }
}

impl KvState {
    /// Append rank-four FP32 K and V rows. Both this version and the returned
    /// one can be read, branched or retained as outputs.
    pub fn append(&self, op: &mut OpBuilder<'_>, key: &Value, value: &Value) -> Result<Self> {
        rank4(op, key, "KVAppend key")?;
        let v = rank4(op, value, "KVAppend value")?;
        let edge = op.emit_kv("KVAppend", &[&self.edge, key, value], None, None)?;
        Ok(Self {
            edge,
            value_width: v.shape[3].clone(),
        })
    }

    /// Read exactly this version. An optional input restricts keys or adds a score bias.
    pub fn attention(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        mask: Option<&Value>,
    ) -> Result<Value> {
        self.attention_with_options(op, query, KvAttentionOptions::default(), mask)
    }

    /// Compare logical positions relative to the end of this version.
    /// A Boolean mask intersects the interval. FP32 bias is added after softcap.
    pub fn attention_with_options(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        options: KvAttentionOptions,
        mask: Option<&Value>,
    ) -> Result<Value> {
        let mut output = rank4(op, query, "KVAttention query")?;
        output.shape[3] = self.value_width.clone();
        let mut inputs = vec![query, &self.edge];
        if let Some(mask) = mask {
            let id = op.builder.check(mask)?;
            if !op.builder.graph.value(id).is_graph_input()
                || !op.type_info(mask)?.is_some_and(|ty| {
                    matches!(ty.dtype, DataType::Bool | DataType::Float32) && ty.rank() == 4
                })
            {
                return Err(invalid(
                    "KVAttention mask requires a rank-four Boolean or FP32 graph input",
                ));
            }
            inputs.push(mask);
        }
        op.emit_kv("KVAttention", &inputs, Some(output), Some(options))
    }
}

impl OpBuilder<'_> {
    fn emit_kv(
        &mut self,
        name: &str,
        inputs: &[&Value],
        tensor: Option<TypeInfo>,
        options: Option<KvAttentionOptions>,
    ) -> Result<Value> {
        let inputs = inputs
            .iter()
            .map(|v| self.builder.check(v).map(Some))
            .collect::<Result<Vec<_>>>()?;
        if self.builder.graph.num_nodes() >= self.builder.limits.max_nodes {
            return Err(invalid(format!(
                "{DOMAIN}::{name} exceeds node construction limit, reduce graph expansion"
            )));
        }
        let attrs = options
            .map(KvAttentionOptions::attributes)
            .transpose()
            .map_err(invalid)?;
        let id = self.builder.auto_value();
        let mut node = Node::new(NodeId(0), name, inputs, vec![id]).with_domain(DOMAIN);
        node.attributes = attrs.unwrap_or_default();
        if let Some(ty) = tensor {
            self.builder.facts.insert(id, NodeIo::typed(ty));
        } else {
            self.builder
                .graph
                .value_mut(id)
                .set_declared_type(Some(kv_cache_type()));
        }
        node.version = Some(VERSION as i64);
        node.name = self.next_node_name(name);
        self.builder.graph.insert_node(node);
        Ok(self.builder.handle(id))
    }
}
