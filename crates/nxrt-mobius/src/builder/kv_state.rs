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
    // B, Hkv, L, Dk, Dv. Reads of the same immutable version agree on L.
    geometry: Arc<[DimExpr; 5]>,
}

impl GraphBuilder {
    /// Declare a native graph input. The caller supplies history at invocation.
    /// No sequence axis, capacity, storage type or group is required here.
    pub fn kv_state_input(&mut self, name: &str) -> Result<KvState> {
        self.require_kv_symbols(5)?;
        let edge = self.opaque_input(name, kv_cache_type())?;
        let geometry = Arc::new(std::array::from_fn(|_| {
            Dim::Symbolic(self.graph.create_symbol(None)).into()
        }));
        Ok(KvState { edge, geometry })
    }

    fn require_kv_symbols(&self, count: usize) -> Result<()> {
        if self.graph.symbol_constraints.len().saturating_add(count) > INFERENCE_FLOOR as usize {
            return Err(invalid("too many declared symbols for KV geometry"));
        }
        Ok(())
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
        op.builder.require_kv_symbols(1)?;
        let k = rank4(op, key, "KVAppend key")?;
        let v = rank4(op, value, "KVAppend value")?;
        let edge = op.emit_kv("KVAppend", &[&self.edge, key, value], None, None)?;
        Ok(Self {
            edge,
            geometry: Arc::new([
                k.shape[0].clone(),
                k.shape[1].clone(),
                Dim::Symbolic(op.builder.graph.create_symbol(None)).into(),
                k.shape[3].clone(),
                v.shape[3].clone(),
            ]),
        })
    }

    /// Expose chronological FP32 [B, Hkv, L, Dk] and [B, Hkv, L, Dv].
    /// This is a logical read. Tensor fallback can materialize the entire
    /// prefix on paged stores. Prefer `attention` for a standard reader.
    pub fn read(&self, op: &mut OpBuilder<'_>) -> Result<[Value; 2]> {
        let state = op.builder.check(&self.edge)?;
        op.require_kv_node("KVRead")?;
        let outputs = [3, 4].map(|width| {
            let id = op.builder.auto_value();
            let shape = [0, 1, 2, width]
                .map(|i| self.geometry[i].clone())
                .into_iter()
                .collect();
            op.builder
                .facts
                .insert(id, NodeIo::typed(TypeInfo::new(DataType::Float32, shape)));
            id
        });
        let mut node =
            Node::new(NodeId(0), "KVRead", vec![Some(state)], outputs.to_vec()).with_domain(DOMAIN);
        node.version = Some(VERSION as i64);
        node.name = op.next_node_name("KVRead");
        op.builder.graph.insert_node(node);
        Ok(outputs.map(|id| op.builder.handle(id)))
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
        output.shape[3] = self.geometry[4].clone();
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
    fn require_kv_node(&self, name: &str) -> Result<()> {
        if self.builder.graph.num_nodes() >= self.builder.limits.max_nodes {
            return Err(invalid(format!(
                "{DOMAIN}::{name} exceeds node construction limit, reduce graph expansion"
            )));
        }
        Ok(())
    }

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
        self.require_kv_node(name)?;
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
