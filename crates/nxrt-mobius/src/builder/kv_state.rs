//! Functional state edges. Keep the inner handle private so an opaque
//! version can never be passed to an ordinary tensor builder by accident.
use super::*;
use crate::state::rank4;
use nxrt_ir::state::{DOMAIN, KvAttentionOptions, KvScoreMode, VERSION, kv_cache_type};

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
        let [edge] = op.emit_kv(
            "KVAppend",
            &[&self.edge, key, value],
            [None],
            HashMap::new(),
        )?;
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
        let outputs = [3, 4].map(|width| {
            let shape = [0, 1, 2, width]
                .map(|i| self.geometry[i].clone())
                .into_iter()
                .collect();
            Some(TypeInfo::new(DataType::Float32, shape))
        });
        op.emit_kv("KVRead", &[&self.edge], outputs, HashMap::new())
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
    /// Scalars apply to the whole score grid. Align other masks from the
    /// right against [B,Hq,U,L] and supply the exact key length L.
    /// A Boolean mask intersects the interval. FP32 bias is added after softcap.
    pub fn attention_with_options(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        options: KvAttentionOptions,
        mask: Option<&Value>,
    ) -> Result<Value> {
        let (inputs, output) = self.attention_io(op, query, mask)?;
        let [y] = op.emit_kv(
            "KVAttention",
            &inputs,
            [Some(output)],
            options.attributes().map_err(invalid)?,
        )?;
        Ok(y)
    }

    /// Also return [B,Hq,U,L] at one ONNX score stage. Only request this
    /// when the graph consumes the matrix. It may force tensor execution.
    pub fn attention_with_scores(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        options: KvAttentionOptions,
        mask: Option<&Value>,
        mode: KvScoreMode,
    ) -> Result<[Value; 2]> {
        let (inputs, output) = self.attention_io(op, query, mask)?;
        let mut scores = output.clone();
        scores.shape[3] = self.geometry[2].clone();
        let mut attrs = options.attributes().map_err(invalid)?;
        attrs.insert("qk_matmul_output_mode".into(), Attribute::Int(mode as i64));
        op.emit_kv("KVAttention", &inputs, [Some(output), Some(scores)], attrs)
    }

    fn attention_io<'a>(
        &'a self,
        op: &mut OpBuilder<'_>,
        query: &'a Value,
        mask: Option<&'a Value>,
    ) -> Result<(Vec<&'a Value>, TypeInfo)> {
        let mut output = rank4(op, query, "KVAttention query")?;
        output.shape[3] = self.geometry[4].clone();
        let mut inputs = vec![query, &self.edge];
        if let Some(mask) = mask {
            if !op.type_info(mask)?.is_some_and(|ty| {
                ty.rank() <= 4 && matches!(ty.dtype, DataType::Bool | DataType::Float32)
            }) {
                return Err(invalid(
                    "KVAttention mask requires a Boolean or FP32 scalar or tensor with one to four axes ending in key length. Use [Q,L] for query rows or [B,1,1,L] for batch padding",
                ));
            }
            inputs.push(mask);
        }
        Ok((inputs, output))
    }
}

impl OpBuilder<'_> {
    pub(crate) fn axis_extent(&mut self, tensor: &Value, axis: i64) -> Result<Value> {
        let shape = self.onnx(
            "Shape",
            &[tensor.into()],
            &[
                ("start", nxrt_ir::Attribute::Int(axis)),
                ("end", nxrt_ir::Attribute::Int(axis + 1)),
            ],
        )?;
        self.onnx("Squeeze", &[(&shape).into(), Input::Ints(&[0])], &[])
    }

    /// Project [B,L] key validity to [B,1,1,L] once for all readers.
    /// Nonzero integers mean visible. Each reader keeps its own window.
    pub fn kv_padding(&mut self, input: &Value) -> Result<Value> {
        let Some(ty) = self.type_info(input)? else {
            return Err(invalid(
                "KV padding needs known rank and type, supply Boolean or INT32/INT64 [batch,keys]",
            ));
        };
        if ty.rank() != 2 || !matches!(ty.dtype, DataType::Bool | DataType::Int32 | DataType::Int64)
        {
            return Err(invalid(format!(
                "KV padding requires Boolean or INT32/INT64 [batch,keys], got {:?} rank {}",
                ty.dtype,
                ty.rank()
            )));
        }
        let visible = if ty.dtype == DataType::Bool {
            input.clone()
        } else {
            self.cast(input, DataType::Bool)?
        };
        self.onnx("Unsqueeze", &[(&visible).into(), Input::Ints(&[1, 2])], &[])
    }

    fn require_kv_node(&self, name: &str) -> Result<()> {
        if self.builder.graph.num_nodes() >= self.builder.limits.max_nodes {
            return Err(invalid(format!(
                "{DOMAIN}::{name} exceeds node construction limit, reduce graph expansion"
            )));
        }
        Ok(())
    }

    fn emit_kv<const N: usize>(
        &mut self,
        name: &str,
        inputs: &[&Value],
        outputs: [Option<TypeInfo>; N],
        attrs: HashMap<String, Attribute>,
    ) -> Result<[Value; N]> {
        let inputs = inputs
            .iter()
            .map(|v| self.builder.check(v).map(Some))
            .collect::<Result<Vec<_>>>()?;
        self.require_kv_node(name)?;
        let ids = outputs.map(|tensor| {
            let id = self.builder.auto_value();
            if let Some(ty) = tensor {
                self.builder.facts.insert(id, NodeIo::typed(ty));
            } else {
                self.builder
                    .graph
                    .value_mut(id)
                    .set_declared_type(Some(kv_cache_type()));
            }
            id
        });
        let mut node = Node::new(NodeId(0), name, inputs, ids.to_vec()).with_domain(DOMAIN);
        node.attributes = attrs;
        node.version = Some(VERSION as i64);
        node.name = self.next_node_name(name);
        self.builder.graph.insert_node(node);
        Ok(ids.map(|id| self.builder.handle(id)))
    }
}
