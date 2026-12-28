//! Functional state edges. Keep the inner handle private so an opaque
//! version can never be passed to an ordinary tensor builder by accident.
use super::*;
use crate::state::rank4;
use nxrt_ir::state::{DOMAIN, KvAttentionOptions, KvScoreMode, VERSION, kv_cache_type};

/// Tensor controls for a single read. A mask alone can be passed as
/// `Some(&mask)`. Neither control changes the stored version.
#[derive(Clone, Copy, Debug, Default)]
pub struct KvAttentionInputs<'a> {
    /// Visibility or additive bias indexed over the complete history.
    pub mask: Option<&'a Value>,
    /// Public INT64 [B] prefix counts. Align each lane's last query to
    /// the last valid key and exclude the suffix even for noncausal reads.
    pub valid_lengths: Option<&'a Value>,
}

impl<'a> From<Option<&'a Value>> for KvAttentionInputs<'a> {
    fn from(mask: Option<&'a Value>) -> Self {
        Self {
            mask,
            valid_lengths: None,
        }
    }
}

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
            &[Some(&self.edge), Some(key), Some(value)],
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
        op.emit_kv("KVRead", &[Some(&self.edge)], outputs, HashMap::new())
    }

    /// Explicitly broadcast Boolean visibility or FP32 bias to [B,Hq,U,L].
    /// Use this to repeat a singleton key across the live history, e.g.
    /// [U,1] gates each query. Pass complete key rows directly to attention.
    /// Keep the result private to this query and version so a compatible
    /// reader can borrow the source. Tensor fallback may materialize the grid.
    pub fn broadcast_mask(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        mask: &Value,
    ) -> Result<Value> {
        use nxrt_ir::Attribute::Int;
        let q = rank4(op, query, "KVAttention query")?;
        let axes = op.kv_mask_axes(mask)?;
        // Expand can enlarge a singleton *target* too. Reject known
        // mismatches now and leave symbolic extents to the live binding.
        for (source, target) in axes[..3].iter().zip(&q.shape) {
            if let (Some(n), Some(m)) = (source.as_const(), target.as_const())
                && n != 1
                && n != m
            {
                return Err(invalid(format!(
                    "KVAttention mask {axes:?} cannot broadcast to query axes {:?}, use singleton or matching batch, head and query dimensions",
                    &q.shape[..3]
                )));
            }
        }
        let [key, _] = self.read(op)?;
        let query_axes = op.onnx("Shape", &[query.into()], &[("end", Int(3))])?;
        let length = op.onnx(
            "Shape",
            &[(&key).into()],
            &[("start", Int(2)), ("end", Int(3))],
        )?;
        let target = op.onnx(
            "Concat",
            &[(&query_axes).into(), (&length).into()],
            &[("axis", Int(0))],
        )?;
        op.onnx("Expand", &[mask.into(), (&target).into()], &[])
    }

    /// Read exactly this version with optional visibility, bias and lengths.
    pub fn attention<'a>(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        inputs: impl Into<KvAttentionInputs<'a>>,
    ) -> Result<Value> {
        self.attention_with_options(op, query, KvAttentionOptions::default(), inputs)
    }

    /// Compare positions relative to the valid end of this version per lane.
    /// Scalars apply to the whole score grid. Align other masks from the
    /// right against [B,Hq,U,L] and supply the exact key length L.
    /// A Boolean mask intersects the interval. FP32 bias is added after softcap.
    pub fn attention_with_options<'a>(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        options: KvAttentionOptions,
        inputs: impl Into<KvAttentionInputs<'a>>,
    ) -> Result<Value> {
        let (inputs, output) = self.attention_io(op, query, inputs.into())?;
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
    pub fn attention_with_scores<'a>(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        options: KvAttentionOptions,
        inputs: impl Into<KvAttentionInputs<'a>>,
        mode: KvScoreMode,
    ) -> Result<[Value; 2]> {
        let (inputs, output) = self.attention_io(op, query, inputs.into())?;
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
        inputs: KvAttentionInputs<'a>,
    ) -> Result<([Option<&'a Value>; 4], TypeInfo)> {
        let mut output = rank4(op, query, "KVAttention query")?;
        output.shape[3] = self.geometry[4].clone();
        if let Some(mask) = inputs.mask {
            op.kv_mask_axes(mask)?;
        }
        if let Some(lengths) = inputs.valid_lengths {
            let id = op.builder.check(lengths)?;
            let Some(ty) = op.type_info(lengths)?.filter(|ty| {
                op.builder.graph.value(id).is_graph_input()
                    && ty.dtype == DataType::Int64
                    && ty.rank() == 1
            }) else {
                return Err(invalid(
                    "KVAttention nonpad_kv_seqlen requires an INT64 [batch] graph input, one valid prefix length per lane",
                ));
            };
            if let (Some(n), Some(batch)) = (ty.shape[0].as_const(), output.shape[0].as_const())
                && n != batch
            {
                return Err(invalid(format!(
                    "KVAttention nonpad_kv_seqlen has {n} entries for batch {batch}, supply one valid prefix length per lane"
                )));
            }
        }
        Ok((
            [
                Some(query),
                Some(&self.edge),
                inputs.mask,
                inputs.valid_lengths,
            ],
            output,
        ))
    }
}

impl OpBuilder<'_> {
    fn kv_mask_axes(&self, mask: &Value) -> Result<[DimExpr; 4]> {
        self.type_info(mask)?
            .filter(|ty| matches!(ty.dtype, DataType::Bool | DataType::Float32))
            .and_then(|ty| nxrt_ir::state::kv_mask_axes(&ty.shape, Dim::Static(1).into()))
            .ok_or_else(|| invalid(
                "KVAttention mask requires a Boolean or FP32 scalar or tensor with one to four axes. Use [Q,L] for query rows, [B,1,1,L] for batch padding or broadcast_mask to repeat one column",
            ))
    }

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
        inputs: &[Option<&Value>],
        outputs: [Option<TypeInfo>; N],
        attrs: HashMap<String, Attribute>,
    ) -> Result<[Value; N]> {
        let mut inputs = inputs
            .iter()
            .map(|v| v.map(|x| self.builder.check(x)).transpose())
            .collect::<Result<Vec<_>>>()?;
        while inputs.last() == Some(&None) {
            inputs.pop();
        }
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
