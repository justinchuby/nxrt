use super::*;

pub(super) fn encode_mock_context(ctx: &MockContext) -> Vec<u8> {
    let b = unsafe { &*ctx.backend_ptr };
    let mut out = Vec::new();
    out.extend_from_slice(MOCK_BIN_MAGIC);
    out.extend_from_slice(&b.policy.backend_id.to_le_bytes());
    out.extend_from_slice(&(ctx.context_tensors.len() as u32).to_le_bytes());
    let mut ct_names: Vec<&String> = ctx.context_tensors.keys().collect();
    ct_names.sort();
    for name in ct_names {
        let rec = &ctx.context_tensors[name];
        encode_tensor_record(&mut out, rec);
    }
    out.extend_from_slice(&(ctx.graphs.len() as u32).to_le_bytes());
    let mut g_names: Vec<&String> = ctx.graphs.keys().collect();
    g_names.sort();
    for name in g_names {
        let g = unsafe { &*ctx.graphs[name] };
        encode_str(&mut out, &g.name);
        out.extend_from_slice(&(g.tensors.len() as u32).to_le_bytes());
        let mut tnames: Vec<&String> = g.tensors.keys().collect();
        tnames.sort();
        for tn in tnames {
            encode_tensor_record(&mut out, &g.tensors[tn]);
        }
        out.extend_from_slice(&(g.ops.len() as u32).to_le_bytes());
        for op in &g.ops {
            encode_str(&mut out, &op.op_type);
            out.push(u8::from(op.transpose_in0));
            out.push(u8::from(op.transpose_in1));
            out.extend_from_slice(&op.axis.to_le_bytes());
            out.extend_from_slice(&op.softmax_beta.to_le_bytes());
            out.extend_from_slice(&(op.index_parameter.len() as u32).to_le_bytes());
            for axis in &op.index_parameter {
                out.extend_from_slice(&axis.to_le_bytes());
            }
            out.extend_from_slice(&(op.tile_multiples.len() as u32).to_le_bytes());
            for multiple in &op.tile_multiples {
                out.extend_from_slice(&multiple.to_le_bytes());
            }
            out.extend_from_slice(&(op.slice_ranges.len() as u32).to_le_bytes());
            for range in &op.slice_ranges {
                out.extend_from_slice(&range.to_le_bytes());
            }
            out.extend_from_slice(&(op.pad_amount.len() as u32).to_le_bytes());
            for amount in &op.pad_amount {
                out.extend_from_slice(&amount.to_le_bytes());
            }
            out.extend_from_slice(&op.pad_scheme.unwrap_or(u32::MAX).to_le_bytes());
            out.extend_from_slice(&op.pad_value.to_le_bytes());
            out.extend_from_slice(&(op.input_names.len() as u32).to_le_bytes());
            for s in &op.input_names {
                encode_str(&mut out, s);
            }
            out.extend_from_slice(&(op.output_names.len() as u32).to_le_bytes());
            for s in &op.output_names {
                encode_str(&mut out, s);
            }
        }
    }
    out
}

pub(super) fn encode_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

pub(super) fn encode_tensor_record(out: &mut Vec<u8>, rec: &MockTensorRecord) {
    out.extend_from_slice(&rec.id.to_le_bytes());
    encode_str(out, &rec.name);
    out.extend_from_slice(&rec.tensor_type.to_le_bytes());
    out.extend_from_slice(&rec.data_type.to_le_bytes());
    out.extend_from_slice(&(rec.dims.len() as u32).to_le_bytes());
    for &d in &rec.dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&rec.quant_encoding.to_le_bytes());
    match rec.scale_offset {
        Some((s, o)) => {
            out.push(1);
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&o.to_le_bytes());
        }
        None => out.push(0),
    }
    out.extend_from_slice(&(rec.block_size.len() as u32).to_le_bytes());
    for &b in &rec.block_size {
        out.extend_from_slice(&b.to_le_bytes());
    }
    out.extend_from_slice(&(rec.block_scale_offsets.len() as u32).to_le_bytes());
    for &(s, o) in &rec.block_scale_offsets {
        out.extend_from_slice(&s.to_le_bytes());
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&(rec.static_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&rec.static_bytes);
}

pub(super) struct Cursor<'a> {
    pub(super) buf: &'a [u8],
    pub(super) pos: usize,
}

impl<'a> Cursor<'a> {
    pub(super) fn read_u8(&mut self) -> Option<u8> {
        let v = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(v)
    }
    pub(super) fn read_u32(&mut self) -> Option<u32> {
        let sl = self.buf.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(u32::from_le_bytes(sl.try_into().ok()?))
    }
    pub(super) fn read_i32(&mut self) -> Option<i32> {
        Some(self.read_u32()? as i32)
    }
    pub(super) fn read_f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.read_u32()?))
    }
    pub(super) fn read_bytes(&mut self, n: usize) -> Option<Vec<u8>> {
        let sl = self.buf.get(self.pos..self.pos + n)?;
        self.pos += n;
        Some(sl.to_vec())
    }
    pub(super) fn read_str(&mut self) -> Option<String> {
        let n = self.read_u32()? as usize;
        String::from_utf8(self.read_bytes(n)?).ok()
    }
}

pub(super) fn decode_tensor_record(c: &mut Cursor<'_>) -> Option<MockTensorRecord> {
    let id = c.read_u32()?;
    let name = c.read_str()?;
    let tensor_type = c.read_u32()?;
    let data_type = c.read_u32()?;
    let rank = c.read_u32()? as usize;
    let mut dims = Vec::with_capacity(rank);
    for _ in 0..rank {
        dims.push(c.read_u32()?);
    }
    let quant_encoding = c.read_u32()?;
    let scale_offset = if c.read_u8()? != 0 {
        Some((c.read_f32()?, c.read_i32()?))
    } else {
        None
    };
    let bs_len = c.read_u32()? as usize;
    let mut block_size = Vec::with_capacity(bs_len);
    for _ in 0..bs_len {
        block_size.push(c.read_u32()?);
    }
    let bso_len = c.read_u32()? as usize;
    let mut block_scale_offsets = Vec::with_capacity(bso_len);
    for _ in 0..bso_len {
        block_scale_offsets.push((c.read_f32()?, c.read_i32()?));
    }
    let sb_len = c.read_u32()? as usize;
    let static_bytes = c.read_bytes(sb_len)?;
    Some(MockTensorRecord {
        id,
        name,
        tensor_type,
        data_type,
        dims,
        quant_encoding,
        scale_offset,
        block_size,
        block_scale_offsets,
        static_bytes,
    })
}

pub(super) type DecodedMockGraph = (String, HashMap<String, MockTensorRecord>, Vec<MockOpRecord>);

pub(super) type DecodedMockBinary = (
    u32,
    HashMap<String, MockTensorRecord>,
    Vec<DecodedMockGraph>,
);

pub(super) fn decode_mock_binary(bytes: &[u8]) -> Option<DecodedMockBinary> {
    if bytes.len() < 8 || &bytes[..8] != MOCK_BIN_MAGIC {
        return None;
    }
    let mut c = Cursor { buf: bytes, pos: 8 };
    let backend_id = c.read_u32()?;
    let num_ct = c.read_u32()? as usize;
    let mut ctx_tensors = HashMap::new();
    for _ in 0..num_ct {
        let rec = decode_tensor_record(&mut c)?;
        ctx_tensors.insert(rec.name.clone(), rec);
    }
    let num_g = c.read_u32()? as usize;
    let mut graphs = Vec::with_capacity(num_g);
    for _ in 0..num_g {
        let gname = c.read_str()?;
        let num_t = c.read_u32()? as usize;
        let mut tensors = HashMap::new();
        for _ in 0..num_t {
            let rec = decode_tensor_record(&mut c)?;
            tensors.insert(rec.name.clone(), rec);
        }
        let num_ops = c.read_u32()? as usize;
        let mut ops = Vec::with_capacity(num_ops);
        for _ in 0..num_ops {
            let op_type = c.read_str()?;
            let transpose_in0 = c.read_u8()? != 0;
            let transpose_in1 = c.read_u8()? != 0;
            let axis = c.read_u32()?;
            let softmax_beta = c.read_f32()?;
            let num_axes = c.read_u32()?;
            let index_parameter = (0..num_axes)
                .map(|_| c.read_u32())
                .collect::<Option<Vec<_>>>()?;
            let num_multiples = c.read_u32()?;
            let tile_multiples = (0..num_multiples)
                .map(|_| c.read_u32())
                .collect::<Option<Vec<_>>>()?;
            let num_ranges = c.read_u32()?;
            let slice_ranges = (0..num_ranges)
                .map(|_| c.read_i32())
                .collect::<Option<Vec<_>>>()?;
            let num_pads = c.read_u32()?;
            let pad_amount = (0..num_pads)
                .map(|_| c.read_u32())
                .collect::<Option<Vec<_>>>()?;
            let scheme = c.read_u32()?;
            let pad_scheme = (scheme != u32::MAX).then_some(scheme);
            let pad_value = c.read_f32()?;
            let ni = c.read_u32()? as usize;
            let mut input_names = Vec::with_capacity(ni);
            for _ in 0..ni {
                input_names.push(c.read_str()?);
            }
            let no = c.read_u32()? as usize;
            let mut output_names = Vec::with_capacity(no);
            for _ in 0..no {
                output_names.push(c.read_str()?);
            }
            ops.push(MockOpRecord {
                op_type,
                transpose_in0,
                transpose_in1,
                axis,
                softmax_beta,
                index_parameter,
                tile_multiples,
                slice_ranges,
                pad_amount,
                pad_scheme,
                pad_value,
                input_names,
                output_names,
            });
        }
        graphs.push((gname, tensors, ops));
    }
    Some((backend_id, ctx_tensors, graphs))
}
