use super::*;

impl Kernel for StatefulCompressedSparseAttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        validate_frozen_v1_runtime_arity(inputs, outputs)?;
        for (index, name) in FROZEN_V1_REQUIRED_INPUT_NAMES.iter().enumerate() {
            if inputs[index].is_absent() {
                return Err(error(format!(
                    "required frozen-v1 input {index} ('{name}') is absent"
                )));
            }
        }
        if self.compression_ratio == 4 {
            return self.execute_ratio4(inputs, outputs);
        }
        self.execute_ratio128(inputs, outputs)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl StatefulCompressedSparseAttentionKernel {
    pub(super) fn execute_ratio4(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<()> {
        const RATIO: usize = 4;
        const CARRY_SLOTS: usize = 8;

        if self.cache_format != CacheFormat::Fp8E4m3Block64 {
            return Err(unsupported(
                "ratio-4 attention records require hybrid FP8/BF16 cache_format='fp8_e4m3_block64'; the index-key stream is independently fixed to FP4 E2M1 block-32",
            ));
        }
        if inputs.len() < 19 || inputs[11..19].iter().any(TensorView::is_absent) {
            return Err(error(
                "ratio-4 requires all eight optional index inputs (11..=18)",
            ));
        }
        if outputs.len() < 5 {
            return Err(error(
                "ratio-4 requires present_index_key and present_index_carry outputs",
            ));
        }
        for (name, input) in [
            ("query", &inputs[0]),
            ("current_kv", &inputs[1]),
            ("compressor_kv", &inputs[2]),
            ("compressor_gate", &inputs[3]),
            ("compressor_ape", &inputs[4]),
            ("compressor_norm", &inputs[5]),
            ("past_compression_carry", &inputs[7]),
            ("head_sink", &inputs[10]),
            ("index_query", &inputs[11]),
            ("index_weight", &inputs[12]),
            ("index_compressor_kv", &inputs[13]),
            ("index_compressor_gate", &inputs[14]),
            ("index_compressor_ape", &inputs[15]),
            ("index_compressor_norm", &inputs[16]),
            ("past_index_carry", &inputs[18]),
        ] {
            require_dtype(name, input.dtype, DataType::Float32)?;
        }
        require_dtype("past_compressed_kv", inputs[6].dtype, DataType::Uint8)?;
        require_dtype("past_index_key", inputs[17].dtype, DataType::Uint8)?;
        require_dtype("seqlens_k", inputs[8].dtype, DataType::Int32)?;
        require_dtype("total_sequence_length", inputs[9].dtype, DataType::Int64)?;
        require_dtype("Y", outputs[0].dtype, DataType::Float32)?;
        require_dtype("present_compressed_kv", outputs[1].dtype, DataType::Uint8)?;
        require_dtype(
            "present_compression_carry",
            outputs[2].dtype,
            DataType::Float32,
        )?;
        require_dtype("present_index_key", outputs[3].dtype, DataType::Uint8)?;
        require_dtype("present_index_carry", outputs[4].dtype, DataType::Float32)?;
        if outputs.len() == 6 {
            require_dtype("selected_indices", outputs[5].dtype, DataType::Int32)?;
        }

        let query_shape = shape4("query", inputs[0].shape)?;
        let [batch, sequence, heads, dim] = query_shape;
        if dim != 512 || self.qk_rope_head_dim != 64 {
            return Err(unsupported(format!(
                "ratio-4 stateful compression is frozen to D=512 and RD=64, got D={dim}, RD={}",
                self.qk_rope_head_dim
            )));
        }
        if self.index_head_dim != 128 {
            return Err(unsupported(format!(
                "ratio-4 index compression is frozen to ID=128, got {}",
                self.index_head_dim
            )));
        }
        if heads != self.num_heads || dim != self.head_dim || sequence == 0 {
            return Err(error(format!(
                "query must be non-empty and end in [num_heads={}, head_dim={}], got {:?}",
                self.num_heads, self.head_dim, inputs[0].shape
            )));
        }
        let current_kv_shape = shape3("current_kv", inputs[1].shape)?;
        let compressor_width = dim
            .checked_mul(2)
            .ok_or_else(|| error("ratio-4 compressor width overflow"))?;
        let index_compressor_width = self
            .index_head_dim
            .checked_mul(2)
            .ok_or_else(|| error("ratio-4 index compressor width overflow"))?;
        if current_kv_shape[0] != batch || current_kv_shape[2] != dim {
            return Err(error(format!(
                "current_kv must have shape [B,K,D] with B={batch}, D={dim}, got {:?}",
                inputs[1].shape
            )));
        }
        for (name, input, expected) in [
            (
                "compressor_kv",
                &inputs[2],
                [batch, sequence, compressor_width],
            ),
            (
                "compressor_gate",
                &inputs[3],
                [batch, sequence, compressor_width],
            ),
            (
                "index_compressor_kv",
                &inputs[13],
                [batch, sequence, index_compressor_width],
            ),
            (
                "index_compressor_gate",
                &inputs[14],
                [batch, sequence, index_compressor_width],
            ),
        ] {
            if shape3(name, input.shape)? != expected {
                return Err(error(format!(
                    "{name} must have shape {expected:?}, got {:?}",
                    input.shape
                )));
            }
        }
        if inputs[4].shape != [RATIO, compressor_width]
            || inputs[5].shape != [dim]
            || inputs[7].shape != [batch, CARRY_SLOTS, 2, compressor_width]
            || inputs[11].shape != [batch, sequence, self.index_num_heads, self.index_head_dim]
            || inputs[12].shape != [batch, sequence, self.index_num_heads]
            || inputs[15].shape != [RATIO, index_compressor_width]
            || inputs[16].shape != [self.index_head_dim]
            || inputs[18].shape != [batch, CARRY_SLOTS, 2, index_compressor_width]
        {
            return Err(error(format!(
                "ratio-4 compressor/index tensor shape mismatch: ape={:?}, norm={:?}, carry={:?}, index_query={:?}, index_weight={:?}, index_ape={:?}, index_norm={:?}, index_carry={:?}",
                inputs[4].shape,
                inputs[5].shape,
                inputs[7].shape,
                inputs[11].shape,
                inputs[12].shape,
                inputs[15].shape,
                inputs[16].shape,
                inputs[18].shape
            )));
        }
        if inputs[8].shape != [batch] || !inputs[9].shape.is_empty() {
            return Err(error(format!(
                "seqlens_k must be [{batch}] and total_sequence_length scalar, got {:?} and {:?}",
                inputs[8].shape, inputs[9].shape
            )));
        }
        if inputs[10].shape != [heads] {
            return Err(error(format!(
                "head_sink must have shape [{heads}], got {:?}",
                inputs[10].shape
            )));
        }

        let seqlens = to_dense_i64(&inputs[8])?;
        let total_values = to_dense_i64(&inputs[9])?;
        let total_i64 = *total_values
            .first()
            .filter(|_| total_values.len() == 1)
            .ok_or_else(|| error("total_sequence_length must contain exactly one value"))?;
        let total = checked_position(total_i64, "total_sequence_length")?;
        for (b, &seqlen) in seqlens.iter().enumerate() {
            let row_total = seqlen
                .checked_add(1)
                .ok_or_else(|| error(format!("seqlens_k[{b}] + 1 overflows")))?;
            if checked_position(row_total, &format!("seqlens_k[{b}] + 1"))? != total {
                return Err(error(format!(
                    "v1 requires total_sequence_length == seqlens_k[b] + 1; row {b} gives {row_total}, total is {total}"
                )));
            }
        }
        let start = total.checked_sub(sequence).ok_or_else(|| {
            error("total_sequence_length is shorter than the current query sequence")
        })?;
        let current_kv_len = current_kv_shape[1];
        let current_kv_base = total
            .checked_sub(current_kv_len)
            .ok_or_else(|| error("current_kv length exceeds total_sequence_length"))?;
        let earliest_needed = start
            .checked_add(1)
            .ok_or_else(|| error("earliest query position overflow"))?
            .saturating_sub(128);
        if current_kv_base > earliest_needed {
            return Err(error(format!(
                "current_kv starts at {current_kv_base}, but the earliest query needs dense-window position {earliest_needed}"
            )));
        }

        let past_records = start / RATIO;
        let next_records = total / RATIO;
        let emitted_per_batch = next_records
            .checked_sub(past_records)
            .ok_or_else(|| error("ratio-4 compressed record count underflow"))?;
        let stored_width = self.cache_format.stored_width(dim, self.qk_rope_head_dim)?;
        let index_stored_width =
            CacheFormat::Fp4E2m1Block32.stored_width(self.index_head_dim, 0)?;
        if shape3("past_compressed_kv", inputs[6].shape)? != [batch, past_records, stored_width]
            || shape3("past_index_key", inputs[17].shape)?
                != [batch, past_records, index_stored_width]
        {
            return Err(error(format!(
                "ratio-4 past cache shapes must be [{batch},{past_records},{stored_width}] and [{batch},{past_records},{index_stored_width}], got {:?} and {:?}",
                inputs[6].shape, inputs[17].shape
            )));
        }
        let topk_width = self.index_topk.min(next_records);
        let expected_y = [batch, sequence, heads, dim];
        let expected_cache = [batch, next_records, stored_width];
        let expected_carry = [batch, CARRY_SLOTS, 2, compressor_width];
        let expected_index = [batch, next_records, index_stored_width];
        let expected_index_carry = [batch, CARRY_SLOTS, 2, index_compressor_width];
        if outputs[0].shape != expected_y
            || outputs[1].shape != expected_cache
            || outputs[2].shape != expected_carry
            || outputs[3].shape != expected_index
            || outputs[4].shape != expected_index_carry
        {
            return Err(error(format!(
                "ratio-4 output shape mismatch: expected Y={expected_y:?}, cache={expected_cache:?}, carry={expected_carry:?}, index={expected_index:?}, index_carry={expected_index_carry:?}; got {:?}, {:?}, {:?}, {:?}, {:?}",
                outputs[0].shape,
                outputs[1].shape,
                outputs[2].shape,
                outputs[3].shape,
                outputs[4].shape
            )));
        }
        if outputs.len() == 6
            && outputs[5].shape != [batch, self.index_num_heads, sequence, topk_width]
        {
            return Err(error(format!(
                "selected_indices must have shape [{batch},{},{sequence},{topk_width}]; each index-head row repeats the shared selection, got {:?}",
                self.index_num_heads, outputs[5].shape
            )));
        }

        let query = read_dense_f32(&inputs[0], "query")?;
        let current_kv = read_dense_f32(&inputs[1], "current_kv")?;
        let compressor_kv = read_dense_f32(&inputs[2], "compressor_kv")?;
        let compressor_gate = read_dense_f32(&inputs[3], "compressor_gate")?;
        let compressor_ape = read_dense_f32(&inputs[4], "compressor_ape")?;
        let compressor_norm = read_dense_f32(&inputs[5], "compressor_norm")?;
        let mut compression_carry = read_dense_f32(&inputs[7], "past_compression_carry")?;
        let sink = read_dense_f32(&inputs[10], "head_sink")?;
        let index_query = read_dense_f32(&inputs[11], "index_query")?;
        let index_weight = read_dense_f32(&inputs[12], "index_weight")?;
        let index_compressor_kv = read_dense_f32(&inputs[13], "index_compressor_kv")?;
        let index_compressor_gate = read_dense_f32(&inputs[14], "index_compressor_gate")?;
        let index_compressor_ape = read_dense_f32(&inputs[15], "index_compressor_ape")?;
        let index_compressor_norm = read_dense_f32(&inputs[16], "index_compressor_norm")?;
        let mut index_carry = read_dense_f32(&inputs[18], "past_index_carry")?;
        for (name, values) in [
            ("query", query.as_slice()),
            ("current_kv", current_kv.as_slice()),
            ("compressor_kv", compressor_kv.as_slice()),
            ("compressor_gate", compressor_gate.as_slice()),
            ("compressor_ape", compressor_ape.as_slice()),
            ("compressor_norm", compressor_norm.as_slice()),
            ("head_sink", sink.as_slice()),
            ("index_query", index_query.as_slice()),
            ("index_weight", index_weight.as_slice()),
            ("index_compressor_kv", index_compressor_kv.as_slice()),
            ("index_compressor_gate", index_compressor_gate.as_slice()),
            ("index_compressor_ape", index_compressor_ape.as_slice()),
            ("index_compressor_norm", index_compressor_norm.as_slice()),
        ] {
            require_finite(name, values)?;
        }
        validate_carry(&compression_carry, batch, CARRY_SLOTS, compressor_width)?;
        validate_carry(&index_carry, batch, CARRY_SLOTS, index_compressor_width)?;
        if start == 0 {
            reset_ratio4_carry(&mut compression_carry, batch, CARRY_SLOTS, compressor_width)?;
            reset_ratio4_carry(&mut index_carry, batch, CARRY_SLOTS, index_compressor_width)?;
        }

        let past_logical = dequantize_cache(
            &inputs[6],
            [batch, 1, past_records, stored_width],
            dim,
            self.qk_rope_head_dim,
            self.cache_format,
        )?;
        let past_index_logical = dequantize_cache(
            &inputs[17],
            [batch, 1, past_records, index_stored_width],
            self.index_head_dim,
            0,
            CacheFormat::Fp4E2m1Block32,
        )?;
        let past_packed = to_dense_bytes(&inputs[6])?;
        let past_index_packed = to_dense_bytes(&inputs[17])?;

        let attention_stream = compress_ratio4_stream(
            &compressor_kv,
            &compressor_gate,
            &compressor_ape,
            &compressor_norm,
            &mut compression_carry,
            batch,
            sequence,
            start,
            dim,
            stored_width,
            emitted_per_batch,
            |pooled, norm, block_start| {
                let (logical, packed) = finalize_attention_record(
                    pooled,
                    norm,
                    dim,
                    self.qk_rope_head_dim,
                    block_start,
                    self.cache_format,
                )?;
                Ok((
                    logical,
                    packed.ok_or_else(|| error("missing packed ratio-4 attention record"))?,
                ))
            },
        )?;
        let index_stream = compress_ratio4_stream(
            &index_compressor_kv,
            &index_compressor_gate,
            &index_compressor_ape,
            &index_compressor_norm,
            &mut index_carry,
            batch,
            sequence,
            start,
            self.index_head_dim,
            index_stored_width,
            emitted_per_batch,
            |pooled, norm, block_start| {
                finalize_index_record(
                    pooled,
                    norm,
                    self.index_head_dim,
                    self.qk_rope_head_dim,
                    block_start,
                )
            },
        )?;
        let all_logical = combine_logical_records(
            &past_logical,
            &attention_stream.logical,
            batch,
            past_records,
            emitted_per_batch,
            dim,
        )?;
        let all_index_logical = combine_logical_records(
            &past_index_logical,
            &index_stream.logical,
            batch,
            past_records,
            emitted_per_batch,
            self.index_head_dim,
        )?;
        let present_cache = combine_packed_records(
            &past_packed,
            &attention_stream.packed,
            batch,
            past_records,
            emitted_per_batch,
            stored_width,
        )?;
        let present_index = combine_packed_records(
            &past_index_packed,
            &index_stream.packed,
            batch,
            past_records,
            emitted_per_batch,
            index_stored_width,
        )?;

        let selected = select_ratio4_topk(
            &index_query,
            &index_weight,
            &all_index_logical,
            [batch, sequence, self.index_num_heads, self.index_head_dim],
            next_records,
            start,
            topk_width,
            self.qk_rope_head_dim,
        )?;
        let dense_candidates = if start == 0 {
            current_kv_len.min(128)
        } else {
            128
        };
        let attention_candidates = dense_candidates
            .checked_add(topk_width)
            .ok_or_else(|| error("ratio-4 attention candidate count overflow"))?;
        let attention_bias = inputs
            .get(19)
            .filter(|input| !input.is_absent())
            .map(|input| AttentionBias::new(input, [batch, heads, sequence, attention_candidates]))
            .transpose()?;
        let output = ratio4_attention(
            &query,
            query_shape,
            &current_kv,
            current_kv_shape,
            current_kv_base,
            &all_logical,
            next_records,
            &selected,
            topk_width,
            start,
            dense_candidates,
            &sink,
            self.scale,
            attention_bias.as_ref(),
        )?;

        write_dense_f32(&mut outputs[0], &output)?;
        write_dense_bytes(&mut outputs[1], &present_cache)?;
        write_dense_f32(&mut outputs[2], &compression_carry)?;
        write_dense_bytes(&mut outputs[3], &present_index)?;
        write_dense_f32(&mut outputs[4], &index_carry)?;
        if outputs.len() == 6 {
            write_shared_selected_i32(
                &mut outputs[5],
                &selected,
                batch,
                self.index_num_heads,
                sequence,
                topk_width,
            )?;
        }
        Ok(())
    }

    pub(super) fn execute_ratio128(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<()> {
        if self.cache_format == CacheFormat::Fp4E2m1Block32 {
            return Err(unsupported(
                "ratio-128 attention-compressor state uses hybrid FP8/BF16 records, not FP4",
            ));
        }
        for (index, input) in inputs.iter().enumerate().take(19).skip(11) {
            if !input.is_absent() {
                return Err(unsupported(format!(
                    "ratio-4-only input {index} is not supported by the ratio-128 stateful path"
                )));
            }
        }
        if outputs.len() > FROZEN_V1_REQUIRED_OUTPUTS {
            return Err(unsupported(
                "ratio-4 state and diagnostic outputs are not implemented",
            ));
        }
        for (name, input) in [
            ("query", &inputs[0]),
            ("current_kv", &inputs[1]),
            ("compressor_kv", &inputs[2]),
            ("compressor_gate", &inputs[3]),
            ("compressor_ape", &inputs[4]),
            ("compressor_norm", &inputs[5]),
            ("past_compression_carry", &inputs[7]),
            ("head_sink", &inputs[10]),
        ] {
            require_dtype(name, input.dtype, DataType::Float32)?;
        }
        require_dtype(
            "past_compressed_kv",
            inputs[6].dtype,
            self.cache_format.dtype(),
        )?;
        require_dtype("seqlens_k", inputs[8].dtype, DataType::Int32)?;
        require_dtype("total_sequence_length", inputs[9].dtype, DataType::Int64)?;
        require_dtype("Y", outputs[0].dtype, DataType::Float32)?;
        require_dtype(
            "present_compressed_kv",
            outputs[1].dtype,
            self.cache_format.dtype(),
        )?;
        require_dtype(
            "present_compression_carry",
            outputs[2].dtype,
            DataType::Float32,
        )?;

        let query_shape = shape4("query", inputs[0].shape)?;
        let [batch, sequence, heads, dim] = query_shape;
        if dim != 512 || self.qk_rope_head_dim != 64 {
            return Err(unsupported(format!(
                "ratio-128 stateful compression is frozen to D=512 and RD=64, got D={dim}, RD={}",
                self.qk_rope_head_dim
            )));
        }
        if heads != self.num_heads || dim != self.head_dim {
            return Err(error(format!(
                "query must end in [num_heads={}, head_dim={}], got [{heads}, {dim}]",
                self.num_heads, self.head_dim
            )));
        }
        if sequence == 0 {
            return Err(error("query sequence length must be positive"));
        }
        let current_kv_shape = shape3("current_kv", inputs[1].shape)?;
        let compressor_kv_shape = shape3("compressor_kv", inputs[2].shape)?;
        let compressor_gate_shape = shape3("compressor_gate", inputs[3].shape)?;
        if current_kv_shape[0] != batch
            || current_kv_shape[2] != dim
            || compressor_kv_shape != [batch, sequence, dim]
            || compressor_gate_shape != [batch, sequence, dim]
        {
            return Err(error(format!(
                "current/compressor tensors must have current_kv=[B,K,D] and compressor_kv/gate=[B,S,D]; got {:?}, {:?}, {:?}",
                inputs[1].shape, inputs[2].shape, inputs[3].shape
            )));
        }
        if inputs[4].shape != [self.compression_ratio, dim] {
            return Err(error(format!(
                "compressor_ape must have shape [{}, {dim}], got {:?}",
                self.compression_ratio, inputs[4].shape
            )));
        }
        if inputs[5].shape != [dim] {
            return Err(error(format!(
                "compressor_norm must have shape [{dim}], got {:?}",
                inputs[5].shape
            )));
        }
        if inputs[7].shape != [batch, self.compression_ratio, 2, dim] {
            return Err(error(format!(
                "past_compression_carry must have shape [B,128,2,D]=[{batch},{},2,{dim}], got {:?}",
                self.compression_ratio, inputs[7].shape
            )));
        }
        if inputs[8].shape != [batch] {
            return Err(error(format!(
                "seqlens_k must have shape [{batch}], got {:?}",
                inputs[8].shape
            )));
        }
        if !inputs[9].shape.is_empty() {
            return Err(error(format!(
                "total_sequence_length must be a scalar, got {:?}",
                inputs[9].shape
            )));
        }
        if inputs[10].shape != [heads] {
            return Err(error(format!(
                "head_sink must have shape [{heads}], got {:?}",
                inputs[10].shape
            )));
        }
        for (shape, element_size, name) in [
            (inputs[0].shape, std::mem::size_of::<f32>(), "query"),
            (inputs[1].shape, std::mem::size_of::<f32>(), "current_kv"),
            (inputs[2].shape, std::mem::size_of::<f32>(), "compressor_kv"),
            (
                inputs[3].shape,
                std::mem::size_of::<f32>(),
                "compressor_gate",
            ),
            (
                inputs[7].shape,
                std::mem::size_of::<f32>(),
                "past_compression_carry",
            ),
        ] {
            checked_layout(shape, element_size, name)?;
        }

        let seqlens = to_dense_i64(&inputs[8])?;
        let total_values = to_dense_i64(&inputs[9])?;
        let total_i64 = *total_values
            .first()
            .filter(|_| total_values.len() == 1)
            .ok_or_else(|| error("total_sequence_length must contain exactly one value"))?;
        let total = checked_position(total_i64, "total_sequence_length")?;
        for (b, &seqlen) in seqlens.iter().enumerate() {
            let row_total = seqlen
                .checked_add(1)
                .ok_or_else(|| error(format!("seqlens_k[{b}] + 1 overflows")))?;
            if checked_position(row_total, &format!("seqlens_k[{b}] + 1"))? != total {
                return Err(error(format!(
                    "v1 requires equal-length rows and total_sequence_length == seqlens_k[b] + 1; row {b} gives {row_total}, total is {total}"
                )));
            }
        }
        let start = total.checked_sub(sequence).ok_or_else(|| {
            error("total_sequence_length is shorter than the current query sequence")
        })?;
        let current_kv_len = current_kv_shape[1];
        let current_kv_base = total
            .checked_sub(current_kv_len)
            .ok_or_else(|| error("current_kv length exceeds total_sequence_length"))?;
        let earliest_needed = start
            .checked_add(1)
            .ok_or_else(|| error("earliest query position overflow"))?
            .saturating_sub(128);
        if current_kv_base > earliest_needed {
            return Err(error(format!(
                "current_kv starts at absolute position {current_kv_base}, but the earliest query needs dense-window position {earliest_needed}"
            )));
        }

        let stored_width = self.cache_format.stored_width(dim, self.qk_rope_head_dim)?;
        let past_cache_shape = shape3("past_compressed_kv", inputs[6].shape)?;
        let past_records = start / self.compression_ratio;
        if past_cache_shape != [batch, past_records, stored_width] {
            return Err(error(format!(
                "past_compressed_kv must have shape [{batch},{past_records},{stored_width}] at start position {start}, got {:?}",
                inputs[6].shape
            )));
        }
        let next_records = total / self.compression_ratio;
        let emitted_per_batch = next_records
            .checked_sub(past_records)
            .ok_or_else(|| error("compressed record count underflow"))?;
        let expected_y = [batch, sequence, heads, dim];
        let expected_cache = [batch, next_records, stored_width];
        let expected_carry = [batch, self.compression_ratio, 2, dim];
        if outputs[0].shape != expected_y {
            return Err(error(format!(
                "Y must have shape {expected_y:?}, got {:?}",
                outputs[0].shape
            )));
        }
        if outputs[1].shape != expected_cache {
            return Err(error(format!(
                "present_compressed_kv must have shape {expected_cache:?}, got {:?}",
                outputs[1].shape
            )));
        }
        if outputs[2].shape != expected_carry {
            return Err(error(format!(
                "present_compression_carry must have shape {expected_carry:?}, got {:?}",
                outputs[2].shape
            )));
        }
        checked_layout(&expected_y, std::mem::size_of::<f32>(), "Y")?;
        checked_layout(
            &expected_cache,
            if self.cache_format == CacheFormat::F32 {
                std::mem::size_of::<f32>()
            } else {
                std::mem::size_of::<u8>()
            },
            "present_compressed_kv",
        )?;
        checked_layout(
            &expected_carry,
            std::mem::size_of::<f32>(),
            "present_compression_carry",
        )?;
        checked_layout(
            &[batch, next_records, dim],
            std::mem::size_of::<f32>(),
            "logical compressed cache workspace",
        )?;

        let query = read_dense_f32(&inputs[0], "query")?;
        let current_kv = read_dense_f32(&inputs[1], "current_kv")?;
        let compressor_kv = read_dense_f32(&inputs[2], "compressor_kv")?;
        let compressor_gate = read_dense_f32(&inputs[3], "compressor_gate")?;
        let compressor_ape = read_dense_f32(&inputs[4], "compressor_ape")?;
        let compressor_norm = read_dense_f32(&inputs[5], "compressor_norm")?;
        let mut carry = read_dense_f32(&inputs[7], "past_compression_carry")?;
        let sink = read_dense_f32(&inputs[10], "head_sink")?;
        require_finite("query", &query)?;
        require_finite("current_kv", &current_kv)?;
        require_finite("compressor_kv", &compressor_kv)?;
        require_finite("compressor_gate", &compressor_gate)?;
        require_finite("compressor_ape", &compressor_ape)?;
        require_finite("compressor_norm", &compressor_norm)?;
        require_finite("head_sink", &sink)?;
        validate_carry(&carry, batch, self.compression_ratio, dim)?;
        if start == 0 {
            reset_ratio128_carry(&mut carry, batch, self.compression_ratio, dim)?;
        }

        let past_logical = dequantize_cache(
            &inputs[6],
            [batch, 1, past_records, stored_width],
            dim,
            self.qk_rope_head_dim,
            self.cache_format,
        )?;
        let past_packed = if self.cache_format == CacheFormat::Fp8E4m3Block64 {
            Some(to_dense_bytes(&inputs[6])?)
        } else {
            None
        };
        let mut emitted_logical = fallible_filled(
            checked_product(
                &[batch, emitted_per_batch, dim],
                "emitted compressed records",
            )?,
            0.0f32,
            "emitted compressed records",
        )?;
        let mut emitted_packed = if self.cache_format == CacheFormat::Fp8E4m3Block64 {
            Some(fallible_filled(
                checked_product(
                    &[batch, emitted_per_batch, stored_width],
                    "emitted packed records",
                )?,
                0u8,
                "emitted packed records",
            )?)
        } else {
            None
        };
        let mut emitted_counts = fallible_filled(batch, 0usize, "per-batch emitted counts")?;

        for (b, emitted_count) in emitted_counts.iter_mut().enumerate() {
            for s in 0..sequence {
                let position = start
                    .checked_add(s)
                    .filter(|&value| value <= isize::MAX as usize)
                    .ok_or_else(|| error("absolute compression position overflow"))?;
                let slot = position % self.compression_ratio;
                let source_row = flat3([b, s, 0], [batch, sequence, dim], "compressor source row")?;
                let ape_row = slot
                    .checked_mul(dim)
                    .ok_or_else(|| error("compressor APE row offset overflow"))?;
                let source_end = source_row
                    .checked_add(dim)
                    .ok_or_else(|| error("compressor source row end overflow"))?;
                let ape_end = ape_row
                    .checked_add(dim)
                    .ok_or_else(|| error("compressor APE row end overflow"))?;
                let kv_source = compressor_kv
                    .get(source_row..source_end)
                    .ok_or_else(|| error("compressor_kv row is out of bounds"))?;
                let gate_source = compressor_gate
                    .get(source_row..source_end)
                    .ok_or_else(|| error("compressor_gate row is out of bounds"))?;
                let ape_source = compressor_ape
                    .get(ape_row..ape_end)
                    .ok_or_else(|| error("compressor_ape row is out of bounds"))?;
                for d in 0..dim {
                    let kv_offset = carry_offset(b, slot, 0, d, self.compression_ratio, dim)?;
                    let score_offset = carry_offset(b, slot, 1, d, self.compression_ratio, dim)?;
                    carry[kv_offset] = kv_source[d];
                    carry[score_offset] = gate_source[d] + ape_source[d];
                }
                let boundary = position
                    .checked_add(1)
                    .ok_or_else(|| error("compression boundary position overflow"))?
                    .is_multiple_of(self.compression_ratio);
                if boundary {
                    let block_start = position
                        .checked_add(1)
                        .and_then(|value| value.checked_sub(self.compression_ratio))
                        .ok_or_else(|| error("compressed block start underflow"))?;
                    let pooled = pool_ratio128_record(&carry, b, self.compression_ratio, dim)?;
                    let (logical, packed) = finalize_attention_record(
                        &pooled,
                        &compressor_norm,
                        dim,
                        self.qk_rope_head_dim,
                        block_start,
                        self.cache_format,
                    )?;
                    let emitted_index = *emitted_count;
                    if emitted_index >= emitted_per_batch {
                        return Err(error("emitted more compressed records than expected"));
                    }
                    let logical_offset = b
                        .checked_mul(emitted_per_batch)
                        .and_then(|value| value.checked_add(emitted_index))
                        .and_then(|value| value.checked_mul(dim))
                        .ok_or_else(|| error("emitted logical record offset overflow"))?;
                    let logical_end = logical_offset
                        .checked_add(dim)
                        .ok_or_else(|| error("emitted logical record end overflow"))?;
                    emitted_logical
                        .get_mut(logical_offset..logical_end)
                        .ok_or_else(|| error("emitted logical record is out of bounds"))?
                        .copy_from_slice(&logical);
                    if let (Some(destination), Some(source)) =
                        (emitted_packed.as_mut(), packed.as_deref())
                    {
                        let packed_offset = b
                            .checked_mul(emitted_per_batch)
                            .and_then(|value| value.checked_add(emitted_index))
                            .and_then(|value| value.checked_mul(stored_width))
                            .ok_or_else(|| error("emitted packed record offset overflow"))?;
                        let packed_end = packed_offset
                            .checked_add(stored_width)
                            .ok_or_else(|| error("emitted packed record end overflow"))?;
                        destination
                            .get_mut(packed_offset..packed_end)
                            .ok_or_else(|| error("emitted packed record is out of bounds"))?
                            .copy_from_slice(source);
                    }
                    *emitted_count = emitted_index
                        .checked_add(1)
                        .ok_or_else(|| error("emitted record count overflow"))?;
                    reset_ratio128_row(&mut carry, b, self.compression_ratio, dim)?;
                }
            }
        }
        if emitted_counts
            .iter()
            .any(|&count| count != emitted_per_batch)
        {
            return Err(error(format!(
                "compressed record emission mismatch: expected {emitted_per_batch} per batch, got {emitted_counts:?}"
            )));
        }

        let all_logical = combine_logical_records(
            &past_logical,
            &emitted_logical,
            batch,
            past_records,
            emitted_per_batch,
            dim,
        )?;
        let present_cache = match self.cache_format {
            CacheFormat::F32 => CacheOutput::F32(all_logical.clone()),
            CacheFormat::Fp8E4m3Block64 => CacheOutput::U8(combine_packed_records(
                past_packed
                    .as_deref()
                    .ok_or_else(|| error("missing packed past cache"))?,
                emitted_packed
                    .as_deref()
                    .ok_or_else(|| error("missing packed emitted cache"))?,
                batch,
                past_records,
                emitted_per_batch,
                stored_width,
            )?),
            CacheFormat::Fp4E2m1Block32 => {
                return Err(error(
                    "ratio-128 state unexpectedly reached FP4 cache output",
                ));
            }
        };
        let dense_candidates = if start == 0 {
            current_kv_len.min(128)
        } else {
            128
        };
        let attention_candidates = dense_candidates
            .checked_add(next_records)
            .ok_or_else(|| error("attention bias candidate count overflow"))?;
        let attention_bias = inputs
            .get(19)
            .filter(|input| !input.is_absent())
            .map(|input| AttentionBias::new(input, [batch, heads, sequence, attention_candidates]))
            .transpose()?;
        let output = ratio128_attention(
            &query,
            query_shape,
            &current_kv,
            current_kv_shape,
            current_kv_base,
            &all_logical,
            next_records,
            start,
            dense_candidates,
            &sink,
            self.scale,
            attention_bias.as_ref(),
        )?;

        write_dense_f32(&mut outputs[0], &output)?;
        match present_cache {
            CacheOutput::F32(values) => write_dense_f32(&mut outputs[1], &values)?,
            CacheOutput::U8(values) => write_dense_bytes(&mut outputs[1], &values)?,
        }
        write_dense_f32(&mut outputs[2], &carry)
    }
}
