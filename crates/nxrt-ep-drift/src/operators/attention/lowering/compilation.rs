use super::*;

pub(crate) fn compile(
    api: &Api,
    d: [i32; 16],
    mask_shape: Option<[i32; 4]>,
) -> Result<crate::drift::HostExecutable> {
    compile_with_pages(api, d, mask_shape, None)
}

pub(in super::super) fn compile_with_pages(
    api: &Api,
    d: [i32; 16],
    mask_shape: Option<[i32; 4]>,
    pages: Option<super::super::indexed::Pages>,
) -> Result<crate::drift::HostExecutable> {
    let [
        batch,
        qh,
        kh,
        queries,
        keys,
        past,
        depth,
        value_depth,
        flags,
        scale,
        softcap,
        scalar,
        capacity,
        window,
        lookahead,
        _,
    ] = d;
    let right = (flags & 1 != 0).then_some(lookahead);
    let present = flags & 2 != 0;
    let sequence_first = flags & 4 != 0;
    let external = flags & 8 != 0;
    let contrib = flags & 16 != 0;
    let packed = flags & 32 != 0;
    // Fast single-dispatch FlashAttention-2 (and Metal 4 Neural Accelerator
    // `matmul2d`) for standalone unmasked Attention nodes without O(S^2) score
    // matrix DRAM materialization.
    let total_keys = keys + past;
    if pages.is_none()
        && api.supports_subgroup()
        && !contrib
        && !external
        && !packed
        && mask_shape.is_none()
        && batch == 1
        && queries >= 4
        && window <= 0
        && f32::from_bits(softcap as u32) == 0.0
        && scalar == 0
        && depth % 4 == 0
        && (4..=512).contains(&depth)
        && value_depth % 4 == 0
        && (4..=512).contains(&value_depth)
        && total_keys > 0
    {
        use crate::drift::builder::{Scalar, Tensor};
        let device = crate::drift::Device::open_device(api.primitive().clone(), 0)?;
        let mut gbuilder = device.builder()?;
        let allow_m4_dense_f32 = std::env::var_os("NXRT_DRIFT_FP16_ATTENTION").as_deref()
            == Some(std::ffi::OsStr::new("1"));
        let use_m4_flash = allow_m4_dense_f32
            && gbuilder.supports_tensor_ops()?
            && M4KvSource::DenseF32
                .prefill_slab(
                    queries,
                    total_keys,
                    depth,
                    value_depth,
                    gbuilder.max_workgroup_bytes()?,
                )
                .is_some();
        let use_long_seq_flash = i64::from(queries) * i64::from(total_keys) >= 2_000_000;
        if (use_m4_flash || use_long_seq_flash) && gbuilder.supports_x_workgroup(128)? {
            let bind_g = |b: &mut crate::drift::builder::Builder, heads, seq, channels| {
                if sequence_first && seq > 1 && heads > 1 {
                    let input = b.input(Tensor::new([1, seq, heads, channels], Scalar::F32)?)?;
                    let transposed = b.transpose(&input, [0, 2, 1, 3])?;
                    b.reshape(&transposed, [1, heads, seq, channels])
                } else {
                    b.input(Tensor::new([1, heads, seq, channels], Scalar::F32)?)
                }
            };
            let q = bind_g(&mut gbuilder, qh, queries, depth)?;
            let mut k = bind_g(&mut gbuilder, kh, keys, depth)?;
            let mut v = bind_g(&mut gbuilder, kh, keys, value_depth)?;
            if past > 0 {
                let past_k = gbuilder.input(Tensor::new([1, kh, past, depth], Scalar::F32)?)?;
                let past_v =
                    gbuilder.input(Tensor::new([1, kh, past, value_depth], Scalar::F32)?)?;
                k = gbuilder.concat(&[past_k, k], 2)?;
                v = gbuilder.concat(&[past_v, v], 2)?;
            }
            let mut out = score_softmax_value_prefill(
                &mut gbuilder,
                q,
                k.clone(),
                v.clone(),
                None,
                right.is_some(),
                past + lookahead,
                window,
                f32::from_bits(scale as u32),
                None,
                None,
            )?;
            if sequence_first && queries > 1 && qh > 1 {
                let transposed = gbuilder.transpose(&out, [0, 2, 1, 3])?;
                out = gbuilder.reshape(&transposed, [1, queries, qh, value_depth])?;
            }
            if present {
                if past == 0 {
                    let copy_val =
                        |b: &mut crate::drift::builder::Builder,
                         src: &crate::drift::builder::Value| {
                            let desc = Tensor::new(src.shape(), Scalar::F32)?;
                            // SAFETY: COPY reads and writes within the validated shape of `src`.
                            let outs = unsafe {
                                b.shader(COPY, &[(c"src", src)], &[(c"output", desc)], None, None)?
                            };
                            Ok::<_, EpError>(outs[0].clone())
                        };
                    k = copy_val(&mut gbuilder, &k)?;
                    v = copy_val(&mut gbuilder, &v)?;
                }
                return gbuilder.compile_host(&[out, k, v]);
            }
            return gbuilder.compile_host(&[out]);
        }
    }
    let mut builder = Builder::new(api)?;
    let bind = |builder: &mut Builder<'_>, heads, seq, channels| {
        if sequence_first && seq > 1 && heads > 1 {
            let input = builder.float_input([batch, seq, heads, channels])?;
            transpose_sequence(builder, input, batch, seq, heads, channels)
        } else {
            builder.float_input([1, batch * heads, seq, channels])
        }
    };
    let (q, mut k, mut v) = if let Some(pages) = pages {
        (
            bind(&mut builder, qh, queries, depth)?,
            builder.float_input(indexed_shape(pages, kh, depth))?,
            builder.float_input(indexed_shape(pages, kh, value_depth))?,
        )
    } else if packed {
        let input =
            builder.float_input([batch, queries, 1, qh * depth + kh * (depth + value_depth)])?;
        let mut select = |offset, heads, channels| {
            let value = builder.slice_value(
                input,
                [batch, queries, 1, heads * channels],
                [0, 0, 0, offset, 1, 1, 1, 1],
            )?;
            transpose_sequence(&mut builder, value, batch, queries, heads, channels)
        };
        (
            select(0, qh, depth)?,
            select(qh * depth, kh, depth)?,
            select((qh + kh) * depth, kh, value_depth)?,
        )
    } else {
        (
            bind(&mut builder, qh, queries, depth)?,
            bind(&mut builder, kh, keys, depth)?,
            bind(&mut builder, kh, keys, value_depth)?,
        )
    };
    let mask = if let Some([batches, heads, q, k]) = mask_shape {
        let shape = [1, batches * heads, q, k];
        use super::super::indexed::MaskStorage;
        let (tensor, boolean) = match pages.map(|p| p.mask_storage) {
            Some(MaskStorage::Packed) => {
                // Positive validated channel extent. Round each row independently.
                (
                    builder.word_input([1, batches * heads, q, 1 + (k - 1) / 32])?,
                    true,
                )
            }
            Some(MaskStorage::Bias) | None => (builder.float_input(shape)?, false),
        };
        Some(Bias {
            tensor,
            batches,
            heads,
            scalar: scalar != 0,
            boolean,
        })
    } else {
        None
    };
    let limits = pages
        .and_then(|p| p.bounds)
        .map(|shape| {
            let [b, h, q, words] = shape;
            builder
                .word_input([1, b * h, q, words])
                .map(|port| (port, shape))
        })
        .transpose()?;
    let prior = if past > 0 {
        Some((
            builder.float_input([1, batch * kh, past, depth])?,
            builder.float_input([1, batch * kh, past, value_depth])?,
        ))
    } else {
        None
    };
    let lengths = external
        .then(|| builder.word_input([1, 1, 1, batch]))
        .transpose()?;
    if contrib {
        let lengths = lengths.ok_or_else(|| {
            EpError::KernelFailed("Drift GroupQueryAttention requires cache lengths".into())
        })?;
        k = cache(&mut builder, k, prior.map(|v| v.0), lengths, capacity, kh)?;
        v = cache(&mut builder, v, prior.map(|v| v.1), lengths, capacity, kh)?;
    } else if let Some((past_k, past_v)) = prior {
        k = builder.concat(&[past_k, k], [1, batch * kh, keys + past, depth], 2)?;
        v = builder.concat(&[past_v, v], [1, batch * kh, keys + past, value_depth], 2)?;
    }
    let table = pages
        .map(|p| {
            builder
                .word_input([1, 1, 1, batch * p.columns])
                .map(|t| (p, t))
        })
        .transpose()?;
    if let Some((pages, blocks)) = table
        && builder.supports_subgroup()
        && stream::eligible(d, pages.log_normalizer)
    {
        let outputs = stream::emit(
            &mut builder,
            d,
            pages,
            [q, k, v, blocks],
            lengths,
            mask,
            limits,
        )?;
        return builder.finish(&outputs);
    }
    if pages.is_some_and(|p| p.log_normalizer) {
        return Err(EpError::KernelFailed("indexed Attention log normalizers require the streaming subgroup shader, recompile for the selected device".into()));
    }
    // Recheck at preparation in case a private rewrite is presented to a
    // backend with different capabilities. Never allocate oversized scores.
    if pages.is_some()
        && super::super::checked_dims(&[
            batch as usize,
            qh as usize,
            queries as usize,
            keys as usize,
        ])
        .is_none()
    {
        return Err(EpError::KernelFailed("indexed Attention scores exceed the Drift tensor limit on this backend, reduce the query batch or use a streaming provider".into()));
    }
    let layout = |width| match table {
        Some((pages, table)) => CacheLayout::Indexed {
            table,
            pages,
            batches: batch,
            kv_heads: kh,
            width,
        },
        None => CacheLayout::Dense,
    };
    let logits = scores_with_cache(
        &mut builder,
        q,
        k,
        ScoreOptions {
            query_heads: qh,
            lengths,
            mask,
            right,
            causal_offset: past,
            scale: f32::from_bits(scale as u32),
            softcap: f32::from_bits(softcap as u32),
            split_scale: !contrib,
            window,
            padding: None,
            finite_causal_fill: false,
            bfloat: false,
            exporter_bias: false,
            empty_external_bias: false,
        },
        layout(depth),
        None,
        limits,
    )?;
    let probability = softmax(&mut builder, logits, None, false)?;
    let mut output = values_with_bound(
        &mut builder,
        probability,
        v,
        false,
        None,
        false,
        layout(value_depth),
    )?;
    if sequence_first && queries > 1 && qh > 1 {
        output = builder.reshape(output, [batch, qh, queries, value_depth])?;
        output = builder.transpose(output, [0, 2, 1, 3], [batch, queries, qh, value_depth])?;
    }
    if present {
        if past == 0 && !contrib {
            k = copy(&mut builder, k)?;
            v = copy(&mut builder, v)?;
        }
        builder.finish(&[output, k, v])
    } else {
        builder.finish(&[output])
    }
}

pub(super) const COPY: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() || s >= args.output.Slices()) return;
  args.output.Write(args.src.Read(x, y, s, b), x, y, s, b);
}
"#;

pub(crate) fn compile_multi_head(
    api: &Api,
    d: [i32; 16],
    mask_shape: Option<[i32; 4]>,
    split_scale: bool,
) -> Result<crate::drift::HostExecutable> {
    use crate::lowering_binary::ElementwiseOperation;
    let [
        batch,
        heads,
        queries,
        keys,
        past,
        depth,
        value_depth,
        requested,
        flags,
        scale,
        padding_mode,
        padding_words,
        filter,
        _,
        _,
        _,
    ] = d;
    let mut builder = Builder::new(api)?;
    let pretransposed = flags & 1 != 0;
    let total = keys + past;
    let q = builder.float_input([batch, queries, 1, heads * depth])?;
    let mut k = builder.float_input(if pretransposed {
        [1, batch * heads, keys, depth]
    } else {
        [batch, keys, 1, heads * depth]
    })?;
    let mut v = builder.float_input(if pretransposed {
        [1, batch * heads, keys, value_depth]
    } else {
        [batch, keys, 1, heads * value_depth]
    })?;
    let bias = if flags & 2 != 0 {
        let width = i64::from(heads) * (2 * i64::from(depth) + i64::from(value_depth));
        if width > i64::from(i32::MAX - 3) {
            return Err(EpError::KernelFailed(
                "ML Drift MultiHeadAttention projection bias exceeds GPU capacity".into(),
            ));
        }
        Some(builder.float_input([1, 1, 1, width as i32])?)
    } else {
        None
    };
    let normalize = |builder: &mut Builder<'_>, mut input: Value, seq, channels, offset| {
        if let Some(bias) = bias {
            let slice = builder.slice_value(
                bias,
                [1, 1, 1, heads * channels],
                [0, 0, 0, offset, 1, 1, 1, 1],
            )?;
            let slice = builder.tile(slice, input.shape())?;
            input = builder.elementwise(ElementwiseOperation::Add, input, slice, input.shape())?;
        }
        transpose_sequence(builder, input, batch, seq, heads, channels)
    };
    let q = normalize(&mut builder, q, queries, depth, 0)?;
    if !pretransposed {
        k = normalize(&mut builder, k, keys, depth, heads * depth)?;
        v = normalize(&mut builder, v, keys, value_depth, 2 * heads * depth)?;
    }
    let padding = if padding_mode != 0 {
        let words = match padding_mode {
            1 => i64::from(batch),
            2 => 3 * i64::from(batch) + 2,
            3 => i64::from(batch) * i64::from(total),
            _ => i64::from(batch) * i64::from(queries) * i64::from(total),
        } * i64::from(padding_words);
        if words > i64::from(i32::MAX - 3) {
            return Err(EpError::KernelFailed(
                "ML Drift MultiHeadAttention padding mask exceeds GPU capacity".into(),
            ));
        }
        let tensor = builder.word_input([1, 1, 1, words as i32])?;
        Some(Padding {
            tensor,
            mode: padding_mode,
            words: padding_words,
            filter: f32::from_bits(filter as u32),
        })
    } else {
        None
    };
    let mask = if let Some([batches, heads, queries, keys]) = mask_shape {
        let tensor = builder.float_input([1, batches * heads, queries, keys])?;
        Some(Bias {
            tensor,
            batches,
            heads,
            scalar: false,
            boolean: false,
        })
    } else {
        None
    };
    if past > 0 {
        let past_k = builder.float_input([1, batch * heads, past, depth])?;
        let past_v = builder.float_input([1, batch * heads, past, value_depth])?;
        k = builder.concat(&[past_k, k], [1, batch * heads, total, depth], 2)?;
        v = builder.concat(&[past_v, v], [1, batch * heads, total, value_depth], 2)?;
    }
    let logits = scores(
        &mut builder,
        q,
        k,
        ScoreOptions {
            query_heads: heads,
            lengths: None,
            mask,
            right: (flags & 4 != 0 && queries > 1).then_some(0),
            causal_offset: past,
            scale: f32::from_bits(scale as u32),
            softcap: 0.0,
            split_scale,
            window: -1,
            padding,
            finite_causal_fill: true,
            bfloat: false,
            exporter_bias: false,
            empty_external_bias: false,
        },
    )?;
    let probability = softmax(&mut builder, logits, None, false)?;
    let joined = values(&mut builder, probability, v, false, None)?;
    let joined = builder.reshape(joined, [batch, heads, queries, value_depth])?;
    let output = builder.transpose(joined, [0, 2, 1, 3], [batch, queries, heads, value_depth])?;
    let mut outputs = vec![output];
    for (flag, tensor) in [(2, k), (4, v)] {
        if requested & flag != 0 {
            outputs.push(if past == 0 && pretransposed {
                copy(&mut builder, tensor)?
            } else {
                tensor
            });
        }
    }
    if requested & 8 != 0 {
        outputs.push(logits);
    }
    builder.finish(&outputs)
}

pub(crate) fn compile_packed(
    api: &Api,
    [
        tokens,
        heads,
        depth,
        value_depth,
        batch,
        padded,
        flags,
        scale,
        storage,
    ]: [i32; 9],
    segments: &[i32],
    mask_shape: Option<[i32; 4]>,
) -> Result<crate::drift::HostExecutable> {
    use crate::lowering_binary::ElementwiseOperation;
    use crate::region::builder::WordFormat;
    let mut builder = Builder::new(api)?;
    let format = match storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    };
    let bind = |builder: &mut Builder<'_>, shape: [i32; 4]| {
        if format.is_some() {
            let value = builder.flat_float_input(shape.iter().product(), format)?;
            builder.reshape(value, shape)
        } else {
            builder.float_input(shape)
        }
    };
    let q_width = heads * depth;
    let v_width = heads * value_depth;
    let (mut q, mut k, mut v) = if flags & 1 != 0 {
        let packed = bind(&mut builder, [tokens, heads, 3, depth])?;
        let mut plane = |index| {
            let part = builder.slice_value(
                packed,
                [tokens, heads, 1, depth],
                [0, 0, index, 0, 1, 1, 1, 1],
            )?;
            builder.reshape(part, [1, 1, tokens, q_width])
        };
        (plane(0)?, plane(1)?, plane(2)?)
    } else {
        (
            bind(&mut builder, [1, 1, tokens, q_width])?,
            bind(&mut builder, [1, 1, tokens, q_width])?,
            bind(&mut builder, [1, 1, tokens, v_width])?,
        )
    };
    if flags & 2 != 0 {
        let width = i64::from(q_width) * 2 + i64::from(v_width);
        if width > i64::from(i32::MAX - 3) {
            return Err(EpError::KernelFailed(
                "ML Drift PackedMultiHeadAttention bias exceeds GPU capacity".into(),
            ));
        }
        let bias = bind(&mut builder, [1, 1, 1, width as i32])?;
        let add = |builder: &mut Builder<'_>, input: Value, offset, width| {
            let bias =
                builder.slice_value(bias, [1, 1, 1, width], [0, 0, 0, offset, 1, 1, 1, 1])?;
            let bias = builder.tile(bias, input.shape())?;
            builder.elementwise(ElementwiseOperation::Add, input, bias, input.shape())
        };
        q = add(&mut builder, q, 0, q_width)?;
        k = add(&mut builder, k, q_width, q_width)?;
        v = add(&mut builder, v, 2 * q_width, v_width)?;
    }
    let mask = if let Some([batches, mask_heads, _, _]) = mask_shape {
        Some((
            bind(&mut builder, [1, batches * mask_heads, padded, padded])?,
            batches,
            mask_heads,
        ))
    } else {
        None
    };
    let mut parts = Vec::with_capacity(batch as usize);
    let mut start = 0;
    for (sequence, &len) in segments.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let split = |builder: &mut Builder<'_>, input, channels| {
            let rows = if len == tokens {
                input
            } else {
                builder.slice_value(
                    input,
                    [1, 1, len, heads * channels],
                    [0, 0, start, 0, 1, 1, 1, 1],
                )?
            };
            transpose_sequence(builder, rows, 1, len, heads, channels)
        };
        let qr = split(&mut builder, q, depth)?;
        let kr = split(&mut builder, k, depth)?;
        let vr = split(&mut builder, v, value_depth)?;
        let bias = if let Some((mask, batches, mask_heads)) = mask {
            let offset = if batches == 1 {
                0
            } else {
                sequence as i32 * mask_heads
            };
            let tensor = builder.slice_value(
                mask,
                [1, mask_heads, len, len],
                [0, offset, 0, 0, 1, 1, 1, 1],
            )?;
            Some(Bias {
                tensor,
                batches: 1,
                heads: mask_heads,
                scalar: false,
                boolean: false,
            })
        } else {
            None
        };
        let logits = scores(
            &mut builder,
            qr,
            kr,
            ScoreOptions {
                query_heads: heads,
                lengths: None,
                mask: bias,
                right: None,
                causal_offset: 0,
                scale: f32::from_bits(scale as u32),
                softcap: 0.0,
                split_scale: false,
                window: -1,
                padding: None,
                finite_causal_fill: false,
                bfloat: storage == 2,
                exporter_bias: false,
                empty_external_bias: false,
            },
        )?;
        let probability = softmax(&mut builder, logits, None, false)?;
        let context = values(&mut builder, probability, vr, storage == 2, None)?;
        let rows = builder.transpose(context, [0, 2, 1, 3], [1, len, heads, value_depth])?;
        parts.push(builder.reshape(rows, [1, 1, len, v_width])?);
        start += len;
    }
    let output = match parts.as_slice() {
        [single] => *single,
        _ => builder.concat(&parts, [1, 1, tokens, v_width], 2)?,
    };
    if format.is_some() {
        let count = tokens * v_width;
        let flat = builder.reshape(output, [1, 1, 1, count])?;
        builder.finish_flat_float(flat, count, format)
    } else {
        builder.finish(&[output])
    }
}

// Preserve IEEE addition when the GPU compiler treats arithmetic with a
// statically known infinity as undefined under fast math.
pub(super) const ADD_NEGATIVE_INFINITY: &str = r#"
          {
            uint score_bits = ucl::Reinterpret<float, uint>(score);
            uint magnitude = score_bits & 0x7fffffffu;
            if (score_bits == 0x7f800000u || magnitude > 0x7f800000u) {
              score = ucl::Reinterpret<uint, float>(0x7fc00000u);
            } else {
              score = negative_infinity;
            }
          }
"#;
