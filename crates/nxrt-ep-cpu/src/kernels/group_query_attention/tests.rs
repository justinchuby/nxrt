use super::*;

use crate::CpuExecutionProvider;
use crate::kernels::testutil::Owned;
use nxrt_ep_api::{ExecutionProvider, TensorView};
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
use nxrt_loader::Model;

fn absent() -> TensorView<'static> {
    TensorView::absent(DataType::Float32)
}

fn kernel(attrs: &[(&str, Attribute)]) -> Box<dyn Kernel> {
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let inputs = [
        ("query", DataType::Float32, vec![1, 1, 8]),
        ("key", DataType::Float32, vec![1, 1, 4]),
        ("value", DataType::Float32, vec![1, 1, 4]),
        ("past_key", DataType::Float32, vec![1, 2, 0, 2]),
        ("past_value", DataType::Float32, vec![1, 2, 0, 2]),
        ("seqlens_k", DataType::Int32, vec![1]),
        ("total_sequence_length", DataType::Int32, vec![]),
    ]
    .into_iter()
    .map(|(name, dtype, shape)| {
        let value = graph.create_named_value(name, dtype, static_shape(shape));
        graph.add_input(value);
        Some(value)
    })
    .collect();
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 1, 8]));
    let mut node = Node::new(NodeId(0), "GroupQueryAttention", inputs, vec![output]);
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (name, value) in attrs {
        node.attributes.insert((*name).into(), value.clone());
    }
    let id = graph.insert_node(node);
    graph.add_output(output);
    let model = Model::new(&graph);
    CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(id), &[], 1)
        .unwrap()
}

fn gqa_kernel(extra: &[(&str, Attribute)]) -> Box<dyn Kernel> {
    gqa_kernel_with_heads(4, 2, extra)
}

fn gqa_kernel_with_heads(
    num_heads: i64,
    kv_num_heads: i64,
    extra: &[(&str, Attribute)],
) -> Box<dyn Kernel> {
    let mut attrs = vec![
        ("num_heads", Attribute::Int(num_heads)),
        ("kv_num_heads", Attribute::Int(kv_num_heads)),
    ];
    attrs.extend_from_slice(extra);
    kernel(&attrs)
}

fn reference(q: &[f32], k: &[f32], v: &[f32], q_seq: usize, total: usize, past: usize) -> Vec<f32> {
    let (qh, kvh, d) = (4, 2, 2);
    let mut out = vec![0.0; q_seq * qh * d];
    for s in 0..q_seq {
        for h in 0..qh {
            let kh = h / (qh / kvh);
            let mut scores = vec![0.0; past + s + 1];
            for j in 0..scores.len() {
                scores[j] = (0..d)
                    .map(|x| q[(s * qh + h) * d + x] * k[(kh * total + j) * d + x])
                    .sum::<f32>()
                    / (d as f32).sqrt();
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = scores
                .iter_mut()
                .map(|x| {
                    *x = ((*x - max) as f64).exp() as f32;
                    *x
                })
                .sum();
            for x in &mut scores {
                *x /= sum;
            }
            for x in 0..d {
                out[(s * qh + h) * d + x] = scores
                    .iter()
                    .enumerate()
                    .map(|(j, p)| p * v[(kh * total + j) * d + x])
                    .sum();
            }
        }
    }
    out
}

fn reference_with_geometry(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    query_sequence_length: usize,
    total_sequence_length: usize,
    past_sequence_length: usize,
    query_head_count: usize,
    key_value_head_count: usize,
    head_width: usize,
    head_sink: Option<&[f32]>,
) -> Vec<f32> {
    let mut output = vec![0.0; query_sequence_length * query_head_count * head_width];
    for sequence_index in 0..query_sequence_length {
        for query_head_index in 0..query_head_count {
            let key_value_head_index = query_head_index / (query_head_count / key_value_head_count);
            let attended_key_count = past_sequence_length + sequence_index + 1;
            let mut scores = vec![0.0; attended_key_count];
            for (key_index, score) in scores.iter_mut().enumerate() {
                let query_base =
                    (sequence_index * query_head_count + query_head_index) * head_width;
                let key_base =
                    (key_value_head_index * total_sequence_length + key_index) * head_width;
                *score = query[query_base..query_base + head_width]
                    .iter()
                    .zip(&key[key_base..key_base + head_width])
                    .map(|(query_element, key_element)| query_element * key_element)
                    .sum::<f32>()
                    / (head_width as f32).sqrt();
            }
            let sink_logit = head_sink.map(|sink| sink[query_head_index]);
            let maximum_score = scores
                .iter()
                .copied()
                .chain(sink_logit)
                .fold(f32::NEG_INFINITY, f32::max);
            // The sink contributes only to the softmax denominator (an
            // always-attended, always-masked-in key with zero value), never
            // to the weighted value sum below.
            let mut probability_sum: f32 = scores
                .iter_mut()
                .map(|score| {
                    *score = ((*score - maximum_score) as f64).exp() as f32;
                    *score
                })
                .sum();
            if let Some(sink) = sink_logit {
                probability_sum += ((sink - maximum_score) as f64).exp() as f32;
            }
            for score in &mut scores {
                *score /= probability_sum;
            }
            let output_base = (sequence_index * query_head_count + query_head_index) * head_width;
            for dimension_index in 0..head_width {
                output[output_base + dimension_index] = scores
                    .iter()
                    .enumerate()
                    .map(|(key_index, probability)| {
                        probability
                            * value[(key_value_head_index * total_sequence_length + key_index)
                                * head_width
                                + dimension_index]
                    })
                    .sum();
            }
        }
    }
    output
}

fn mixed_scale_value(index: usize, seed: u64) -> f32 {
    let mut state = (index as u64)
        .wrapping_add(seed)
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    state ^= state >> 30;
    state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    state ^= state >> 27;
    state = state.wrapping_mul(0x94d0_49bb_1331_11eb);
    state ^= state >> 31;
    let signed_unit = (((state >> 40) as u32) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
    let scale = [0.03125_f32, 0.125, 0.5, 2.0][((state >> 8) & 3) as usize];
    signed_unit * scale
}

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() < 1e-5, "{i}: {a} != {b}");
    }
}

fn reference_rope_bsh(
    input: &[f32],
    seq: usize,
    heads: usize,
    positions: &[usize],
    cos: &[f32],
    sin: &[f32],
) -> Vec<f32> {
    let mut output = input.to_vec();
    for s in 0..seq {
        for h in 0..heads {
            let base = (s * heads + h) * 2;
            let (x0, x1) = (input[base], input[base + 1]);
            output[base] = cos[positions[s]] * x0 - sin[positions[s]] * x1;
            output[base + 1] = sin[positions[s]] * x0 + cos[positions[s]] * x1;
        }
    }
    output
}

fn bsh_to_bnsh(input: &[f32], seq: usize, heads: usize) -> Vec<f32> {
    let mut output = vec![0.0; input.len()];
    for s in 0..seq {
        for h in 0..heads {
            output[(h * seq + s) * 2..(h * seq + s + 1) * 2]
                .copy_from_slice(&input[(s * heads + h) * 2..(s * heads + h + 1) * 2]);
        }
    }
    output
}

fn reference_rope_bsh_geometry(
    input: &[f32],
    seq: usize,
    heads: usize,
    head_width: usize,
    rotary_dim: usize,
    positions: &[usize],
    cos: &[f32],
    sin: &[f32],
) -> Vec<f32> {
    let half = rotary_dim / 2;
    let mut output = input.to_vec();
    // Keep the shared sequence index for the input, output, and position arrays.
    #[allow(clippy::needless_range_loop)]
    for s in 0..seq {
        for h in 0..heads {
            let base = (s * heads + h) * head_width;
            for k in 0..half {
                let x0 = input[base + k];
                let x1 = input[base + half + k];
                let cache = positions[s] * half + k;
                output[base + k] = cos[cache] * x0 - sin[cache] * x1;
                output[base + half + k] = sin[cache] * x0 + cos[cache] * x1;
            }
        }
    }
    output
}

fn bsh_to_bnsh_geometry(input: &[f32], seq: usize, heads: usize, head_width: usize) -> Vec<f32> {
    let mut output = vec![0.0; input.len()];
    for s in 0..seq {
        for h in 0..heads {
            let src = (s * heads + h) * head_width;
            let dst = (h * seq + s) * head_width;
            output[dst..dst + head_width].copy_from_slice(&input[src..src + head_width]);
        }
    }
    output
}

fn run_nonstandard_head_width_decode(head_width: usize, rotary_dim: usize) {
    const QUERY_HEAD_COUNT: usize = 4;
    const KEY_VALUE_HEAD_COUNT: usize = 2;
    const PAST_SEQUENCE_LENGTH: usize = 2;
    const TOTAL_SEQUENCE_LENGTH: usize = PAST_SEQUENCE_LENGTH + 1;
    let half = rotary_dim / 2;

    let query: Vec<f32> = (0..QUERY_HEAD_COUNT * head_width)
        .map(|i| mixed_scale_value(i, 0x4811))
        .collect();
    let current_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * head_width)
        .map(|i| mixed_scale_value(i, 0x4822))
        .collect();
    let current_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * head_width)
        .map(|i| mixed_scale_value(i, 0x4833))
        .collect();
    let past_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * head_width)
        .map(|i| mixed_scale_value(i, 0x4844))
        .collect();
    let past_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * head_width)
        .map(|i| mixed_scale_value(i, 0x4855))
        .collect();
    let cos: Vec<f32> = (0..TOTAL_SEQUENCE_LENGTH * half)
        .map(|i| (i as f32 * 0.013).cos())
        .collect();
    let sin: Vec<f32> = (0..TOTAL_SEQUENCE_LENGTH * half)
        .map(|i| (i as f32 * 0.013).sin())
        .collect();

    let query_rotated = reference_rope_bsh_geometry(
        &query,
        1,
        QUERY_HEAD_COUNT,
        head_width,
        rotary_dim,
        &[PAST_SEQUENCE_LENGTH],
        &cos,
        &sin,
    );
    let current_key_rotated_bsh = reference_rope_bsh_geometry(
        &current_key,
        1,
        KEY_VALUE_HEAD_COUNT,
        head_width,
        rotary_dim,
        &[PAST_SEQUENCE_LENGTH],
        &cos,
        &sin,
    );
    let current_key_rotated = bsh_to_bnsh_geometry(
        &current_key_rotated_bsh,
        1,
        KEY_VALUE_HEAD_COUNT,
        head_width,
    );
    let current_value_bnsh =
        bsh_to_bnsh_geometry(&current_value, 1, KEY_VALUE_HEAD_COUNT, head_width);

    let mut expected_key = vec![0.0; KEY_VALUE_HEAD_COUNT * TOTAL_SEQUENCE_LENGTH * head_width];
    let mut expected_value = expected_key.clone();
    for h in 0..KEY_VALUE_HEAD_COUNT {
        let past_src = h * PAST_SEQUENCE_LENGTH * head_width;
        let present_dst = h * TOTAL_SEQUENCE_LENGTH * head_width;
        let past_len = PAST_SEQUENCE_LENGTH * head_width;
        expected_key[present_dst..present_dst + past_len]
            .copy_from_slice(&past_key[past_src..past_src + past_len]);
        expected_value[present_dst..present_dst + past_len]
            .copy_from_slice(&past_value[past_src..past_src + past_len]);
        expected_key[present_dst + past_len..present_dst + past_len + head_width]
            .copy_from_slice(&current_key_rotated[h * head_width..(h + 1) * head_width]);
        expected_value[present_dst + past_len..present_dst + past_len + head_width]
            .copy_from_slice(&current_value_bnsh[h * head_width..(h + 1) * head_width]);
    }
    let expected_output = reference_with_geometry(
        &query_rotated,
        &expected_key,
        &expected_value,
        1,
        TOTAL_SEQUENCE_LENGTH,
        PAST_SEQUENCE_LENGTH,
        QUERY_HEAD_COUNT,
        KEY_VALUE_HEAD_COUNT,
        head_width,
        None,
    );

    let mut output = Owned::zeros_f32(&[1, 1, QUERY_HEAD_COUNT * head_width]);
    let mut present_key =
        Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, head_width]);
    let mut present_value =
        Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, head_width]);
    gqa_kernel_with_heads(
        QUERY_HEAD_COUNT as i64,
        KEY_VALUE_HEAD_COUNT as i64,
        &[("do_rotary", Attribute::Int(1))],
    )
    .execute(
        &[
            Owned::f32(&[1, 1, QUERY_HEAD_COUNT * head_width], &query).view(),
            Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * head_width], &current_key).view(),
            Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * head_width], &current_value).view(),
            Owned::f32(
                &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, head_width],
                &past_key,
            )
            .view(),
            Owned::f32(
                &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, head_width],
                &past_value,
            )
            .view(),
            Owned::i32(&[1], &[PAST_SEQUENCE_LENGTH as i32]).view(),
            Owned::i32(&[], &[TOTAL_SEQUENCE_LENGTH as i32]).view(),
            Owned::f32(&[TOTAL_SEQUENCE_LENGTH, half], &cos).view(),
            Owned::f32(&[TOTAL_SEQUENCE_LENGTH, half], &sin).view(),
        ],
        &mut [
            output.view_mut(),
            present_key.view_mut(),
            present_value.view_mut(),
        ],
    )
    .unwrap();

    close(&present_key.to_f32(), &expected_key);
    close(&present_value.to_f32(), &expected_value);
    close(&output.to_f32(), &expected_output);
}

fn run_r1_grouping_decode(head_width: usize, rotary_dimension: usize) {
    const QUERY_HEAD_COUNT: usize = 12;
    const KEY_VALUE_HEAD_COUNT: usize = 2;
    const INITIAL_PAST_LENGTH: usize = 2;
    const DECODE_STEPS: usize = 4;
    const MAX_SEQUENCE_LENGTH: usize = INITIAL_PAST_LENGTH + DECODE_STEPS;

    let rotary_half = rotary_dimension / 2;
    let cosine: Vec<f32> = (0..MAX_SEQUENCE_LENGTH * rotary_half)
        .map(|index| (index as f32 * 0.013).cos())
        .collect();
    let sine: Vec<f32> = (0..MAX_SEQUENCE_LENGTH * rotary_half)
        .map(|index| (index as f32 * 0.013).sin())
        .collect();
    let mut past_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * INITIAL_PAST_LENGTH * head_width)
        .map(|index| mixed_scale_value(index, 0x6411))
        .collect();
    let mut past_value: Vec<f32> = (0..past_key.len())
        .map(|index| mixed_scale_value(index, 0x6422))
        .collect();

    for step in 0..DECODE_STEPS {
        let past_length = INITIAL_PAST_LENGTH + step;
        let total_length = past_length + 1;
        let query: Vec<f32> = (0..QUERY_HEAD_COUNT * head_width)
            .map(|index| mixed_scale_value(index, 0x6433 + step as u64))
            .collect();
        let current_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * head_width)
            .map(|index| mixed_scale_value(index, 0x6444 + step as u64))
            .collect();
        let current_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * head_width)
            .map(|index| mixed_scale_value(index, 0x6455 + step as u64))
            .collect();
        let query_rotated = reference_rope_bsh_geometry(
            &query,
            1,
            QUERY_HEAD_COUNT,
            head_width,
            rotary_dimension,
            &[past_length],
            &cosine,
            &sine,
        );
        let current_key_rotated = bsh_to_bnsh_geometry(
            &reference_rope_bsh_geometry(
                &current_key,
                1,
                KEY_VALUE_HEAD_COUNT,
                head_width,
                rotary_dimension,
                &[past_length],
                &cosine,
                &sine,
            ),
            1,
            KEY_VALUE_HEAD_COUNT,
            head_width,
        );
        let current_value_bnsh =
            bsh_to_bnsh_geometry(&current_value, 1, KEY_VALUE_HEAD_COUNT, head_width);
        let mut expected_key = vec![0.0; KEY_VALUE_HEAD_COUNT * total_length * head_width];
        let mut expected_value = expected_key.clone();
        for head in 0..KEY_VALUE_HEAD_COUNT {
            let past_source = head * past_length * head_width;
            let present_destination = head * total_length * head_width;
            let past_elements = past_length * head_width;
            expected_key[present_destination..present_destination + past_elements]
                .copy_from_slice(&past_key[past_source..past_source + past_elements]);
            expected_value[present_destination..present_destination + past_elements]
                .copy_from_slice(&past_value[past_source..past_source + past_elements]);
            expected_key[present_destination + past_elements
                ..present_destination + past_elements + head_width]
                .copy_from_slice(&current_key_rotated[head * head_width..(head + 1) * head_width]);
            expected_value[present_destination + past_elements
                ..present_destination + past_elements + head_width]
                .copy_from_slice(&current_value_bnsh[head * head_width..(head + 1) * head_width]);
        }
        let expected_output = reference_with_geometry(
            &query_rotated,
            &expected_key,
            &expected_value,
            1,
            total_length,
            past_length,
            QUERY_HEAD_COUNT,
            KEY_VALUE_HEAD_COUNT,
            head_width,
            None,
        );

        let mut output = Owned::zeros_f32(&[1, 1, QUERY_HEAD_COUNT * head_width]);
        let mut present_key =
            Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, total_length, head_width]);
        let mut present_value =
            Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, total_length, head_width]);
        gqa_kernel_with_heads(
            QUERY_HEAD_COUNT as i64,
            KEY_VALUE_HEAD_COUNT as i64,
            &[("do_rotary", Attribute::Int(1))],
        )
        .execute(
            &[
                Owned::f32(&[1, 1, QUERY_HEAD_COUNT * head_width], &query).view(),
                Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * head_width], &current_key).view(),
                Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * head_width], &current_value).view(),
                Owned::f32(
                    &[1, KEY_VALUE_HEAD_COUNT, past_length, head_width],
                    &past_key,
                )
                .view(),
                Owned::f32(
                    &[1, KEY_VALUE_HEAD_COUNT, past_length, head_width],
                    &past_value,
                )
                .view(),
                Owned::i32(&[1], &[past_length as i32]).view(),
                Owned::i32(&[], &[total_length as i32]).view(),
                Owned::f32(&[MAX_SEQUENCE_LENGTH, rotary_half], &cosine).view(),
                Owned::f32(&[MAX_SEQUENCE_LENGTH, rotary_half], &sine).view(),
            ],
            &mut [
                output.view_mut(),
                present_key.view_mut(),
                present_value.view_mut(),
            ],
        )
        .unwrap();

        close(&present_key.to_f32(), &expected_key);
        close(&present_value.to_f32(), &expected_value);
        close(&output.to_f32(), &expected_output);
        past_key = expected_key;
        past_value = expected_value;
    }
}

/// Materialize an f16 cache as the pre-`eedbf93` decode path did before
/// copying its dense f32 result into `present`.
fn old_full_widen_f16(bits: &[u16]) -> Vec<f32> {
    bits.iter()
        .map(|&bits| half::f16::from_bits(bits).to_f32())
        .collect()
}

fn assert_f32_bits_eq(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{label}[{index}]: {actual:?} != {expected:?}"
        );
    }
}

fn rotary_tensor(batch: usize, heads: usize, seq: usize, dim: usize, seed: f32) -> Bhsd {
    Bhsd {
        data: (0..batch * heads * seq * dim)
            .map(|index| seed + index as f32 * 0.03125)
            .collect(),
        batch,
        heads,
        seq,
        dim,
    }
}

fn assert_bounded_rotary_matches_full_widen_bitwise(
    cos_view: TensorView,
    sin_view: TensorView,
    positions: &[usize],
    batch: usize,
    seq: usize,
    label: &str,
) {
    let half = cos_view.shape[1];
    let cache_rows = cos_view.shape[0];
    let rows_needed = positions.iter().copied().max().unwrap() + 1;
    let full_cos = to_dense_f32_widen("test", &cos_view).unwrap().into_owned();
    let full_sin = to_dense_f32_widen("test", &sin_view).unwrap().into_owned();
    let bounded_cos = widen_rotary_prefix("test", &cos_view, rows_needed, half).unwrap();
    let bounded_sin = widen_rotary_prefix("test", &sin_view, rows_needed, half).unwrap();

    for (tensor_label, heads, seed) in [("query", 2, 0.25), ("key", 1, -0.75)] {
        let mut full = rotary_tensor(batch, heads, seq, half * 2, seed);
        let mut bounded = rotary_tensor(batch, heads, seq, half * 2, seed);
        rotate(
            &mut full,
            &full_cos,
            &full_sin,
            cache_rows,
            half * 2,
            positions,
            false,
        )
        .unwrap();
        rotate(
            &mut bounded,
            &bounded_cos,
            &bounded_sin,
            rows_needed,
            half * 2,
            positions,
            false,
        )
        .unwrap();
        assert_f32_bits_eq(
            &bounded.data,
            &full.data,
            &format!("{label} {tensor_label} bounded rotary"),
        );
    }
}

// ── In-place persistent KV (present==past device binding) ────────────────
//
// These tests exercise the append-only fast path that fires when the
// executor aliases each `present` output onto its `past` input at full
// physical capacity (the CPU analogue of the CUDA in-place KV cache). They
// construct that aliasing directly with raw pointers — exactly as the
// executor does under `run_with_device_bindings` — and prove byte-for-byte
// parity with the ordinary copy path, correct fallback when NOT aliased, and
// correctness across the prefill→decode boundary.

use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut};
use nxrt_ir::compute_contiguous_strides;

const IP_NUM_HEADS: usize = 4;
const IP_KV_HEADS: usize = 2;
const IP_DIM: usize = 2;

fn raw_gqa_kernel(local_window_size: i64, do_rotary: bool) -> GroupQueryAttentionKernel {
    GroupQueryAttentionKernel {
        num_heads: IP_NUM_HEADS,
        kv_num_heads: IP_KV_HEADS,
        scale: None,
        do_rotary,
        rotary_interleaved: false,
        local_window_size,
        softcap: 0.0,
    }
}

/// Build a `[1, KV, capacity, DIM]` BNSH capacity buffer, filling the first
/// `past` sequence rows of each head from `past_data` (laid out
/// `[1, KV, past, DIM]`) and every capacity row beyond `past` with `tail`.
fn build_capacity_buffer(capacity: usize, past: usize, past_data: &[f32], tail: f32) -> Vec<f32> {
    let mut buf = vec![tail; IP_KV_HEADS * capacity * IP_DIM];
    for h in 0..IP_KV_HEADS {
        for s in 0..past {
            for x in 0..IP_DIM {
                buf[(h * capacity + s) * IP_DIM + x] = past_data[(h * past + s) * IP_DIM + x];
            }
        }
    }
    buf
}

/// Extract the valid `[0, total)` sequence prefix of every head from a
/// `[1, KV, capacity, DIM]` buffer, yielding a dense `[1, KV, total, DIM]`.
fn head_prefix(buf: &[f32], capacity: usize, total: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(IP_KV_HEADS * total * IP_DIM);
    for h in 0..IP_KV_HEADS {
        for s in 0..total {
            for x in 0..IP_DIM {
                out.push(buf[(h * capacity + s) * IP_DIM + x]);
            }
        }
    }
    out
}

/// Run one step through the copy path: a distinct `[1, KV, past, DIM]` past
/// input and freshly-allocated present outputs. Returns
/// `(attention_output, present_key, present_value)` with the present caches
/// densely shaped `[1, KV, total, DIM]`.
#[allow(clippy::too_many_arguments)]
fn run_copy_step(
    kernel: &dyn Kernel,
    past: usize,
    total: usize,
    q_seq: usize,
    query: &[f32],
    cur_k: &[f32],
    cur_v: &[f32],
    past_key: &[f32],
    past_value: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut out = Owned::zeros_f32(&[1, q_seq, IP_NUM_HEADS * IP_DIM]);
    let mut pk = Owned::zeros_f32(&[1, IP_KV_HEADS, total, IP_DIM]);
    let mut pv = Owned::zeros_f32(&[1, IP_KV_HEADS, total, IP_DIM]);
    let past_k_owned = Owned::f32(&[1, IP_KV_HEADS, past, IP_DIM], past_key);
    let past_v_owned = Owned::f32(&[1, IP_KV_HEADS, past, IP_DIM], past_value);
    kernel
        .execute(
            &[
                Owned::f32(&[1, q_seq, IP_NUM_HEADS * IP_DIM], query).view(),
                Owned::f32(&[1, q_seq, IP_KV_HEADS * IP_DIM], cur_k).view(),
                Owned::f32(&[1, q_seq, IP_KV_HEADS * IP_DIM], cur_v).view(),
                past_k_owned.view(),
                past_v_owned.view(),
                Owned::i32(&[1], &[(total - 1) as i32]).view(),
                Owned::i32(&[], &[total as i32]).view(),
            ],
            &mut [out.view_mut(), pk.view_mut(), pv.view_mut()],
        )
        .unwrap();
    (out.to_f32(), pk.to_f32(), pv.to_f32())
}

/// Run one step through the in-place path: `kbuf`/`vbuf` are a
/// `[1, KV, capacity, DIM]` buffer whose `[0, past)` rows already hold the
/// past cache. The current step's K/V is appended in place and the buffers
/// are mutated; returns the attention output.
#[allow(clippy::too_many_arguments)]
fn run_inplace_step(
    kernel: &dyn Kernel,
    capacity: usize,
    total: usize,
    q_seq: usize,
    query: &[f32],
    cur_k: &[f32],
    cur_v: &[f32],
    kbuf: &mut [f32],
    vbuf: &mut [f32],
) -> Vec<f32> {
    let kv_shape = [1usize, IP_KV_HEADS, capacity, IP_DIM];
    let kv_strides = compute_contiguous_strides(&kv_shape)
        .expect("fixture shape has representable contiguous strides");
    let k_ptr = kbuf.as_mut_ptr();
    let v_ptr = vbuf.as_mut_ptr();
    let query_owned = Owned::f32(&[1, q_seq, IP_NUM_HEADS * IP_DIM], query);
    let ck = Owned::f32(&[1, q_seq, IP_KV_HEADS * IP_DIM], cur_k);
    let cv = Owned::f32(&[1, q_seq, IP_KV_HEADS * IP_DIM], cur_v);
    let seqlens = Owned::i32(&[1], &[(total - 1) as i32]);
    let tsl = Owned::i32(&[], &[total as i32]);
    let mut out = Owned::zeros_f32(&[1, q_seq, IP_NUM_HEADS * IP_DIM]);
    // Past inputs (const) and present outputs (mut) intentionally alias the
    // same capacity buffers — this is the structural signal the kernel gates
    // on. Raw pointers mirror the executor's device-binding wiring.
    let past_k_view = TensorView::new(
        DevicePtr(k_ptr as *const std::ffi::c_void),
        DataType::Float32,
        &kv_shape,
        &kv_strides,
        nxrt_ir::DeviceId::cpu(),
    );
    let past_v_view = TensorView::new(
        DevicePtr(v_ptr as *const std::ffi::c_void),
        DataType::Float32,
        &kv_shape,
        &kv_strides,
        nxrt_ir::DeviceId::cpu(),
    );
    let present_k = TensorMut::new(
        DevicePtrMut(k_ptr as *mut std::ffi::c_void),
        DataType::Float32,
        &kv_shape,
        &kv_strides,
        nxrt_ir::DeviceId::cpu(),
    );
    let present_v = TensorMut::new(
        DevicePtrMut(v_ptr as *mut std::ffi::c_void),
        DataType::Float32,
        &kv_shape,
        &kv_strides,
        nxrt_ir::DeviceId::cpu(),
    );
    kernel
        .execute(
            &[
                query_owned.view(),
                ck.view(),
                cv.view(),
                past_k_view,
                past_v_view,
                seqlens.view(),
                tsl.view(),
            ],
            &mut [out.view_mut(), present_k, present_v],
        )
        .unwrap();
    out.to_f32()
}

/// Half-precision analogue of [`build_capacity_buffer`]: a
/// `[1, KV, capacity, DIM]` cache in `f16`/`bf16` bit patterns.
fn build_capacity_buffer_half(
    kind: HalfKv,
    capacity: usize,
    past: usize,
    past_data: &[f32],
    tail: f32,
) -> Vec<u16> {
    let dense = build_capacity_buffer(capacity, past, past_data, tail);
    let mut bits = vec![0u16; dense.len()];
    kind.narrow_into(&dense, &mut bits);
    bits
}

/// Widen the valid `[0, total)` prefix of every head out of a half-precision
/// capacity buffer, yielding a dense f32 `[1, KV, total, DIM]`.
fn head_prefix_half(kind: HalfKv, bits: &[u16], capacity: usize, total: usize) -> Vec<f32> {
    let mut dense = vec![0.0f32; bits.len()];
    kind.widen_into(bits, &mut dense);
    head_prefix(&dense, capacity, total)
}

/// Half-precision analogue of [`run_inplace_step`]: `kbuf`/`vbuf` are the
/// aliased `[1, KV, capacity, DIM]` `f16`/`bf16` cache. Query and the current
/// K/V stay `f32` so the test isolates the cache encoding from the activation
/// encoding; the kernel accepts the mix because the append gate reads only
/// the past/present dtypes.
#[allow(clippy::too_many_arguments)]
fn run_inplace_half_step(
    kernel: &dyn Kernel,
    kind: HalfKv,
    capacity: usize,
    total: usize,
    q_seq: usize,
    query: &[f32],
    cur_k: &[f32],
    cur_v: &[f32],
    kbuf: &mut [u16],
    vbuf: &mut [u16],
) -> Vec<f32> {
    let kv_shape = [1usize, IP_KV_HEADS, capacity, IP_DIM];
    let kv_strides = compute_contiguous_strides(&kv_shape)
        .expect("fixture shape has representable contiguous strides");
    let k_ptr = kbuf.as_mut_ptr() as *mut std::ffi::c_void;
    let v_ptr = vbuf.as_mut_ptr() as *mut std::ffi::c_void;
    let dt = kind.dtype();
    let cpu = nxrt_ir::DeviceId::cpu();
    let query_owned = Owned::f32(&[1, q_seq, IP_NUM_HEADS * IP_DIM], query);
    let ck = Owned::f32(&[1, q_seq, IP_KV_HEADS * IP_DIM], cur_k);
    let cv = Owned::f32(&[1, q_seq, IP_KV_HEADS * IP_DIM], cur_v);
    let seqlens = Owned::i32(&[1], &[(total - 1) as i32]);
    let tsl = Owned::i32(&[], &[total as i32]);
    let mut out = Owned::zeros_f32(&[1, q_seq, IP_NUM_HEADS * IP_DIM]);
    // Past inputs and present outputs intentionally alias the same capacity
    // buffers — the structural signal `detect_inplace_kv_half` gates on.
    kernel
        .execute(
            &[
                query_owned.view(),
                ck.view(),
                cv.view(),
                TensorView::new(DevicePtr(k_ptr), dt, &kv_shape, &kv_strides, cpu),
                TensorView::new(DevicePtr(v_ptr), dt, &kv_shape, &kv_strides, cpu),
                seqlens.view(),
                tsl.view(),
            ],
            &mut [
                out.view_mut(),
                TensorMut::new(DevicePtrMut(k_ptr), dt, &kv_shape, &kv_strides, cpu),
                TensorMut::new(DevicePtrMut(v_ptr), dt, &kv_shape, &kv_strides, cpu),
            ],
        )
        .unwrap();
    out.to_f32()
}

/// Every value the half-cache tests feed the cache is an integer or a dyadic fraction
/// small enough to be exact in BOTH `f16` (11-bit mantissa) and `bf16`
/// (8-bit mantissa). That is deliberate: it makes the half-cache parity
/// assertion *exact* rather than tolerance-based, so a real rounding
/// regression in the append path cannot hide inside an epsilon.
fn half_decode_matches_copy_path(kind: HalfKv) {
    let kernel = gqa_kernel(&[]);
    let past = 3usize;
    let total = 4usize;
    let capacity = 9usize; // spare capacity beyond the attended window
    let query = vec![0.5, -0.5, 1., 0., 0.25, 1., -1., 0.75];
    let past_k = vec![1., 0., 0., 1., 2., -1., 10., 0., 0., 10., 5., 5.];
    let past_v = vec![1., 2., 3., 4., 5., 6., 10., 20., 30., 40., 50., 60.];
    let cur_k = vec![0.5, 0.5, 7., 7.];
    let cur_v = vec![7., 8., 70., 80.];

    let (copy_out, copy_pk, copy_pv) = run_copy_step(
        kernel.as_ref(),
        past,
        total,
        1,
        &query,
        &cur_k,
        &cur_v,
        &past_k,
        &past_v,
    );

    let mut kbuf = build_capacity_buffer_half(kind, capacity, past, &past_k, f32::NAN);
    let mut vbuf = build_capacity_buffer_half(kind, capacity, past, &past_v, f32::NAN);
    let before = present_inplace_half_count();
    let half_out = run_inplace_half_step(
        kernel.as_ref(),
        kind,
        capacity,
        total,
        1,
        &query,
        &cur_k,
        &cur_v,
        &mut kbuf,
        &mut vbuf,
    );
    assert!(
        present_inplace_half_count() > before,
        "{kind:?} aliased cache must take the append path, not the owned-scratch fall-back"
    );

    assert_eq!(
        half_out, copy_out,
        "{kind:?} append-path attention output must match the copy path exactly"
    );
    assert_eq!(
        head_prefix_half(kind, &kbuf, capacity, total),
        copy_pk,
        "{kind:?} appended present_key prefix must match the copy path"
    );
    assert_eq!(
        head_prefix_half(kind, &vbuf, capacity, total),
        copy_pv,
        "{kind:?} appended present_value prefix must match the copy path"
    );
}

/// Build a `TensorView` over `bits` for the `PastCache::from_cache`
/// classification tests below. `shape`/`strides` are borrowed by the view,
/// so the caller owns them.
fn half_cache_view<'a>(
    bits: &'a [u16],
    dtype: nxrt_ir::DataType,
    shape: &'a [usize],
    strides: &'a [i64],
) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(bits.as_ptr() as *const std::ffi::c_void),
        dtype,
        shape,
        strides,
        nxrt_ir::DeviceId::cpu(),
    )
}

/// Row-major strides for a 4D cache shape.
fn cache_strides(shape: &[usize]) -> [i64; 4] {
    [
        (shape[1] * shape[2] * shape[3]) as i64,
        (shape[2] * shape[3]) as i64,
        shape[3] as i64,
        1,
    ]
}

/// Batch > 1 with **ragged** `seqlens_k`, and a chunked prefill where the
/// step appends a multi-token span on top of an existing history.
///
/// These two shapes exercise the only arithmetic in `append_and_widen_half`
/// that `batch = 1, q_seq = 1` leaves untested: the per-row
/// `b = row_index / kv_num_heads` fan-out into a `past_lengths[b]` that
/// differs between rows, and a `cur.seq > 1` append offset. A row-indexing
/// slip would corrupt one batch row's cache with another's tokens while
/// leaving every existing test green, so it is pinned explicitly.
///
/// Both are checked against the copy path, which computes the same answer
/// through completely separate code (`fill_present` + the generic output
/// narrow). Values are exact in `f16` and `bf16`, so the comparison is
/// `assert_eq!`, not a tolerance.
#[allow(clippy::too_many_arguments)]
fn half_ragged_case(
    kind: HalfKv,
    batch: usize,
    capacity: usize,
    q_seq: usize,
    totals: &[i32],
    past_extent: usize,
) {
    let kernel = gqa_kernel(&[]);
    let cpu = nxrt_ir::DeviceId::cpu();
    let dt = kind.dtype();
    // The ONNX contract is `total_sequence_length == max(seqlens_k) + 1`
    // regardless of `q_seq`; the kernel derives `past_len` as
    // `total - k.seq` internally.
    let seqlens: Vec<i32> = totals.iter().map(|t| t - 1).collect();
    let total_max = *totals.iter().max().unwrap() as usize;
    let cache_dim = IP_DIM;
    let rows = batch * IP_KV_HEADS;

    // Deterministic, half-exact values: small integers scaled by a dyadic
    // fraction stay exact in both an 11-bit and an 8-bit mantissa.
    let vals = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + seed * 13) % 17) as f32 - 8.0) * 0.5)
            .collect()
    };
    let query = vals(batch * q_seq * IP_NUM_HEADS * cache_dim, 1);
    let cur_k = vals(batch * q_seq * IP_KV_HEADS * cache_dim, 2);
    let cur_v = vals(batch * q_seq * IP_KV_HEADS * cache_dim, 3);
    let past_k = vals(rows * past_extent * cache_dim, 4);
    let past_v = vals(rows * past_extent * cache_dim, 5);

    // --- copy arm: distinct f32 past and present, the reference path. ---
    let present_seq = past_extent.max(total_max);
    let mut copy_out = Owned::zeros_f32(&[batch, q_seq, IP_NUM_HEADS * cache_dim]);
    let mut copy_pk = Owned::zeros_f32(&[batch, IP_KV_HEADS, present_seq, cache_dim]);
    let mut copy_pv = Owned::zeros_f32(&[batch, IP_KV_HEADS, present_seq, cache_dim]);
    let q_owned = Owned::f32(&[batch, q_seq, IP_NUM_HEADS * cache_dim], &query);
    let ck = Owned::f32(&[batch, q_seq, IP_KV_HEADS * cache_dim], &cur_k);
    let cv = Owned::f32(&[batch, q_seq, IP_KV_HEADS * cache_dim], &cur_v);
    let pk32 = Owned::f32(&[batch, IP_KV_HEADS, past_extent, cache_dim], &past_k);
    let pv32 = Owned::f32(&[batch, IP_KV_HEADS, past_extent, cache_dim], &past_v);
    let sl = Owned::i32(&[batch], &seqlens);
    let tsl = Owned::i32(&[], &[total_max as i32]);
    kernel
        .execute(
            &[
                q_owned.view(),
                ck.view(),
                cv.view(),
                pk32.view(),
                pv32.view(),
                sl.view(),
                tsl.view(),
            ],
            &mut [copy_out.view_mut(), copy_pk.view_mut(), copy_pv.view_mut()],
        )
        .unwrap();
    let (copy_out, copy_pk, copy_pv) = (copy_out.to_f32(), copy_pk.to_f32(), copy_pv.to_f32());

    // --- append arm: one half capacity buffer bound as past AND present. ---
    let cap_elems = rows * capacity * cache_dim;
    let mut dense = vec![0.0f32; cap_elems];
    let mut dense_v = vec![0.0f32; cap_elems];
    for row in 0..rows {
        for s in 0..past_extent.min(capacity) {
            for x in 0..cache_dim {
                dense[(row * capacity + s) * cache_dim + x] =
                    past_k[(row * past_extent + s) * cache_dim + x];
                dense_v[(row * capacity + s) * cache_dim + x] =
                    past_v[(row * past_extent + s) * cache_dim + x];
            }
        }
    }
    let mut kbuf = vec![0u16; cap_elems];
    let mut vbuf = vec![0u16; cap_elems];
    kind.narrow_into(&dense, &mut kbuf);
    kind.narrow_into(&dense_v, &mut vbuf);

    let cap_shape = [batch, IP_KV_HEADS, capacity, cache_dim];
    let cap_strides = compute_contiguous_strides(&cap_shape)
        .expect("fixture shape has representable contiguous strides");
    let kp = kbuf.as_mut_ptr() as *mut std::ffi::c_void;
    let vp = vbuf.as_mut_ptr() as *mut std::ffi::c_void;
    let mut half_out = Owned::zeros_f32(&[batch, q_seq, IP_NUM_HEADS * cache_dim]);
    let before = present_inplace_half_count();
    kernel
        .execute(
            &[
                q_owned.view(),
                ck.view(),
                cv.view(),
                TensorView::new(DevicePtr(kp), dt, &cap_shape, &cap_strides, cpu),
                TensorView::new(DevicePtr(vp), dt, &cap_shape, &cap_strides, cpu),
                sl.view(),
                tsl.view(),
            ],
            &mut [
                half_out.view_mut(),
                TensorMut::new(DevicePtrMut(kp), dt, &cap_shape, &cap_strides, cpu),
                TensorMut::new(DevicePtrMut(vp), dt, &cap_shape, &cap_strides, cpu),
            ],
        )
        .unwrap();
    assert!(
        present_inplace_half_count() > before,
        "{kind:?} batch={batch} q_seq={q_seq}: the append path must fire"
    );
    assert_eq!(
        half_out.to_f32(),
        copy_out,
        "{kind:?} batch={batch} q_seq={q_seq}: attention output must match the copy path"
    );

    // Compare each row's own valid prefix: the two arms use different row
    // strides (capacity vs present_seq), so a flat compare would be wrong.
    let mut widened = vec![0.0f32; cap_elems];
    let mut widened_v = vec![0.0f32; cap_elems];
    kind.widen_into(&kbuf, &mut widened);
    kind.widen_into(&vbuf, &mut widened_v);
    for row in 0..rows {
        let b = row / IP_KV_HEADS;
        let valid = totals[b] as usize * cache_dim;
        for (name, got, want) in [("key", &widened, &copy_pk), ("value", &widened_v, &copy_pv)] {
            assert_eq!(
                &got[row * capacity * cache_dim..row * capacity * cache_dim + valid],
                &want[row * present_seq * cache_dim..row * present_seq * cache_dim + valid],
                "{kind:?} batch={batch} q_seq={q_seq}: appended present_{name} row {row} \
                     (batch {b}, valid {} tokens) must match the copy path",
                totals[b]
            );
        }
    }
}

/// Shared fixture for the direct-present tests: one decode step over a past
/// cache of `past_len` rows held in a buffer of `capacity` rows.
struct PresentCase {
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    past_key: Vec<f32>,
    past_value: Vec<f32>,
    seqlens_k: Vec<i32>,
    total: i32,
    q_shape: [usize; 3],
    kv_shape: [usize; 3],
    past_shape: [usize; 4],
    present_shape: [usize; 4],
    out_shape: [usize; 3],
}

impl PresentCase {
    fn new(
        batch: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        past_len: usize,
        capacity: usize,
    ) -> Self {
        let total = past_len + 1;
        let make = |n: usize, salt: u64| -> Vec<f32> {
            (0..n).map(|i| mixed_scale_value(i, salt)).collect()
        };
        Self {
            query: make(batch * heads * dim, 0x11),
            key: make(batch * kv_heads * dim, 0x22),
            value: make(batch * kv_heads * dim, 0x33),
            past_key: make(batch * kv_heads * capacity * dim, 0x44),
            past_value: make(batch * kv_heads * capacity * dim, 0x55),
            seqlens_k: vec![(total - 1) as i32; batch],
            total: total as i32,
            q_shape: [batch, 1, heads * dim],
            kv_shape: [batch, 1, kv_heads * dim],
            past_shape: [batch, kv_heads, capacity, dim],
            present_shape: [batch, kv_heads, capacity.max(total), dim],
            out_shape: [batch, 1, heads * dim],
        }
    }

    /// Same geometry, but each batch carries its own `seqlens_k`, so the
    /// attended prefix and the zeroed tail differ from row to row.
    fn with_seqlens(
        heads: usize,
        kv_heads: usize,
        dim: usize,
        capacity: usize,
        seqlens: &[i32],
    ) -> Self {
        let batch = seqlens.len();
        let total = seqlens.iter().copied().max().unwrap_or(0) + 1;
        let mut case = Self::new(batch, heads, kv_heads, dim, total as usize - 1, capacity);
        case.seqlens_k = seqlens.to_vec();
        case.total = total;
        case
    }

    fn run(&self, kernel: &dyn Kernel) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut out = Owned::zeros_f32(&self.out_shape);
        let mut present_key = Owned::zeros_f32(&self.present_shape);
        let mut present_value = Owned::zeros_f32(&self.present_shape);
        kernel
            .execute(
                &[
                    Owned::f32(&self.q_shape, &self.query).view(),
                    Owned::f32(&self.kv_shape, &self.key).view(),
                    Owned::f32(&self.kv_shape, &self.value).view(),
                    Owned::f32(&self.past_shape, &self.past_key).view(),
                    Owned::f32(&self.past_shape, &self.past_value).view(),
                    Owned::i32(&[self.seqlens_k.len()], &self.seqlens_k).view(),
                    Owned::i32(&[], &[self.total]).view(),
                ],
                &mut [
                    out.view_mut(),
                    present_key.view_mut(),
                    present_value.view_mut(),
                ],
            )
            .unwrap();
        (out.to_f32(), present_key.to_f32(), present_value.to_f32())
    }
}

mod decode;
mod direct;
mod geometry;
mod grouped;
mod half_cache;
mod ragged;
mod rotary;
mod widening;
