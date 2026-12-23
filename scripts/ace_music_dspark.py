"""DSpark feature-cache, parallel proposal and conditional scoring graphs."""

import math
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
from onnxscript import GraphBuilder

if __package__:
    from . import export_precision, onnx_verify
    from .onnx_projections import OPSET
else:
    import export_precision
    import onnx_verify
    from onnx_projections import OPSET


def target_taps(config, layout, depth):
    """Resolve logical residual visits without collapsing repeated physical layers."""
    if len(layout) != 3 or any(type(n) is not int or n <= 0 for n in (*layout, depth)):
        raise ValueError(f"Expected positive prelude/core/coda lengths and depth, got {layout}, {depth}")
    pre, core, post = layout
    total = pre + core * depth + post
    base = config.get("target_layer_ids")
    by_depth = config.get("target_layer_ids_by_depth")
    if by_depth is None and config.get("num_target_layers") != total:
        raise ValueError(f"Draft checkpoint must declare taps for {total} target visits")
    ids = base if by_depth is None else by_depth.get(str(depth))
    if (not isinstance(ids, list) or not ids or not isinstance(base, list)
            or len(ids) != len(base) or any(type(i) is not int or not 0 <= i < total for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError(f"Invalid target_layer_ids for depth {depth} and {total} visits: {ids}")
    visits = [("prelude", 0, pre), *(("recurrent", i, core) for i in range(depth)), ("coda", 0, post)]
    ports = [
        (stage, run, "hidden" if stage == "recurrent" and local == size - 1 else f"tap.{local}")
        for stage, run, size in visits for local in range(size)
    ]
    return [ports[i] for i in ids]


def export_graphs(
    out, config, taps, music_ids, max_pos, tensor, *, sample=None, sample_history=None, draft_width=None,
    stop_rows=(), stop_sample=None, music_only_proposals=False,
):
    """The tensor callback returns source views, including contiguous vocabulary slices.

    A proposal sampler must declare how many preceding tokens it reads.
    The callback receives a window-local index and matching random draws.
    Set music_only_proposals when anchors and sampled IDs are restricted to
    music_ids and stop_rows. Standalone block and condition accept any ID.
    """
    if sample is not None and (type(sample_history) is not int or sample_history < 0):
        raise ValueError(f"Set sample_history to the sampler's nonnegative lookback, got {sample_history}")
    if bool(stop_rows) != (stop_sample is not None) or (stop_rows and sample is None):
        raise ValueError("Supply a proposal sampler and a terminal sampler with its stop rows")
    if any(type(i) is not int or not 0 <= i < music_ids.start for i in stop_rows) or (
        list(stop_rows) != sorted(set(stop_rows))
    ):
        raise ValueError("DSpark stop rows must be distinct, sorted token IDs below the music codebook")
    # The drafter declares its own RMSNorm convention, independent of the target.
    model_type = config.get("model_type")
    if model_type not in ("qwen3", "qwen3_5"):
        raise ValueError(
            f"Unknown DSpark model_type={model_type!r}. Supply the drafter config "
            "with qwen3 (direct RMSNorm scales) or qwen3_5 (offset scales)."
        )
    offset_norm = model_type == "qwen3_5"
    width = config["hidden_size"]
    heads, kv, dim = (config[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    layers = config["num_hidden_layers"]
    rank = config["markov_rank"]
    block = config["block_size"]
    vocab = config["vocab_size"]
    mid = config["intermediate_size"]
    mask = config["mask_token_id"]
    eps = config["rms_norm_eps"]
    rope = config["rope_parameters"]
    theta = rope["rope_theta"]
    if (any(type(x) is not int or x <= 0 for x in (width, heads, kv, dim, layers, rank, block, vocab, mid, max_pos))
            or heads % kv or dim % 2 or type(mask) is not int or not 0 <= mask < vocab
            or not math.isfinite(eps) or eps <= 0 or not math.isfinite(theta) or theta <= 0
            or not 0 <= music_ids.start < music_ids.stop <= vocab or music_ids.step not in (None, 1)):
        raise ValueError("Check DSpark head counts, even rotary width, epsilon, mask ID and music vocabulary")
    if (config.get("enable_qwen35_gated_q_proj")
            or (offset_norm and rope.get("partial_rotary_factor", 1.0) != 1.0)
            or config["hidden_act"] != "silu" or config["attention_bias"] or config.get("use_sliding_window")
            or config["markov_head_type"] != "vanilla" or rope["rope_type"] != "default"
            or config["layer_types"] != ["full_attention"] * layers):
        raise ValueError("DSpark needs ungated full attention, full-width default RoPE, SwiGLU and a vanilla Markov head")

    if draft_width is not None:
        if type(draft_width) is not int or not 1 <= draft_width <= block:
            raise ValueError(f"Choose a draft width between 1 and {block}, got {draft_width}")
        # Only the anchor contributes K/V. Removing trailing mask queries
        # cannot change the receptive field of any retained query.
        block = draft_width

    dtype = tensor("fc.weight", None).dtype
    if dtype not in (ir.DataType.FLOAT, ir.DataType.FLOAT16, ir.DataType.BFLOAT16):
        raise ValueError(f"Expected a floating DSpark checkpoint, got {dtype}")
    scores = music_ids.stop - music_ids.start
    angles = np.outer(np.arange(max_pos, dtype=np.float32),
                      theta ** (-np.arange(0, dim, 2, dtype=np.float32) / dim))

    # Evaluate the trigonometry in FP32, then store generated literals in the
    # consumer dtype once for all graphs. Checkpoint views stay untouched.
    tables = tuple(ir.tensor(fn(angles).astype(dtype.numpy(), copy=False)) for fn in (np.cos, np.sin))
    unit = ir.tensor(np.asarray(1.0, dtype=dtype.numpy()))

    def build(name):
        graph = ir.Graph([], [], nodes=[], opset_imports={"": OPSET}, name=name)
        gb = GraphBuilder(graph)
        op = gb.op
        # Keep the fixed-duration head and TopK geometry unchanged.
        # Only eligible logits will reach the sampler, in token-ID order.
        terminals = stop_rows if name == "stop_draft_propose" else ()

        def weight(key, shape, rows=None, *, alias=None):
            port = alias or key
            if port in graph.initializers:
                return graph.initializers[port]
            data = tensor(key, rows)
            if tuple(data.shape) != tuple(shape) or data.dtype != dtype:
                raise ValueError(f"{key} needs {dtype} {shape}, got {data.dtype} {data.shape}")
            value = ir.val(port, const_value=data)
            export_precision.record_source(value, dtype)
            graph.register_initializer(value)
            return value

        def linear(x, key, n, k, rows=None):
            return op.Gemm(x, weight(key + ".weight", (n, k), rows), transB=1)

        def project_scores(x, key, k):
            music = linear(x, key, scores, k, music_ids)
            if not terminals:
                return music
            extra = [
                op.Gemm(x, weight(key + ".weight", (1, k), slice(t, t + 1),
                                  alias=f"{key}.stop.{t}"), transB=1)
                for t in terminals
            ]
            return op.Concat(*extra, music, axis=-1)

        def output(value, port, shape):
            value.type = ir.TensorType(dtype)
            value.shape = ir.Shape(shape)
            gb.add_output(value, port)

        def lookup(key, ids, channels, *, include_mask=False):
            # Keep global token IDs at graph boundaries. A single contiguous
            # source view also covers stop tokens sampled mid-proposal.
            if music_only_proposals and name in ("draft_features", "draft_propose", "stop_draft_propose"):
                first = min((music_ids.start, *stop_rows))
                end = music_ids.stop
                if include_mask:
                    first, end = min(first, mask), max(end, mask + 1)
                table = weight(key, (end - first, channels), slice(first, end))
                return op.Gather(table, op.Sub(ids, [first]) if first else ids)
            return op.Gather(weight(key, (vocab, channels)), ids)

        def condition(previous, base):
            row = lookup("markov_head.markov_w1.weight", previous, rank)
            bias = project_scores(row, "markov_head.markov_w2", rank)
            return op.Add(base, bias)

        def propose_rows(features, anchor):
            logits = project_scores(features, "lm_head", width)
            # Keep the Markov chain and its proposal distributions together.
            index = gb.input("index", dtype=ir.DataType.INT64, shape=[1])
            codes = gb.input("codes", dtype=ir.DataType.INT64, shape=["frames"])
            draws = gb.input("draws", dtype=ir.DataType.FLOAT, shape=["frames"])
            limit = op.Min(op.Sub(op.Sub(op.Shape(codes), index), [1]), [block])
            codes, index, draws = onnx_verify.proposal_window(
                op, codes, index, draws, history=sample_history, width=block,
            )
            sampler = stop_sample if terminals else sample
            previous = anchor
            proposals = []
            masses = []
            supports = []
            for i in range(block):
                row = condition(previous, op.Gather(logits, [i], axis=1))
                if dtype != ir.DataType.FLOAT:
                    row = op.Cast(row, to=ir.DataType.FLOAT)
                previous, codes, support, q = sampler(op, row, codes, op.Add(index, [i]), draws)
                proposals.append(previous)
                masses.append(op.Unsqueeze(q, [0]))
                supports.append(op.Unsqueeze(support, [0]))
            # Include one zero-mass bonus row, even for a shortened last block.
            def with_bonus(values, zero):
                active = op.Slice(op.Concat(*values, axis=0), [0], limit, [0])
                bonus = op.Expand([zero], op.Shape(values[0]))
                return op.Concat(active, bonus, axis=0)

            seq = op.Slice(op.Concat(*proposals, axis=1), [0], limit, [1])
            for value, port, shape in (
                (op.Squeeze(seq, [0]), "proposals", ["draft"]),
                (op.Concat(anchor, seq, axis=1), "input_ids", [1, "sequence"]),
            ):
                value.type = ir.TensorType(ir.DataType.INT64)
                value.shape = ir.Shape(shape)
                gb.add_output(value, port)
            for values, port, zero, kind in (
                (supports, "proposal_ids", 0, ir.DataType.INT64),
                (masses, "proposal_probs", 0.0, ir.DataType.FLOAT),
            ):
                value = with_bonus(values, zero)
                value.type = ir.TensorType(kind)
                value.shape = ir.Shape(["sequence", "support"])
                gb.add_output(value, port)

        # Both resident policies consume one shared transformer session.
        if stop_rows and name in ("draft_propose", "stop_draft_propose"):
            features = gb.input("features", dtype=dtype, shape=[1, block, width])
            anchor = gb.input("anchor", dtype=ir.DataType.INT64, shape=[1, 1])
            propose_rows(features, anchor)
        elif name == "draft_condition":
            previous = gb.input("previous", dtype=ir.DataType.INT64, shape=["batch", 1])
            base = gb.input("base", dtype=dtype, shape=["batch", 1, scores])
            output(condition(previous, base), "logits", ["batch", 1, scores])
        else:
            extend = name == "draft_extend"
            propose = name in ("draft_propose", "draft_features")
            append = name == "draft_append" or extend
            length = "committed" if append else block
            history = {}
            if extend or propose:
                for layer in range(layers):
                    for port in ("key", "value"):
                        key = f"{port}.{layer}"
                        history[key] = gb.input("past." + key, dtype=dtype, shape=[1, kv, "past", dim])
                start = op.Shape(history["key.0"], start=2, end=3)
                count = gb.input("accepted_len", dtype=ir.DataType.INT64, shape=[1]) if extend else [block]
                offsets = op.Range(op.Squeeze(start, [0]), op.Squeeze(op.Add(start, count), [0]), 1)
                # Tail queries beyond the requested score are discarded.
                positions = op.Unsqueeze(op.Min(offsets, [max_pos - 1]) if propose else offsets, [0])
            else:
                positions = gb.input("positions", dtype=ir.DataType.INT64, shape=["batch", length])
            cos, sin = (op.Constant(value=table) for table in tables)
            one = op.Constant(value=unit) if offset_norm else None

            def norm(x, key, size=width):
                scale = weight(key + ".weight", (size,))
                if one is not None:
                    scale = op.Add(scale, one)
                return op.RMSNormalization(x, scale, epsilon=eps)

            if append:
                features = [
                    gb.input(f"{stage}.{run}.{port}", dtype=ir.DataType.FLOAT, shape=["batch", "sequence" if extend else length, width])
                    for stage, run, port in taps
                ]
                if extend:
                    features = [op.Slice(value, [0], count, [1]) for value in features]
                joined = op.Concat(*features, axis=-1) if len(features) > 1 else features[0]
                hidden = linear(op.Cast(joined, to=dtype), "fc", width, width * len(taps))
            else:
                anchor = gb.input("anchor", dtype=ir.DataType.INT64, shape=["batch", 1])
                ids = anchor
                if block > 1:
                    masks = op.Expand([mask], op.Concat(op.Shape(anchor, start=0, end=1), [block-1], axis=0))
                    ids = op.Concat(anchor, masks, axis=1)
                hidden = lookup("embed_tokens.weight", ids, width, include_mask=True)
                key_positions = op.Slice(positions, [0], [1], [1])
            hidden = norm(hidden, "hidden_norm")
            for layer in range(layers):
                prefix = f"layers.{layer}."
                attn = prefix + "self_attn."
                x = norm(hidden, prefix + "input_layernorm")
                # Non-anchor slots are queries only. Their KV never enters the cache.
                source = x if append else op.Slice(x, [0], [1], [1])

                def project(data, port, count, pos):
                    value = linear(data, attn + port + "_proj", count * dim, width)
                    value = op.Reshape(value, [0, 0, count, dim])
                    if port != "v":
                        value = norm(value, attn + port + "_norm", dim)
                    value = op.Transpose(value, perm=[0, 2, 1, 3])
                    return value if port == "v" else op.RotaryEmbedding(value, cos, sin, pos)

                key_pos = positions if append else key_positions
                k = project(source, "k", kv, key_pos)
                v = project(source, "v", kv, key_pos)
                if append:
                    for port, delta in (("key", k), ("value", v)):
                        key = f"{port}.{layer}"
                        if extend:
                            delta = op.Concat(history[key], delta, axis=2)
                        output(delta, key, ["batch", kv, "total" if extend else length, dim])
                    continue

                def with_history(port, value):
                    key = f"{port}.{layer}"
                    past = history[key] if propose else gb.input(key, dtype=dtype, shape=["batch", kv, "past", dim])
                    return op.Concat(past, value, axis=2)

                q = project(x, "q", heads, positions)
                context = op.Attention(q, with_history("key", k), with_history("value", v))
                context = op.Reshape(op.Transpose(context, perm=[0, 2, 1, 3]), [0, 0, heads * dim])
                hidden = op.Add(hidden, linear(context, attn + "o_proj", width, heads * dim))
                x = norm(hidden, prefix + "post_attention_layernorm")
                gate = linear(x, prefix + "mlp.gate_proj", mid, width)
                up = linear(x, prefix + "mlp.up_proj", mid, width)
                hidden = op.Add(hidden, linear(op.SwiGLU(gate, up), prefix + "mlp.down_proj", width, mid))
            if not append:
                features = norm(hidden, "norm")
                if name == "draft_features":
                    output(features, "features", [1, block, width])
                elif propose:
                    propose_rows(features, anchor)
                else:
                    output(project_scores(features, "lm_head", width), "base_logits", ["batch", block, scores])

        path = Path(out) / (name + ".onnx")
        export_precision.save_model(ir.Model(graph, ir_version=14), path)
        onnx.checker.check_model(str(path), full_check=True)

    for name in ("draft_append", "draft_block", "draft_condition"):
        build(name)
    if sample is not None:
        build("draft_propose")
        if stop_rows:
            build("draft_features")
            build("stop_draft_propose")
        build("draft_extend")
