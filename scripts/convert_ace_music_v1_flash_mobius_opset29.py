#!/usr/bin/env python3
"""Convert real ACE-Music/ACE-Music-V1-Flash weights to ONNX IR 14 / opset 29 using onnxruntime/mobius.

Builds all real components from the downloaded Hugging Face checkpoint:
  - lm_prelude.onnx           (Qwen3.5 layers 0..8 + embed + orthoinj write & init_state)
  - lm_recurrent_block.onnx   (orthoinj boundary + shared Qwen3.5 layers 8..16, invoked 2x/token)
  - lm_coda.onnx              (Qwen3.5 layers 16..24 + OffsetRMSNorm + tied music-code projection)
  - prompt_encoder.onnx       (24-layer causal Qwen3.5-1024 text tower)
  - lyrics_encoder.onnx       (24-layer causal Qwen3.5-1024 lyrics tower)
  - dit_prepare.onnx          (ODE-invariant projections, embeddings, silence tail)
  - dit_step.onnx             (FlowText2Music + 24-layer bidirectional Qwen3.5-2048 + layers 18..23 refiner)
  - audio_decoder.onnx        (EAR-VAE2 SpecDecoder + exact 4096-pt centered Hann iSTFT -> 48kHz stereo PCM)
  - inference_metadata.yaml   (default caption-to-audio workflow and named audio renderer)

All models use pure standard ONNX domain "" at IR 14 / opset 29 (including standard
opset-29 LinearAttention, CausalConvWithState, Attention, RotaryEmbedding, RMSNormalization).
Install onnxruntime/mobius in the Python environment before running this script.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
import torch
from onnx_ir import tensor_adapters
from onnxscript import GraphBuilder, OpBuilder, nn

from mobius._build_context import build_context
from mobius._configs import ArchitectureConfig
from mobius._execution_providers import EpCapabilities
from mobius._flags import override_flags
from mobius.components._attention import Qwen35Attention, _apply_attention
from mobius.components._rms_norm import OffsetRMSNorm
from mobius.components._rotary_embedding import (  # noqa: E402
    _get_cos_sin_cache,
    _get_default_inv_freq,
    apply_rotary_pos_emb,
    get_rotary_pos_emb,
)
from mobius.models.qwen35 import Qwen35DecoderLayer

if __package__:
    from . import ace_music_dspark, ace_music_generation, export_precision, safetensor_export
    from .onnx_projections import (
        OPSET, keep_native_state_precision, remove_identity_casts, use_gated_activations,
        use_half_attention_cache, use_linear_gemm, use_optional_state_inputs,
    )
    from .onnx_affine import AffineMatrix, lower_affine_matrices
    from .onnx_verify import prefix_commit
    from .safetensor_export import map_safetensors
else:
    import ace_music_dspark, ace_music_generation, export_precision, safetensor_export
    from onnx_projections import (
        OPSET, keep_native_state_precision, remove_identity_casts, use_gated_activations,
        use_half_attention_cache, use_linear_gemm, use_optional_state_inputs,
    )
    from onnx_affine import AffineMatrix, lower_affine_matrices
    from onnx_verify import prefix_commit
    from safetensor_export import map_safetensors

IR_VERSION = 14
STANDARD_OPSET29_CAPS = EpCapabilities(name="standard_opset29", supports_fused_moe=False)


# ---------------------------------------------------------------------------
# Opset-29 graph normalization & external-data serialization
# ---------------------------------------------------------------------------


def _normalize_to_standard_opset29(model: ir.Model) -> ir.Model:
    """Promote mobius-emitted contrib ops to pure standard ONNX opset 29.

    - Rewrites `com.microsoft::CausalConvWithState` -> standard `""` opset 29.
    - Strips `v_num_heads` from standard `LinearAttention` when q==kv==v (matching ONNX 1.24.0 schema).
    - Sets IR version 14 and opset_imports = {"": 29}.
    - Use Gemm-29 for both orientations of rank-two projection weights.
    """
    graph = model.graph
    for node in list(graph):
        if node.op_type == "CausalConvWithState" and node.domain == "com.microsoft":
            node.domain = ""
            node.version = OPSET
        elif node.op_type == "LinearAttention":
            node.domain = ""
            node.version = OPSET
            if "v_num_heads" in node.attributes:
                q_h = node.attributes["q_num_heads"].as_int()
                kv_h = node.attributes["kv_num_heads"].as_int()
                v_h = node.attributes["v_num_heads"].as_int()
                if q_h == kv_h == v_h:
                    del node.attributes["v_num_heads"]

    graph.opset_imports.clear()
    graph.opset_imports[""] = OPSET
    use_optional_state_inputs(graph)
    use_linear_gemm(graph)
    use_gated_activations(graph)
    model.ir_version = IR_VERSION
    return model


def _source_tensor(name: str, source: torch.Tensor | AffineMatrix):
    if isinstance(source, AffineMatrix):
        return source.logical_tensor(name)
    if source.is_meta:
        return safetensor_export.external_tensor(name, source)
    return tensor_adapters.TorchTensor(source.detach().cpu().contiguous(), name=name)


def _initializer(gb: GraphBuilder, name: str, source: torch.Tensor | AffineMatrix) -> ir.Value:
    source, perm = (source, None) if isinstance(source, AffineMatrix) else safetensor_export.contiguous_view(source)
    tensor = _source_tensor(name, source)
    value = ir.val(name, const_value=tensor)
    export_precision.record_source(value, tensor_adapters.from_torch_dtype(source.dtype))
    if isinstance(source, AffineMatrix):
        value.meta["affine_matrix"] = source
    gb.graph.register_initializer(value)
    return gb.op.Transpose(value, perm=perm) if perm else value


def _linear(gb: GraphBuilder, x: ir.Value, name: str, weight: torch.Tensor | AffineMatrix, bias: torch.Tensor | None = None) -> ir.Value:
    """Project through logical [N,K] weights using their original file order."""
    stored, perm = (weight, None) if isinstance(weight, AffineMatrix) else safetensor_export.contiguous_view(weight)
    if len(stored.shape) != 2:
        raise ValueError(f"{name}.weight has shape {tuple(weight.shape)}, expected a rank-two Linear weight [N,K]")
    w = _initializer(gb, f"{name}.weight", stored)
    trans_b = int(perm is None)
    if bias is None:
        return gb.op.Gemm(x, w, transB=trans_b)
    b = _initializer(gb, f"{name}.bias", bias)
    if bias.dtype == weight.dtype:
        return gb.op.Gemm(x, w, b, transB=trans_b)
    # A mixed-precision bias needs its own activation precision boundary.
    return gb.op.Add(gb.op.Gemm(x, w, transB=trans_b), b)


def _match_weight_operands(graph: ir.Graph) -> None:
    """Keep FP32 workflow boundaries. Cast activations, never the checkpoint matrices."""
    # GraphBuilder inferred intermediate types before the activation boundaries
    # existed. Let ONNX re-infer them, preserving public state and I/O contracts.
    for node in graph:
        for output in node.outputs:
            if not output.is_graph_output() and output.dtype in (ir.DataType.BFLOAT16, ir.DataType.FLOAT16):
                output.type = None
                output.shape = None
    # Cache conversions by SSA value and target dtype. A direct low-precision
    # consumer may also read the original port behind a generated FP32 boundary.
    casts = {}
    restores = []
    native = {v for v in graph.initializers.values() if "checkpoint_dtype" in v.meta}
    for node in list(graph):
        if node.op_type == "Transpose" and node.inputs[0] in native:
            node.outputs[0].dtype = node.inputs[0].dtype
            native.add(node.outputs[0])
            continue
        weights = [
            value for value in node.inputs if value in native
            and value.dtype in (ir.DataType.BFLOAT16, ir.DataType.FLOAT16)
        ]
        if not weights or node.op_type == "Cast":
            continue
        dtype = weights[0].dtype
        # Only the data port of a gather/slice is floating. Attention's mask and
        # sequence length have independent types. CastLike already selects its type.
        if node.op_type in ("Gather", "Slice", "Transpose", "Exp", "Softplus"):
            ports = ()
        elif node.op_type == "CastLike":
            if node.inputs[1] not in weights:
                continue
            ports = ()
        elif node.op_type == "Attention":
            ports = (0, 1, 2)
        elif node.op_type in ("Add", "Mul", "MatMul", "Gemm", "Conv", "ConvTranspose", "CausalConvWithState", "Concat"):
            ports = range(len(node.inputs))
        else:
            raise ValueError(
                f"{node.op_type} consumes {weights[0].name} ({dtype}). "
                "Declare the operator's native data ports before exporting."
            )
        for index in ports:
            value = node.inputs[index]
            if value is None or (value in native and value.dtype == dtype):
                continue
            if value in native or value.is_initializer():
                # Scalar literals such as the offset in OffsetRMSNorm are generated
                # by the builder. Never reconcile two different source weights.
                if value in native or value.const_value.size != 1:
                    raise ValueError(
                        f"{node.op_type} weights {weights[0].name} ({dtype}) and "
                        f"{value.name} ({value.dtype}) need matching types. "
                        "Use a mixed-type operator or compatible checkpoint."
                    )
            if (value, dtype) not in casts:
                cast = ir.node("Cast", [value], {"to": int(dtype)})
                graph.insert_before(node, cast)
                casts[value, dtype] = cast.outputs[0]
            node.replace_input_with(index, casts[value, dtype])
        for output in node.outputs:
            if not output.uses() and not output.is_graph_output():
                continue
            name = output.name
            output.name = f"{name}_native"
            output.type = ir.TensorType(dtype)
            restored = ir.val(name, dtype=ir.DataType.FLOAT, shape=output.shape)
            output.replace_all_uses_with(restored, replace_graph_outputs=True)
            restore = ir.node("Cast", [output], {"to": int(ir.DataType.FLOAT)}, outputs=[restored])
            graph.insert_after(node, restore)
            casts[restored, dtype] = output
            restores.append(restore)
    for restore in restores:
        value = restore.outputs[0]
        if not value.uses() and not value.is_graph_output():
            graph.remove(restore, safe=True)


def _save_model_external(model: ir.Model, path: Path, *, check: bool = True, state_pairs=(), verify=False) -> None:
    """Keep checkpoint references and inline only the generated constants."""
    _normalize_to_standard_opset29(model)
    _match_weight_operands(model.graph)
    remove_identity_casts(model.graph)
    lower_affine_matrices(model.graph)
    if state_pairs:
        keep_native_state_precision(model.graph, state_pairs)
        use_half_attention_cache(model.graph, state_pairs)
    if verify:
        by_name = {value.name: value for value in model.graph.outputs}
        commit = prefix_commit(model.graph, [(past, by_name[name]) for past, name in state_pairs])
        commit_path = path.with_name("commit_" + path.name.removeprefix("verify_"))
        export_precision.save_model(commit, commit_path)
        onnx.checker.check_model(str(commit_path), full_check=True)
    export_precision.save_model(model, path)
    if check:
        # Validate ONNX graph structure & opset 29 schema via onnx.checker on file path.
        onnx.checker.check_model(str(path), full_check=True)


def _bind_module_weights(
    module: nn.Module,
    state: dict[str, torch.Tensor | AffineMatrix],
    *,
    prefix: str = "",
) -> None:
    """Populate `onnxscript.nn.Parameter` values on `module` from `state`."""
    missing = []
    for name, param in module.named_parameters():
        full_key = f"{prefix}{name}"
        if full_key not in state:
            if param.const_value is not None:
                continue
            missing.append(full_key)
            continue
        tensor = _source_tensor(full_key, state[full_key])
        if isinstance(state[full_key], AffineMatrix):
            if tuple(param.shape) != state[full_key].shape:
                raise ValueError(f"{full_key}: expected {param.shape}, got {state[full_key].shape}")
            param.meta["affine_matrix"] = state[full_key]
        param.name = full_key
        param.type = ir.TensorType(tensor.dtype)
        param.shape = tensor.shape
        param.const_value = tensor
        export_precision.record_source(param, tensor_adapters.from_torch_dtype(state[full_key].dtype))
    if missing:
        raise KeyError(f"Missing {len(missing)} weights (first 8: {missing[:8]})")


def _register_module_params(gb: GraphBuilder, module: nn.Module) -> None:
    """Ensure every bound Parameter on `module` is registered as a graph initializer."""
    for _, param in module.named_parameters():
        if param.name not in gb.graph.initializers:
            gb.graph.register_initializer(param)


def _qwen35_arch_config(spec: dict, *, max_pos: int = 4096) -> ArchitectureConfig:
    """Build a mobius `ArchitectureConfig` from an ACE-Music Qwen3.5 JSON spec."""
    rope_params = spec.get("rope_parameters") or {}
    num_layers = int(spec["num_hidden_layers"])
    layer_types = spec.get("layer_types") or [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)
    ]
    return ArchitectureConfig(
        hidden_size=int(spec["hidden_size"]),
        intermediate_size=int(spec["intermediate_size"]),
        num_attention_heads=int(spec["num_attention_heads"]),
        num_key_value_heads=int(spec["num_key_value_heads"]),
        head_dim=int(spec["head_dim"]),
        num_hidden_layers=num_layers,
        vocab_size=int(spec.get("vocab_size", 248320)),
        max_position_embeddings=max_pos,
        rms_norm_eps=float(spec.get("rms_norm_eps", 1e-6)),
        rope_theta=float(rope_params.get("rope_theta", 10_000_000.0)),
        partial_rotary_factor=float(
            rope_params.get("partial_rotary_factor", spec.get("partial_rotary_factor", 0.25))
        ),
        rope_interleave=False,
        hidden_act="silu",
        attn_qkv_bias=False,
        attn_o_bias=False,
        tie_word_embeddings=bool(spec.get("tie_word_embeddings", True)),
        dtype=ir.DataType.FLOAT,
        layer_types=layer_types,
        linear_num_key_heads=int(spec["linear_num_key_heads"]),
        linear_num_value_heads=int(spec["linear_num_value_heads"]),
        linear_key_head_dim=int(spec["linear_key_head_dim"]),
        linear_value_head_dim=int(spec["linear_value_head_dim"]),
        linear_conv_kernel_dim=int(spec.get("linear_conv_kernel_dim", 4)),
        mamba_ssm_dtype=ir.DataType.FLOAT,
    )


def _make_rope_caches(config: ArchitectureConfig, max_pos: int) -> tuple[ir.Value, ir.Value]:
    inv_freq = _get_default_inv_freq(config)
    cos_np, sin_np = _get_cos_sin_cache(max_pos, inv_freq)
    cos_v = ir.val(
        name="rope_cos_cache",
        type=ir.TensorType(ir.DataType.FLOAT),
        shape=ir.Shape(cos_np.shape),
        const_value=ir.tensor(cos_np, name="rope_cos_cache"),
    )
    sin_v = ir.val(
        name="rope_sin_cache",
        type=ir.TensorType(ir.DataType.FLOAT),
        shape=ir.Shape(sin_np.shape),
        const_value=ir.tensor(sin_np, name="rope_sin_cache"),
    )
    return cos_v, sin_v


def _start_builder(name: str) -> tuple[GraphBuilder, OpBuilder]:
    graph = ir.Graph([], [], nodes=[], opset_imports={"": OPSET}, name=name)
    gb = GraphBuilder(graph)
    return gb, gb.op


def _add_input(gb: GraphBuilder, name: str, dtype: ir.DataType, shape: list[int | str]) -> ir.Value:
    return gb.input(name, dtype=dtype, shape=ir.Shape(shape))


def _finish_model(gb: GraphBuilder, outputs: list[ir.Value]) -> ir.Model:
    for out in outputs:
        gb.add_output(out, out.name)
    return ir.Model(gb.graph, ir_version=IR_VERSION)


# ---------------------------------------------------------------------------
# 1. Audio Decoder: EAR-VAE2 SpecDecoder + exact 4096-pt centered Hann iSTFT
# ---------------------------------------------------------------------------


def _build_istft_basis(n_fft: int = 4096, hop_length: int = 480) -> tuple[np.ndarray, np.ndarray]:
    """Build exact ConvTranspose1d synthesis kernel [4098, 1, 4096] & Hann^2 envelope [1, 1, 4096].

    Matches `torch.istft(..., center=True, onesided=True, window=torch.hann_window(4096))`:
      x_frame[n] = (1/N) * [X[0] + (-1)^n X[N/2] + 2 * sum_{k=1}^{N/2-1} (Re(X[k]) cos(2pi k n/N) - Im(X[k]) sin(2pi k n/N))]
    multiplied by the periodic Hann window `w[n]`.
    """
    n_bins = n_fft // 2 + 1  # 2049
    window = torch.hann_window(n_fft, periodic=True, dtype=torch.float64).numpy()
    n = np.arange(n_fft, dtype=np.float64)[None, :]  # [1, 4096]
    k = np.arange(n_bins, dtype=np.float64)[:, None]  # [2049, 1]
    angles = 2.0 * np.pi * k * n / n_fft  # [2049, 4096]

    scale = np.full((n_bins, 1), 2.0 / n_fft, dtype=np.float64)
    scale[0, 0] = 1.0 / n_fft
    scale[-1, 0] = 1.0 / n_fft

    cos_basis = np.cos(angles) * scale * window[None, :]  # [2049, 4096]
    sin_basis = -np.sin(angles) * scale * window[None, :]  # [2049, 4096]
    # Zero out imaginary DC & Nyquist components explicitly.
    sin_basis[0, :] = 0.0
    sin_basis[-1, :] = 0.0

    # Weight layout for ConvTranspose1d: [in_channels=4098, out_channels=1, kernel_size=4096]
    synth_w = np.concatenate([cos_basis, sin_basis], axis=0)[:, None, :].astype(np.float32)
    win_sq = (window * window)[None, None, :].astype(np.float32)  # [1, 1, 4096]
    return synth_w, win_sq


def export_audio_decoder(snapshot: Path, out_dir: Path) -> Path:
    """Export real EAR-VAE2 SpecDecoder + exact centered 4096-pt Hann iSTFT to opset 29."""
    print("[1/5] Exporting audio_decoder.onnx (EAR-VAE2 + 4096-pt iSTFT, opset 29)...")
    dec_dir = snapshot / "decoder"
    cfg = json.loads((dec_dir / "config.json").read_text())
    c0 = int(cfg["width"])  # 128
    n_fft = int(cfg.get("fft_size", 4096))
    hop = int(cfg.get("hop_size", 480))
    spl = int(cfg.get("samples_per_latent", 1920))

    w = map_safetensors(dec_dir / "weights.safetensors", destination=out_dir / "decoder.safetensors")

    gb, op = _start_builder("ace_music_audio_decoder")

    def const_init(name: str, arr: np.ndarray | torch.Tensor) -> ir.Value:
        if name in gb.graph.initializers:
            return gb.graph.initializers[name]
        if isinstance(arr, np.ndarray):
            arr = torch.from_numpy(np.ascontiguousarray(arr))
        return _initializer(gb, name, arr)

    def snake1d(x: ir.Value, prefix: str) -> ir.Value:
        a = const_init(f"{prefix}.alpha", w[f"{prefix}.alpha"].reshape(1, -1, 1))
        ib = const_init(f"{prefix}.inv_beta", w[f"{prefix}.inverse_beta"].reshape(1, -1, 1))
        s = op.Sin(op.Mul(x, a))
        return op.Add(x, op.Mul(op.Mul(s, s), ib))

    def snake2d(x: ir.Value, prefix: str) -> ir.Value:
        a = const_init(f"{prefix}.alpha", w[f"{prefix}.alpha"].reshape(1, 1, 1, -1))
        ib = const_init(f"{prefix}.inv_beta", w[f"{prefix}.inverse_beta"].reshape(1, 1, 1, -1))
        s = op.Sin(op.Mul(x, a))
        return op.Add(x, op.Mul(op.Mul(s, s), ib))

    def conv1d_1x1(x: ir.Value, prefix: str) -> ir.Value:
        # Weights are [out_c, in_c] -> reshape to [out_c, in_c, 1]
        wt = const_init(f"{prefix}.weight", w[f"{prefix}.weight"][:, :, None])
        b = const_init(f"{prefix}.bias", w[f"{prefix}.bias"])
        return op.Conv(x, wt, b, kernel_shape=[1])

    def decoder_block(x: ir.Value, prefix: str, stride: tuple[int, int], has_shortcut: bool) -> ir.Value:
        ts, fs = stride
        # Shortcut path
        if has_shortcut:
            # 1x1 projection: saved as [out_c, in_c] -> [out_c, in_c, 1, 1]
            pw = const_init(f"{prefix}.projection.weight", w[f"{prefix}.projection.weight"][:, :, None, None])
            pb = const_init(f"{prefix}.projection.bias", w[f"{prefix}.projection.bias"])
            shortcut = op.Conv(x, pw, pb, kernel_shape=[1, 1])
        else:
            shortcut = x
        if stride != (1, 1):
            scales = const_init(f"{prefix}.resize_scales", np.array([1.0, 1.0, float(ts), float(fs)], dtype=np.float32))
            shortcut = op.Resize(shortcut, None, scales, mode="nearest")

        # Main path: act -> conv1(3x3, pad=1) -> act -> transposed_conv
        h = snake2d(x, f"{prefix}.act")
        # Saved conv2d weight is OHWI -> permute(0, 3, 1, 2) = OIHW
        c1w = const_init(f"{prefix}.conv1.weight", w[f"{prefix}.conv1.weight"].permute(0, 3, 1, 2))
        c1b = const_init(f"{prefix}.conv1.bias", w[f"{prefix}.conv1.bias"])
        h = op.Conv(h, c1w, c1b, kernel_shape=[3, 3], pads=[1, 1, 1, 1])

        h = snake2d(h, f"{prefix}.act")
        kt, kf = max(3, 2 * ts), max(3, 2 * fs)
        pt, pf = (kt - ts) // 2, (kf - fs) // 2
        # Saved ConvTranspose2d weight is [out_c, kt, kf, in_c] -> permute(3, 0, 1, 2) = [in_c, out_c, kt, kf]
        tcw = const_init(
            f"{prefix}.transposed_conv.weight",
            w[f"{prefix}.transposed_conv.weight"].permute(3, 0, 1, 2),
        )
        tcb = const_init(f"{prefix}.transposed_conv.bias", w[f"{prefix}.transposed_conv.bias"])
        h = op.ConvTranspose(h, tcw, tcb, kernel_shape=[kt, kf], strides=[ts, fs], pads=[pt, pf, pt, pf])

        # Guard against any off-by-one size drift (identical to audio_decoder_model.py).
        # Because kt = max(3, 2*s), pad = (kt - s)//2:
        #   when s=1: kt=3, pad=1 -> out = (in-1)*1 + 3 - 2 = in (exact!)
        #   when s=2: kt=4, pad=1 -> out = (in-1)*2 + 4 - 2 = 2*in (exact!)
        #   when s=4: kt=8, pad=2 -> out = (in-1)*4 + 8 - 4 = 4*in (exact!)
        return op.Add(h, shortcut)

    # Input: latent [1, frames, 128]
    latent_in = _add_input(gb, "latent", ir.DataType.FLOAT, ["batch", "frames", 128])
    b_dim = op.Shape(latent_in, start=0, end=1)
    t_dim = op.Shape(latent_in, start=1, end=2)

    # features = latent.transpose(1, 2) -> [B, 128, T]
    feat = op.Transpose(latent_in, perm=[0, 2, 1])

    # Bottleneck1D: shortcut(x) + conv2(act2(conv1(act(x))))
    bn_short = conv1d_1x1(feat, "bottleneck_block.shortcut")
    bn_h = snake1d(feat, "bottleneck_block.act")
    bn_h = conv1d_1x1(bn_h, "bottleneck_block.conv1")
    bn_h = snake1d(bn_h, "bottleneck_block.act2")
    bn_h = conv1d_1x1(bn_h, "bottleneck_block.conv2")
    z = op.Add(bn_h, bn_short)  # [B, 64*C0, T]

    # z.reshape(B, 8*C0, 8, T).permute(0, 1, 3, 2) -> [B, 8*C0, T, 8]
    z = op.Reshape(z, op.Concat(b_dim, op.Constant(value_ints=[8 * c0, 8]), t_dim, axis=0))
    z = op.Transpose(z, perm=[0, 1, 3, 2])
    z = decoder_block(z, "pre_split_block", (1, 1), has_shortcut=True)  # [B, 16*C0, T, 8]

    # Split stereo channels and stack along batch axis -> [2*B, 8*C0, T, 8]
    z_l, z_r = op.Split(z, num_outputs=2, axis=1, _outputs=2)
    z_lr = op.Concat(z_l, z_r, axis=0)

    specs = [
        (0, (2, 2), True),
        (1, (2, 2), True),
        (2, (1, 2), True),
        (3, (1, 2), True),
        (4, (1, 4), True),
        (5, (1, 2), True),
        (6, (1, 2), True),
    ]
    for idx, stride, has_sc in specs:
        z_lr = decoder_block(z_lr, f"decoder_stream.{idx}", stride, has_shortcut=has_sc)

    # output_conv: 7x7 pad=3, saved as OHWI [2, 7, 7, C0] -> OIHW [2, C0, 7, 7]
    ocw = const_init("output_conv.weight", w["output_conv.weight"].permute(0, 3, 1, 2))
    ocb = const_init("output_conv.bias", w["output_conv.bias"])
    stereo_spec = op.Conv(z_lr, ocw, ocb, kernel_shape=[7, 7], pads=[3, 3, 3, 3])  # [2*B, 2, T_stft, 2048]

    # Transpose to [2*B, 2, 2048, T_stft], pad Nyquist bin to 2049, reshape to [2*B, 4098, T_stft]
    stereo_spec = op.Transpose(stereo_spec, perm=[0, 1, 3, 2])
    stereo_spec = op.Pad(
        stereo_spec,
        op.Constant(value_ints=[0, 0, 0, 0, 0, 0, 1, 0]),
        op.Constant(value_float=0.0),
    )  # [2*B, 2, 2049, T_stft]
    t_stft = op.Shape(stereo_spec, start=3, end=4)
    two_b = op.Shape(stereo_spec, start=0, end=1)
    spec_flat = op.Reshape(
        stereo_spec,
        op.Concat(two_b, op.Constant(value_ints=[2 * (n_fft // 2 + 1)]), t_stft, axis=0),
    )  # [2*B, 4098, T_stft]

    # Exact centered 4096-pt Hann iSTFT via two ConvTranspose1d nodes
    synth_w_np, win_sq_np = _build_istft_basis(n_fft=n_fft, hop_length=hop)
    synth_w = const_init("istft.synth_weight", synth_w_np)
    win_sq = const_init("istft.win_sq", win_sq_np)

    raw_wav = op.ConvTranspose(spec_flat, synth_w, kernel_shape=[n_fft], strides=[hop])  # [2*B, 1, L_full]
    ones_frames = op.ConstantOfShape(
        op.Concat(op.Constant(value_ints=[1, 1]), t_stft, axis=0),
        value=ir.tensor(np.array([1.0], dtype=np.float32)),
    )
    env = op.ConvTranspose(ones_frames, win_sq, kernel_shape=[n_fft], strides=[hop])  # [1, 1, L_full]

    # Trim n_fft//2 from start and take exact `frames * samples_per_latent` samples
    orig_len = op.Mul(t_dim, op.Constant(value_ints=[spl]))
    start_idx = op.Constant(value_ints=[n_fft // 2])
    end_idx = op.Add(start_idx, orig_len)
    axis2 = op.Constant(value_ints=[2])
    raw_trimmed = op.Slice(raw_wav, start_idx, end_idx, axis2)
    env_trimmed = op.Slice(env, start_idx, end_idx, axis2)
    wav_2b = op.Div(raw_trimmed, op.Add(env_trimmed, op.Constant(value_float=1e-11)))  # [2*B, 1, samples]

    # Reshape [2*B, 1, samples] -> [B, 2, samples] (works for B=1 cleanly; general via Split+Concat)
    wav_l, wav_r = op.Split(wav_2b, num_outputs=2, axis=0, _outputs=2)
    pcm = op.Concat(wav_l, wav_r, axis=1)  # [B, 2, samples]
    pcm.name = "pcm"
    pcm.type = ir.TensorType(ir.DataType.FLOAT)
    pcm.shape = ir.Shape(["batch", 2, "audio_samples"])

    model = _finish_model(gb, [pcm])
    out_path = out_dir / "audio_decoder.onnx"
    _save_model_external(model, out_path, check=True)
    print(f"  saved {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# 2. Text & Lyrics Encoders (24-layer causal Qwen3.5-1024 via mobius)
# ---------------------------------------------------------------------------


def export_text_encoder(
    dit_tensors: dict[str, torch.Tensor],
    dit_cfg: dict,
    prefix: str,
    out_path: Path,
    *,
    max_pos: int = ace_music_generation.TEXT_POSITIONS,
) -> Path:
    """Export prompt_encoder or lyrics_encoder (24-layer causal Qwen3.5-1024) via mobius."""
    print(f"  Exporting {out_path.name} (24-layer causal Qwen3.5-1024 via mobius, opset 29)...")
    arch = _qwen35_arch_config(dit_cfg["text_tower"], max_pos=max_pos)

    with override_flags(experimental_opset29=True), build_context(STANDARD_OPSET29_CAPS, ir.DataType.FLOAT):
        layers = [Qwen35DecoderLayer(arch, layer_idx=i) for i in range(arch.num_hidden_layers)]
        final_norm = OffsetRMSNorm(arch.hidden_size, eps=arch.rms_norm_eps)
        for i, layer in enumerate(layers):
            _bind_module_weights(layer, dit_tensors, prefix=f"{prefix}.transformer.layers.{i}.")
        _bind_module_weights(final_norm, dit_tensors, prefix=f"{prefix}.norm.")

        gb, op = _start_builder(f"ace_music_{prefix}")
        for layer in layers:
            _register_module_params(gb, layer)
        _register_module_params(gb, final_norm)
        cos_cache, sin_cache = _make_rope_caches(arch, max_pos=max_pos)
        gb.graph.register_initializer(cos_cache)
        gb.graph.register_initializer(sin_cache)

        embed_name = f"{prefix}.embed_tokens.weight"
        embed_val = _initializer(gb, embed_name, dit_tensors[embed_name])

        input_ids = _add_input(gb, "input_ids", ir.DataType.INT64, ["batch", "text_seq"])
        seq_len = op.Squeeze(op.Shape(input_ids, start=1, end=2), op.Constant(value_ints=[0]))
        pos_1d = op.Range(op.Constant(value_int=0), seq_len, op.Constant(value_int=1))
        pos_ids = op.Unsqueeze(pos_1d, op.Constant(value_ints=[0]))
        pos_emb = get_rotary_pos_emb(op, pos_ids, cos_cache, sin_cache)

        h = op.Gather(embed_val, input_ids, axis=0)
        for layer in layers:
            # No padding in batch=1 text encoder -> attention_bias=None lets Attention(is_causal=1) run directly.
            h, _ = layer(op, h, None, pos_emb, None)
        h = final_norm(op, h)
        h.name = "hidden"
        h.type = ir.TensorType(ir.DataType.FLOAT)
        h.shape = ir.Shape(["batch", "text_seq", arch.hidden_size])

        model = _finish_model(gb, [h])
    _save_model_external(model, out_path, check=True)
    print(f"  saved {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# 3. DiT: dit_prepare.onnx + dit_step.onnx (bidirectional Qwen3.5-2048 + refiner)
# ---------------------------------------------------------------------------


def export_dit_prepare(dit_tensors: dict[str, torch.Tensor], out_dir: Path, *, max_frames: int = 1024) -> Path:
    """Export ODE-invariant DiT window preparation (runs once per window)."""
    print("[3a/5] Exporting dit_prepare.onnx (opset 29)...")
    gb, op = _start_builder("ace_music_dit_prepare")

    def linear(x: ir.Value, key: str, *, has_bias: bool = True) -> ir.Value:
        bias = dit_tensors[f"{key}.bias"] if has_bias else None
        return _linear(gb, x, key, dit_tensors[f"{key}.weight"], bias)

    prompt_in = _add_input(gb, "prompt_h", ir.DataType.FLOAT, [1, "prompt_len", 1024])
    lyric_in = _add_input(gb, "lyric_h", ir.DataType.FLOAT, [1, "lyric_len", 1024])
    music_tokens = _add_input(gb, "music_tokens", ir.DataType.INT64, ["frames"])

    # prefix_h = [prompt_proj(prompt), lyric_proj(lyric), null_token]
    p_h = linear(prompt_in, "model.prompt_proj")
    l_h = linear(lyric_in, "model.lyric_proj")
    null_tok = _initializer(gb, "model.vocal_ref_encoder.null_token", dit_tensors["model.vocal_ref_encoder.null_token"])
    prefix_h = op.Concat(p_h, l_h, null_tok, axis=1)

    # music_h = ace_music_token_proj(ace_music_token_embed(music_tokens))
    tok_emb_tbl = _initializer(
        gb,
        "model.embeddings.ace_music_token_embed.weight",
        dit_tensors["model.embeddings.ace_music_token_embed.weight"],
    )
    music_emb = op.Gather(tok_emb_tbl, music_tokens, axis=0)
    music_h = linear(music_emb, "model.embeddings.ace_music_token_proj", has_bias=False)

    # static_tail = [src_proj(silence[:frames]), mask_embed(ones), time_embed(marks)]
    frames = op.Shape(music_tokens, start=0, end=1)
    frames_s = op.Squeeze(frames, op.Constant(value_ints=[0]))
    silence_tbl = _initializer(gb, "silence_latents", dit_tensors["silence_latents"][0, :max_frames])
    source = op.Slice(silence_tbl, op.Constant(value_ints=[0]), frames, op.Constant(value_ints=[0]))
    src_emb = linear(source, "model.src_proj")

    mask_tbl = _initializer(gb, "model.embeddings.mask_embed.weight", dit_tensors["model.embeddings.mask_embed.weight"])
    ones_idx = op.ConstantOfShape(frames, value=ir.tensor(np.array([1], dtype=np.int64)))
    mask_emb = op.Gather(mask_tbl, ones_idx, axis=0)

    time_tbl = _initializer(gb, "model.embeddings.time_embed.weight", dit_tensors["model.embeddings.time_embed.weight"])
    time_max = int(dit_tensors["model.embeddings.time_embed.weight"].shape[0]) - 1
    pos = op.Range(op.Constant(value_int=0), frames_s, op.Constant(value_int=1))
    c5 = op.Constant(value_int=5)
    rem = op.Mod(pos, c5)
    is_mark = op.Equal(rem, op.Constant(value_int=0))
    mark_val = op.Clip(
        op.Add(op.Div(pos, c5), op.Constant(value_int=1)),
        op.Constant(value_int=0),
        op.Constant(value_int=time_max),
    )
    marks = op.Where(is_mark, mark_val, op.Constant(value_int=0))
    time_emb = op.Gather(time_tbl, marks, axis=0)

    static_tail = op.Concat(src_emb, mask_emb, time_emb, axis=-1)

    prefix_h.name = "prefix_h"
    prefix_h.type = ir.TensorType(ir.DataType.FLOAT)
    prefix_h.shape = ir.Shape([1, "prefix_len", 2048])

    static_tail.name = "static_tail"
    static_tail.type = ir.TensorType(ir.DataType.FLOAT)
    static_tail.shape = ir.Shape(["frames", 6144])

    music_h.name = "music_h"
    music_h.type = ir.TensorType(ir.DataType.FLOAT)
    music_h.shape = ir.Shape(["frames", 2048])

    model = _finish_model(gb, [prefix_h, static_tail, music_h])
    out_path = out_dir / "dit_prepare.onnx"
    _save_model_external(model, out_path, check=True)
    print(f"  saved {out_path}")
    return out_path


def _dit_full_attn_noncausal(
    op: OpBuilder,
    attn: Qwen35Attention,
    hidden_states: ir.Value,
    pos_emb: tuple[ir.Value, ir.Value],
    *,
    return_query: bool = False,
) -> tuple[ir.Value, ir.Value | None]:
    """Run mobius Qwen35Attention with is_causal=0 (bidirectional DiT), optionally returning rotated Q."""
    q_gate = attn.q_proj(op, hidden_states)
    q_gate = op.Reshape(q_gate, [0, 0, attn.num_attention_heads, attn.head_dim * 2])
    query_states, gate = op.Split(q_gate, num_outputs=2, axis=-1, _outputs=2)
    gate = op.Reshape(gate, [0, 0, -1])

    key_states = attn.k_proj(op, hidden_states)
    value_states = attn.v_proj(op, hidden_states)

    key_states = op.Reshape(key_states, [0, 0, -1, attn.head_dim])
    query_states = attn.q_norm(op, query_states)
    key_states = attn.k_norm(op, key_states)
    query_states = op.Reshape(query_states, [0, 0, -1])
    key_states = op.Reshape(key_states, [0, 0, -1])

    query_states = apply_rotary_pos_emb(
        op,
        x=query_states,
        position_embeddings=pos_emb,
        num_heads=attn.num_attention_heads,
        rotary_embedding_dim=attn.rotary_embedding_dim,
        interleaved=attn._rope_interleave,
    )
    key_states = apply_rotary_pos_emb(
        op,
        x=key_states,
        position_embeddings=pos_emb,
        num_heads=attn.num_key_value_heads,
        rotary_embedding_dim=attn.rotary_embedding_dim,
        interleaved=attn._rope_interleave,
    )

    attn_output, _, _ = _apply_attention(
        op,
        query_states,
        key_states,
        value_states,
        None,
        None,
        None,
        num_attention_heads=attn.num_attention_heads,
        num_key_value_heads=attn.num_key_value_heads,
        scale=attn.scaling,
        is_causal=0,
    )
    attn_output = op.Mul(attn_output, op.Sigmoid(gate))
    attn_output = attn.o_proj(op, attn_output)
    return attn_output, (query_states if return_query else None)


def _dit_gdn_with_query(
    op: OpBuilder,
    gdn,
    hidden_states: ir.Value,
    *,
    return_query: bool = False,
) -> tuple[ir.Value, ir.Value | None]:
    """Run mobius Qwen35GatedDeltaNet and optionally return the post-conv unnormalized Q for refiner."""
    output, conv_state, _ = gdn(op, hidden_states, None, None)
    if not return_query:
        return output, None

    # The recurrent block already projects and convolves all QKV channels.
    # Follow its returned state to the very same depthwise convolution and
    # reuse Q before per-head normalization, including on reversed scans.
    conv = conv_state.producer()
    if (conv is not None and conv.op_type == "CausalConvWithState"
            and conv.domain in ("", "com.microsoft") and len(conv.outputs) == 2 and conv.outputs[1] is conv_state):
        for transpose in conv.outputs[0].consumers():
            if (transpose.domain or transpose.op_type != "Transpose" or "perm" not in transpose.attributes
                    or tuple(transpose.attributes["perm"].as_ints()) != (0, 2, 1)):
                continue
            for split in transpose.outputs[0].consumers():
                if (not split.domain and split.op_type == "Split" and len(split.outputs) == 3
                        and split.inputs[0] is transpose.outputs[0] and "axis" in split.attributes
                        and split.attributes["axis"].as_int() in (-1, 2) and len(split.inputs) == 2):
                    sizes = split.inputs[1].producer()
                    if (sizes is not None and sizes.op_type == "Constant" and "value_ints" in sizes.attributes
                            and tuple(sizes.attributes["value_ints"].as_ints()) == (gdn.key_dim, gdn.key_dim, gdn.value_dim)):
                        return output, split.outputs[0]
    raise ValueError("Expected the GDN state from a CausalConvWithState followed by a QKV "
                     "transpose and split. Check the Mobius GDN layout before exporting the refiner.")


def export_dit_step(dit_tensors: dict[str, torch.Tensor], dit_cfg: dict, out_dir: Path, *, max_pos: int = 2048) -> Path:
    """Export the 24-layer bidirectional FlowText2Music DiT ODE step with layers 18..23 refiner."""
    print("[3b/5] Exporting dit_step.onnx (24-layer bidirectional Qwen3.5-2048 + refiner via mobius, opset 29)...")
    arch = _qwen35_arch_config(dit_cfg["tower"], max_pos=max_pos)
    hidden = arch.hidden_size  # 2048

    with override_flags(experimental_opset29=True), build_context(STANDARD_OPSET29_CAPS, ir.DataType.FLOAT):
        layers = [Qwen35DecoderLayer(arch, layer_idx=i) for i in range(arch.num_hidden_layers)]
        final_norm = OffsetRMSNorm(hidden, eps=arch.rms_norm_eps)
        for i, layer in enumerate(layers):
            _bind_module_weights(layer, dit_tensors, prefix=f"model.transformer.layers.{i}.")
        _bind_module_weights(final_norm, dit_tensors, prefix="model.final_norm.")

        gb, op = _start_builder("ace_music_dit_step")
        for layer in layers:
            _register_module_params(gb, layer)
        _register_module_params(gb, final_norm)
        cos_cache, sin_cache = _make_rope_caches(arch, max_pos=max_pos)
        gb.graph.register_initializer(cos_cache)
        gb.graph.register_initializer(sin_cache)

        def linear_2d(x: ir.Value, w_tensor: torch.Tensor, b_tensor: torch.Tensor | None, name: str) -> ir.Value:
            return _linear(gb, x, name, w_tensor, b_tensor)

        # Inputs
        value_in = _add_input(gb, "value", ir.DataType.FLOAT, ["frames", 128])
        time_in = _add_input(gb, "time", ir.DataType.FLOAT, [1])
        prefix_h = _add_input(gb, "prefix_h", ir.DataType.FLOAT, [1, "prefix_len", hidden])
        static_tail = _add_input(gb, "static_tail", ir.DataType.FLOAT, ["frames", 6144])
        music_h = _add_input(gb, "music_h", ir.DataType.FLOAT, ["frames", hidden])

        # target_emb + patch-1 proj_in + music_h
        target_emb = linear_2d(
            value_in, dit_tensors["model.target_proj.weight"], dit_tensors["model.target_proj.bias"], "target_proj"
        )
        audio_4d = op.Concat(target_emb, static_tail, axis=-1)
        audio_h = op.Add(
            linear_2d(
                audio_4d,
                dit_tensors["model.proj_in.weight"][:, :, 0],
                dit_tensors["model.proj_in.bias"],
                "proj_in",
            ),
            music_h,
        )  # [frames, 2048]

        # TimestepEmbedding(time): sinusoidal [1, 256] -> Linear -> SiLU -> Linear -> [1, 1, 2048]
        half = 128
        freqs_np = np.exp(-math.log(10000.0) * np.arange(0, half, dtype=np.float32) / half)
        freqs = _initializer(gb, "t_embed.freqs", torch.from_numpy(freqs_np[None, :]))
        t_col = op.Unsqueeze(time_in, op.Constant(value_ints=[1]))  # [1, 1]
        angles = op.Mul(t_col, freqs)  # [1, 128]
        t_freq = op.Concat(op.Cos(angles), op.Sin(angles), axis=-1)  # [1, 256]
        t_h = linear_2d(
            t_freq, dit_tensors["model.t_embed.mlp.0.weight"], dit_tensors["model.t_embed.mlp.0.bias"], "t_mlp0"
        )
        t_h = op.Swish(t_h)
        t_h = linear_2d(
            t_h, dit_tensors["model.t_embed.mlp.2.weight"], dit_tensors["model.t_embed.mlp.2.bias"], "t_mlp2"
        )
        time_h = op.Unsqueeze(t_h, op.Constant(value_ints=[1]))  # [1, 1, 2048]

        audio_3d = op.Unsqueeze(audio_h, op.Constant(value_ints=[0]))  # [1, frames, 2048]
        packed = op.Concat(prefix_h, time_h, audio_3d, axis=1)  # [1, total_len, 2048]

        # Positions, reverse index, and audio_start
        total_len = op.Shape(packed, start=1, end=2)
        total_len_s = op.Squeeze(total_len, op.Constant(value_ints=[0]))
        frames_len = op.Shape(value_in, start=0, end=1)
        audio_start = op.Sub(total_len, frames_len)  # [1]
        pos_1d = op.Range(op.Constant(value_int=0), total_len_s, op.Constant(value_int=1))
        pos_ids = op.Unsqueeze(pos_1d, op.Constant(value_ints=[0]))
        pos_emb = get_rotary_pos_emb(op, pos_ids, cos_cache, sin_cache)
        reverse_idx = op.Range(
            op.Sub(total_len_s, op.Constant(value_int=1)),
            op.Constant(value_int=-1),
            op.Constant(value_int=-1),
        )
        zero_1d = op.Constant(value_ints=[0])
        axis1 = op.Constant(value_ints=[1])

        h = packed
        for idx, layer in enumerate(layers):
            is_refiner = idx >= 18
            is_full = layer.layer_type == "full_attention"
            is_reverse_gdn = (not is_full) and (idx % 2 == 1)

            if is_refiner:
                normed = layer.input_layernorm(op, h)
                if is_full:
                    mixed, query = _dit_full_attn_noncausal(op, layer.self_attn, normed, pos_emb, return_query=True)
                    n_heads, h_dim = arch.num_attention_heads, arch.head_dim
                else:
                    scan_in = op.Gather(normed, reverse_idx, axis=1) if is_reverse_gdn else normed
                    mixed, query = _dit_gdn_with_query(op, layer.linear_attn, scan_in, return_query=True)
                    if is_reverse_gdn:
                        mixed = op.Gather(mixed, reverse_idx, axis=1)
                        query = op.Gather(query, reverse_idx, axis=1)
                    n_heads, h_dim = arch.linear_num_key_heads, arch.linear_key_head_dim

                # Refiner cross-attention on audio rows: query [1, frames, 2048] vs refiner_key/value [1, 16, 2048]
                audio_q = op.Slice(query, audio_start, total_len, axis1)
                rk = _initializer(
                    gb,
                    f"layers.{idx}.refiner_key",
                    dit_tensors[f"model.transformer.layers.{idx}.refiner_key"].unsqueeze(0),
                )
                rv = _initializer(
                    gb,
                    f"layers.{idx}.refiner_value",
                    dit_tensors[f"model.transformer.layers.{idx}.refiner_value"].unsqueeze(0),
                )
                rscale = _initializer(
                    gb,
                    f"layers.{idx}.refiner_scale",
                    dit_tensors[f"model.transformer.layers.{idx}.refiner_scale"],
                )
                ref_upd, _, _ = _apply_attention(
                    op,
                    audio_q,
                    rk,
                    rv,
                    None,
                    None,
                    None,
                    num_attention_heads=n_heads,
                    num_key_value_heads=n_heads,
                    scale=1.0 / math.sqrt(h_dim),
                    is_causal=0,
                )
                prefix_mixed = op.Slice(mixed, zero_1d, audio_start, axis1)
                audio_mixed = op.Slice(mixed, audio_start, total_len, axis1)
                audio_mixed = op.Add(audio_mixed, op.Mul(ref_upd, rscale))
                residual = op.Add(h, op.Concat(prefix_mixed, audio_mixed, axis=1))
                h = op.Add(residual, layer.mlp(op, layer.post_attention_layernorm(op, residual)))
            elif is_full:
                residual = h
                normed = layer.input_layernorm(op, h)
                attn_out, _ = _dit_full_attn_noncausal(op, layer.self_attn, normed, pos_emb, return_query=False)
                h = op.Add(residual, attn_out)
                h = op.Add(h, layer.mlp(op, layer.post_attention_layernorm(op, h)))
            elif is_reverse_gdn:
                h_rev = op.Gather(h, reverse_idx, axis=1)
                h_rev, _ = layer(op, h_rev, None, pos_emb, None)
                h = op.Gather(h_rev, reverse_idx, axis=1)
            else:
                h, _ = layer(op, h, None, pos_emb, None)

        h = final_norm(op, h)
        # Extract audio tail [1, frames, 2048] -> [frames, 2048]
        audio_out = op.Squeeze(op.Slice(h, audio_start, total_len, axis1), op.Constant(value_ints=[0]))
        # depatched = F.linear(audio_out, proj_out.weight[:, :, 0].T, proj_out.bias)
        # Note: F.linear computes x @ W.T + b; passing W = proj_out.weight[:, :, 0].T means W.T = proj_out.weight[:, :, 0]!
        depatched = linear_2d(
            audio_out,
            dit_tensors["model.proj_out.weight"][:, :, 0].T,
            dit_tensors["model.proj_out.bias"],
            "proj_out",
        )
        vel = linear_2d(
            depatched,
            dit_tensors["model.flow_head.weight"],
            dit_tensors["model.flow_head.bias"],
            "flow_head",
        )
        vel.name = "velocity"
        vel.type = ir.TensorType(ir.DataType.FLOAT)
        vel.shape = ir.Shape(["frames", 128])

        model = _finish_model(gb, [vel])
    out_path = out_dir / "dit_step.onnx"
    _save_model_external(model, out_path, check=True)
    print(f"  saved {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# 4. Looped Qwen3.5-2B LM: lm_prelude, lm_recurrent_block (orthoinj), lm_coda
# ---------------------------------------------------------------------------


class _EffectiveRMSNorm(OffsetRMSNorm):
    """The affine release already stores the effective scale, including +1."""

    def forward(self, op, hidden_states):
        weight = op.Cast(self.weight, to=ir.DataType.FLOAT)
        return op.RMSNormalization(hidden_states, weight, epsilon=self.variance_epsilon, axis=-1)


def _affine_lm_weights(directory: Path, destination: Path):
    config = json.loads((directory / "config.json").read_text())["quantization"]
    if config.get("mode") != "affine":
        raise ValueError(f"{directory}: expected an affine LM checkpoint")
    raw = map_safetensors(directory / "model.safetensors", destination=destination)
    state = {}
    for key, tensor in raw.items():
        if not key.startswith("language_model.model.") or key.endswith((".scales", ".biases")):
            continue
        name = "model.language_model." + key.removeprefix("language_model.model.")
        if tensor.dtype == torch.uint32:
            prefix = key.removesuffix(".weight")
            tensor = AffineMatrix(tensor, raw[prefix + ".scales"], raw[prefix + ".biases"],
                                  config["bits"], config["group_size"])
        elif key.endswith(".conv1d.weight"):
            if tensor.ndim != 3 or tensor.shape[-1] != 1:
                raise ValueError(f"{key}: expected depthwise [channels, kernel, 1] storage")
            tensor = tensor.transpose(1, 2)
        state[name] = tensor
    if not isinstance(state.get("model.language_model.embed_tokens.weight"), AffineMatrix):
        raise ValueError(f"{directory}: missing affine language_model.model.embed_tokens.weight")
    return state


def _build_lm_stage(
    name: str,
    arch: ArchitectureConfig,
    layer_range: range,
    lm_tensors: dict[str, torch.Tensor | AffineMatrix],
    loop_tensors: dict[str, torch.Tensor],
    ortho_eps: float,
    out_path: Path,
    *,
    projection_rows: slice,
    stop_rows: tuple[int, ...] = (),
    stage: str,  # "prelude" | "recurrent" | "coda"
    tap_ports: set[str] | None = None,
    verify: bool = False,
    max_pos: int = 2048,
) -> Path:
    print(f"  Exporting {out_path.name} (layers {layer_range.start}..{layer_range.stop}, stage={stage}, opset 29)...")
    with override_flags(experimental_opset29=True), build_context(STANDARD_OPSET29_CAPS, ir.DataType.FLOAT):
        layers = [Qwen35DecoderLayer(arch, layer_idx=i) for i in layer_range]
        affine = isinstance(lm_tensors["model.language_model.embed_tokens.weight"], AffineMatrix)
        for layer, phys_idx in zip(layers, layer_range):
            if affine:
                layer.input_layernorm = _EffectiveRMSNorm(arch.hidden_size, eps=arch.rms_norm_eps)
                layer.post_attention_layernorm = _EffectiveRMSNorm(arch.hidden_size, eps=arch.rms_norm_eps)
                if layer.layer_type == "full_attention":
                    layer.self_attn.q_norm = _EffectiveRMSNorm(arch.head_dim, eps=arch.rms_norm_eps)
                    layer.self_attn.k_norm = _EffectiveRMSNorm(arch.head_dim, eps=arch.rms_norm_eps)
            _bind_module_weights(layer, lm_tensors, prefix=f"model.language_model.layers.{phys_idx}.")

        gb, op = _start_builder(f"ace_music_{name}")
        for layer in layers:
            _register_module_params(gb, layer)
        cos_cache, sin_cache = _make_rope_caches(arch, max_pos=max_pos)
        gb.graph.register_initializer(cos_cache)
        gb.graph.register_initializer(sin_cache)

        hidden_dim = arch.hidden_size
        kv_heads = arch.num_key_value_heads
        head_dim = arch.head_dim
        conv_dim = arch.linear_num_key_heads * arch.linear_key_head_dim * 2 + arch.linear_num_value_heads * arch.linear_value_head_dim
        conv_k_minus_1 = arch.linear_conv_kernel_dim - 1
        v_heads = arch.linear_num_value_heads
        k_dim = arch.linear_key_head_dim
        v_dim = arch.linear_value_head_dim

        # Primary inputs per stage
        if stage == "prelude":
            input_ids = _add_input(gb, "input_ids", ir.DataType.INT64, ["batch", "sequence"])
            embed_w = _initializer(gb, "embed_tokens.weight", lm_tensors["model.language_model.embed_tokens.weight"])
            h = op.Gather(embed_w, input_ids, axis=0)
            seq_len_1d = op.Shape(input_ids, start=1, end=2)
        elif stage == "recurrent":
            state_in = _add_input(gb, "state_in", ir.DataType.FLOAT, ["batch", "sequence", hidden_dim])
            prelude_write = _add_input(gb, "prelude_write", ir.DataType.FLOAT, ["batch", "sequence", hidden_dim])
            # Exact ACE-Music-V1-Flash orthogonal injection (`loop_boundary.py::inject`)
            step = op.Softplus(_initializer(gb, "loop.dt_bias", loop_tensors["dt_bias"]))
            log_a = _initializer(gb, "loop.log_a", loop_tensors["log_a"])
            decay_v = op.Exp(op.Mul(op.Neg(step), op.Exp(log_a)))
            eps_v = op.Constant(value_float=float(ortho_eps))
            retained = op.Mul(state_in, decay_v)
            axis_last = op.Constant(value_ints=[-1])
            dot_rw = op.ReduceSum(op.Mul(retained, prelude_write), axis_last, keepdims=1)
            dot_ww = op.ReduceSum(op.Mul(prelude_write, prelude_write), axis_last, keepdims=1)
            coeff = op.Div(dot_rw, op.Add(dot_ww, eps_v))
            h = op.Add(op.Sub(retained, op.Mul(coeff, prelude_write)), prelude_write)
            seq_len_1d = op.Shape(state_in, start=1, end=2)
        else:  # coda
            h = _add_input(gb, "hidden", ir.DataType.FLOAT, ["batch", "sequence", hidden_dim])
            seq_len_1d = op.Shape(h, start=1, end=2)

        # Register state inputs (indexed by local layer index 0..len(layer_range) matching port_templates)
        past_states: list[tuple[ir.Value, ir.Value]] = []
        first_kv_past: ir.Value | None = None
        for local_i, layer in enumerate(layers):
            if layer.layer_type == "linear_attention":
                c_in = _add_input(gb, f"conv_in.{local_i}", ir.DataType.FLOAT, ["batch", conv_dim, conv_k_minus_1])
                s_in = _add_input(gb, f"ssm_in.{local_i}", ir.DataType.FLOAT, ["batch", v_heads, k_dim, v_dim])
                past_states.append((c_in, s_in))
            else:
                pk = _add_input(gb, f"past_key.{local_i}", ir.DataType.FLOAT, ["batch", kv_heads, "kv_seq", head_dim])
                pv = _add_input(gb, f"past_value.{local_i}", ir.DataType.FLOAT, ["batch", kv_heads, "kv_seq", head_dim])
                if first_kv_past is None:
                    first_kv_past = pk
                past_states.append((pk, pv))

        assert first_kv_past is not None, "Each LM stage must contain at least one full_attention layer"
        # Derive exact position_ids = [past_seq, past_seq + 1, ..., past_seq + seq_len - 1]
        past_seq_s = op.Squeeze(op.Shape(first_kv_past, start=2, end=3), op.Constant(value_ints=[0]))
        seq_len_s = op.Squeeze(seq_len_1d, op.Constant(value_ints=[0]))
        pos_1d = op.Range(past_seq_s, op.Add(past_seq_s, seq_len_s), op.Constant(value_int=1))
        pos_ids = op.Unsqueeze(pos_1d, op.Constant(value_ints=[0]))
        pos_emb = get_rotary_pos_emb(op, pos_ids, cos_cache, sin_cache)

        tapped = []
        present_outputs: list[ir.Value] = []
        for local_i, (layer, pkv) in enumerate(zip(layers, past_states)):
            # Unpadded batch=1 causal decoding: attention_bias=None lets ONNX Attention(is_causal=1) mask causally.
            h, present = layer(op, h, None, pos_emb, pkv)
            if tap_ports and f"tap.{local_i}" in tap_ports:
                h.name = f"tap.{local_i}"
                h.type = ir.TensorType(ir.DataType.FLOAT)
                h.shape = ir.Shape(["batch", "sequence", hidden_dim])
                tapped.append(h)
            if layer.layer_type == "linear_attention":
                c_out, s_out = present
                c_out.name = f"conv_out.{local_i}"
                c_out.type = ir.TensorType(ir.DataType.FLOAT)
                c_out.shape = ir.Shape(["batch", conv_dim, conv_k_minus_1])
                s_out.name = f"ssm_out.{local_i}"
                s_out.type = ir.TensorType(ir.DataType.FLOAT)
                s_out.shape = ir.Shape(["batch", v_heads, k_dim, v_dim])
                present_outputs.extend([c_out, s_out])
            else:
                pk_out, pv_out = present
                pk_out.name = f"present_key.{local_i}"
                pk_out.type = ir.TensorType(ir.DataType.FLOAT)
                pk_out.shape = ir.Shape(["batch", kv_heads, "total_seq", head_dim])
                pv_out.name = f"present_value.{local_i}"
                pv_out.type = ir.TensorType(ir.DataType.FLOAT)
                pv_out.shape = ir.Shape(["batch", kv_heads, "total_seq", head_dim])
                present_outputs.extend([pk_out, pv_out])

        primary_outputs: list[ir.Value] = []
        if stage == "prelude":
            # Compute prelude_write = (h @ projection.T) * scale AND gather init_state[pos_ids]
            step = op.Softplus(_initializer(gb, "loop.dt_bias", loop_tensors["dt_bias"]))
            prelude_write = op.Mul(_linear(gb, h, "loop.projection", loop_tensors["projection.weight"]), step)
            prelude_write.name = "hidden"
            prelude_write.type = ir.TensorType(ir.DataType.FLOAT)
            prelude_write.shape = ir.Shape(["batch", "sequence", hidden_dim])

            # Match upstream seed-42 initial_state table: randn(24576, 2048, seed=42) / sqrt(2048)
            gen = torch.Generator(device="cpu").manual_seed(42)
            full_init = torch.randn(ace_music_generation.INITIAL_STATE_ROWS, hidden_dim, generator=gen) / math.sqrt(hidden_dim)
            init_tbl = _initializer(gb, "loop.initial_state", full_init[:max_pos].contiguous())
            init_state = op.Gather(init_tbl, pos_ids, axis=0)
            init_state.name = "init_state"
            init_state.type = ir.TensorType(ir.DataType.FLOAT)
            init_state.shape = ir.Shape(["batch", "sequence", hidden_dim])
            primary_outputs = [prelude_write, init_state]
        elif stage == "recurrent":
            h.name = "hidden"
            h.type = ir.TensorType(ir.DataType.FLOAT)
            h.shape = ir.Shape(["batch", "sequence", hidden_dim])
            primary_outputs = [h]
        else:  # coda: norm + slice last token + tied music-code projection
            final_norm = (_EffectiveRMSNorm if affine else OffsetRMSNorm)(hidden_dim, eps=arch.rms_norm_eps)
            _bind_module_weights(final_norm, lm_tensors, prefix="model.language_model.norm.")
            _register_module_params(gb, final_norm)
            h_last = h if verify else op.Slice(
                h,
                op.Constant(value_ints=[-1]),
                op.Constant(value_ints=[2**31 - 1]),
                op.Constant(value_ints=[1]),
            )
            h_norm = final_norm(op, h_last)
            embedding = lm_tensors["model.language_model.embed_tokens.weight"]
            logits = _linear(gb, h_norm, "lm_head", embedding[projection_rows])
            if stop_rows:
                # Keep token-id order for TopK ties. Each nonadjacent stop
                # row is a view of the tied table, including packed weights.
                stops = [
                    _linear(gb, h_norm, f"stop_{i}", embedding[token:token + 1])
                    for i, token in enumerate(stop_rows)
                ]
                logits = op.Concat(*stops, logits, axis=-1)
            logits.name = "logits"
            logits.type = ir.TensorType(ir.DataType.FLOAT)
            logits.shape = ir.Shape(["batch", "sequence" if verify else 1, projection_rows.stop - projection_rows.start + len(stop_rows)])
            primary_outputs = [logits]

        model = _finish_model(gb, primary_outputs + present_outputs + tapped)
    inputs = (value for pair in past_states for value in pair)
    pairs = [(past, present.name) for past, present in zip(inputs, present_outputs, strict=True)]
    _save_model_external(model, out_path, state_pairs=pairs, verify=verify)
    print(f"  saved {out_path}")
    return out_path


def export_lm(
    snapshot: Path,
    out_dir: Path,
    *,
    affine_lm: Path | None = None,
    drafter: Path | None = None,
    draft_width: int | None = None,
    max_pos: int = ace_music_generation.LM_POSITIONS,
    seed: int = 42,
    planning: bool = False,
) -> None:
    print("[4/5] Exporting Looped Qwen3.5-2B LM (prelude + shared recurrent_block + coda via mobius, opset 29)...")
    from tokenizers import Tokenizer

    lm_dir = snapshot / "lm"
    # The fixed-duration instrumental workflow can only select music codes.
    # Restrict the tied output vocabulary before transposing it.
    tokenizer = Tokenizer.from_file(str(lm_dir / "tokenizer.json"))
    music_ids = ace_music_generation.codebook(tokenizer)
    raw_cfg = json.loads((lm_dir / "config.json").read_text())
    text_cfg = raw_cfg.get("text_config") or raw_cfg
    loop_cfg = json.loads((lm_dir / "loop" / "config.json").read_text())
    ortho_eps = float(loop_cfg.get("ortho_eps", 1e-6))
    arch = _qwen35_arch_config(text_cfg, max_pos=max_pos)

    lm_tensors = (
        _affine_lm_weights(affine_lm, out_dir / "lm.safetensors") if affine_lm is not None
        else map_safetensors(lm_dir / "model.safetensors", destination=out_dir / "lm.safetensors")
    )
    if affine_lm is not None:
        embedding = lm_tensors["model.language_model.embed_tokens.weight"]
        if embedding.shape != (text_cfg["vocab_size"], arch.hidden_size):
            raise ValueError(f"{affine_lm}: affine embedding shape {embedding.shape} does not match the target LM")
    loop_tensors = map_safetensors(lm_dir / "loop" / "weights.safetensors", destination=out_dir / "loop.safetensors")

    layout = loop_cfg["layout"]
    if len(layout) != 3 or any(type(n) is not int or n <= 0 for n in layout) or sum(layout) != len(arch.layer_types):
        raise ValueError(f"LM loop.layout {layout} must partition {len(arch.layer_types)} layers into three stages")
    taps = []
    stops = ace_music_generation.music_stops(tokenizer, music_ids.start) if planning else ()
    if drafter is not None:
        config = json.loads((drafter / "config.json").read_text())
        if config["hidden_size"] != arch.hidden_size or config["vocab_size"] != text_cfg["vocab_size"]:
            raise ValueError("Use a DSpark checkpoint with the target hidden width and vocabulary")
        taps = ace_music_dspark.target_taps(config, layout, loop_cfg["depth"])
        table = map_safetensors(drafter / "model.safetensors", destination=out_dir / "drafter.safetensors")

        # Some releases embed independent copies of the target vocabulary.
        # Compare once per candidate before building the proposal and block graphs.
        embedding = lm_tensors["model.language_model.embed_tokens.weight"]
        for key in ("embed_tokens.weight", "lm_head.weight"):
            if key in table and not isinstance(embedding, AffineMatrix):
                table[key] = safetensor_export.share_identical_view(table[key], embedding)

        def tensor(name, rows):
            if name not in table:
                raise ValueError(f"Missing {name} in {drafter}. Use the full DSpark checkpoint.")
            value = table[name]
            return safetensor_export.external_tensor(name, value if rows is None else value[rows])

        ace_music_dspark.export_graphs(
            out_dir, config, taps, music_ids, max_pos, tensor,
            draft_width=draft_width, music_only_proposals=True,
            sample_history=ace_music_generation.REPETITION_WINDOW,
            stop_rows=stops,
            sample=ace_music_generation.proposal_sampler(music_ids.start, music_ids.stop - music_ids.start),
            stop_sample=ace_music_generation.proposal_sampler(
                music_ids.start, music_ids.stop - music_ids.start + len(stops), stops=stops,
            ) if stops else None,
        )
        ace_music_generation.write_verify_policy(out_dir, music_ids.start, seed=seed, stops=stops)

    start = 0
    for stage, suffix, size in zip(("prelude", "recurrent", "coda"),
                                   ("prelude", "recurrent_block", "coda"), layout, strict=True):
        for prefix in (("lm", "prefill", "verify") if drafter else ("lm",)):
            name = f"{prefix}_{suffix}"
            ports = {port for owner, _, port in taps if owner == stage} if prefix != "lm" else None
            _build_lm_stage(
                name, arch, range(start, start + size), lm_tensors, loop_tensors, ortho_eps,
                out_dir / f"{name}.onnx", projection_rows=music_ids, stage=stage,
                max_pos=max_pos, tap_ports=ports, verify=prefix == "verify",
                stop_rows=stops if stage == "coda" and prefix != "lm" else (),
            )
        if planning and stage == "coda":
            _build_lm_stage(
                "stop_coda", arch, range(start, start + size), lm_tensors, loop_tensors, ortho_eps,
                out_dir / "stop_coda.onnx", projection_rows=music_ids, stage=stage, max_pos=max_pos,
                stop_rows=stops,
            )
            # Text and music partition the tied embedding. Neither task needs
            # the other vocabulary projected at each decode position.
            _build_lm_stage(
                "text_coda", arch, range(start, start + size), lm_tensors, loop_tensors, ortho_eps,
                out_dir / "text_coda.onnx", projection_rows=slice(0, music_ids.start),
                stage=stage, max_pos=max_pos,
            )
        start += size
    del lm_tensors, loop_tensors
    gc.collect()


# ---------------------------------------------------------------------------
# 5. inference_metadata.yaml (v1 contract for the real opset-29 package)
# ---------------------------------------------------------------------------


def write_real_metadata(out_dir: Path, snapshot: Path, **plan) -> Path:
    print("[5/5] Writing inference_metadata.yaml (v1 self-contained contract)...")
    yaml_text = """schema_version: v1
hardware_requirements:
  weight_memory_mb: 21500.0
  max_activation_memory_mb: 2048.0
  static_shapes_only: false
  required_dtypes: [float32]
pipeline:
  workflow:
    inputs:
      request.input_ids:
        contract: { dtype: int64, shape: [batch, caption_length], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
      request.max_iterations:
        contract: { dtype: int64, shape: [1] }
        role: { kind: runtime, version: "1.0", role: max_iterations }
        source: { kind: request }
        required: false
        default: 150
      package.sequence_capacity:
        contract: { dtype: int64, shape: [1] }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
      package.kv_empty_seed:
        contract: { dtype: float16, shape: [batch, 2, 0, 256], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0.0
      package.active:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: true
      package.done:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: false
      package.accepted_len:
        contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0
    outputs:
      tokens:
        contract: { dtype: int64, shape: [batch, generated], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        stage: pre_adapter
    components:
      lm_prelude:
        implementation: { kind: onnx, artifact: lm_prelude.onnx }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            hidden: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
            init_state: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
          roles: { input_ids: token_ids }
      lm_recurrent_block:
        implementation: { kind: onnx, artifact: lm_recurrent_block.onnx }
        ports:
          inputs:
            state_in: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
            prelude_write: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            hidden: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
      lm_coda:
        implementation: { kind: onnx, artifact: lm_coda.onnx }
        ports:
          inputs:
            hidden: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            logits: { dtype: float32, shape: [batch, 1, 280845], batch_layout: { kind: request_aligned, axis: 0 } }
          roles: { logits: logits }
    state:
      sequence:      { contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: prefix, recurrence: { kind: bounded, axis: 1, max: package.sequence_capacity } }
      active:        { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.active, recurrence: { kind: invariant } }
      done:          { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.done, recurrence: { kind: invariant } }
      accepted_len:  { contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.accepted_len, recurrence: { kind: invariant } }
    serving:
      active: active
      done: done
      accepted_len: accepted_len
      state_service:
        groups:
          prelude_kv:
            binding:
              kind: full_attention
              sequence_axis: 2
              layout: bnsh
              aliasing: permitted
              port_templates:
                lm_prelude:
                  - { input: "past_key.{layer}", output: "present_key.{layer}", role: key, contract: { dtype: float16, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
                  - { input: "past_value.{layer}", output: "present_value.{layer}", role: value, contract: { dtype: float16, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
          prelude_ssm:
            binding:
              kind: recurrent
              layout: bnhw
              aliasing: permitted
              update: { kind: replace }
              port_templates:
                lm_prelude:
                  - { input: "ssm_in.{layer}", output: "ssm_out.{layer}", contract: { dtype: float32, shape: [batch, 16, 128, 128], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          prelude_conv:
            binding:
              kind: recurrent
              layout: bck
              aliasing: permitted
              update: { kind: replace }
              port_templates:
                lm_prelude:
                  - { input: "conv_in.{layer}", output: "conv_out.{layer}", contract: { dtype: float32, shape: [batch, 6144, 3], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          recur_pass0_kv:
            binding:
              kind: full_attention
              sequence_axis: 2
              layout: bnsh
              aliasing: permitted
              port_templates:
                lm_recurrent_block:
                  - { input: "past_key.{layer}", output: "present_key.{layer}", role: key, contract: { dtype: float16, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
                  - { input: "past_value.{layer}", output: "present_value.{layer}", role: value, contract: { dtype: float16, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
          recur_pass0_ssm:
            binding:
              kind: recurrent
              layout: bnhw
              aliasing: permitted
              update: { kind: replace }
              port_templates:
                lm_recurrent_block:
                  - { input: "ssm_in.{layer}", output: "ssm_out.{layer}", contract: { dtype: float32, shape: [batch, 16, 128, 128], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          recur_pass0_conv:
            binding:
              kind: recurrent
              layout: bck
              aliasing: permitted
              update: { kind: replace }
              port_templates:
                lm_recurrent_block:
                  - { input: "conv_in.{layer}", output: "conv_out.{layer}", contract: { dtype: float32, shape: [batch, 6144, 3], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          recur_pass1_kv:
            binding:
              kind: full_attention
              sequence_axis: 2
              layout: bnsh
              aliasing: permitted
              port_templates:
                lm_recurrent_block:
                  - { input: "past_key.{layer}", output: "present_key.{layer}", role: key, contract: { dtype: float16, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
                  - { input: "past_value.{layer}", output: "present_value.{layer}", role: value, contract: { dtype: float16, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
          recur_pass1_ssm:
            binding:
              kind: recurrent
              layout: bnhw
              aliasing: permitted
              update: { kind: replace }
              port_templates:
                lm_recurrent_block:
                  - { input: "ssm_in.{layer}", output: "ssm_out.{layer}", contract: { dtype: float32, shape: [batch, 16, 128, 128], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          recur_pass1_conv:
            binding:
              kind: recurrent
              layout: bck
              aliasing: permitted
              update: { kind: replace }
              port_templates:
                lm_recurrent_block:
                  - { input: "conv_in.{layer}", output: "conv_out.{layer}", contract: { dtype: float32, shape: [batch, 6144, 3], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          coda_kv:
            binding:
              kind: full_attention
              sequence_axis: 2
              layout: bnsh
              aliasing: permitted
              port_templates:
                lm_coda:
                  - { input: "past_key.{layer}", output: "present_key.{layer}", role: key, contract: { dtype: float16, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
                  - { input: "past_value.{layer}", output: "present_value.{layer}", role: value, contract: { dtype: float16, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
          coda_ssm:
            binding:
              kind: recurrent
              layout: bnhw
              aliasing: permitted
              update: { kind: replace }
              port_templates:
                lm_coda:
                  - { input: "ssm_in.{layer}", output: "ssm_out.{layer}", contract: { dtype: float32, shape: [batch, 16, 128, 128], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          coda_conv:
            binding:
              kind: recurrent
              layout: bck
              aliasing: permitted
              update: { kind: replace }
              port_templates:
                lm_coda:
                  - { input: "conv_in.{layer}", output: "conv_out.{layer}", contract: { dtype: float32, shape: [batch, 6144, 3], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
    steps:
      - kind: loop
        continue_when: active
        max_iterations: request.max_iterations
        carried:
          - { cell: sequence, next: step.token }
          - { cell: music_codes, next: sample.updated }
          - { cell: active, next: body.active }
          - { cell: done, next: body.done }
          - { cell: accepted_len, next: body.accepted_len }
        carried_groups:
          - prelude_kv
          - prelude_ssm
          - prelude_conv
          - recur_pass0_kv
          - recur_pass0_ssm
          - recur_pass0_conv
          - recur_pass1_kv
          - recur_pass1_ssm
          - recur_pass1_conv
          - coda_kv
          - coda_ssm
          - coda_conv
        steps:
          - kind: invoke
            component: lm_prelude
            inputs: { input_ids: sequence }
            outputs: { hidden: step.prelude_h, init_state: step.init_state }
            state_groups: [prelude_kv, prelude_ssm, prelude_conv]
          - kind: invoke
            component: lm_recurrent_block
            inputs: { state_in: step.init_state, prelude_write: step.prelude_h }
            outputs: { hidden: step.recur0_h }
            state_groups: [recur_pass0_kv, recur_pass0_ssm, recur_pass0_conv]
          - kind: invoke
            component: lm_recurrent_block
            inputs: { state_in: step.recur0_h, prelude_write: step.prelude_h }
            outputs: { hidden: step.recur1_h }
            state_groups: [recur_pass1_kv, recur_pass1_ssm, recur_pass1_conv]
          - kind: invoke
            component: lm_coda
            inputs: { hidden: step.recur1_h }
            outputs: { logits: step.logits }
            state_groups: [coda_kv, coda_ssm, coda_conv]
          - kind: invoke
            component: token_policy
            inputs: { logits: step.logits, codes: music_codes, index: sample.index, draws: draws }
            outputs: { updated: sample.updated, token: step.token, active: body.active, done: body.done, accepted_len: body.accepted_len }
          - kind: emit
            value: step.token
            when: active
            output: tokens
            mode: append
"""
    p = out_dir / "inference_metadata.yaml"
    ace_music_generation.write_package(snapshot, out_dir, yaml_text, **plan)
    return p


def convert_all(snapshot: Path, out_dir: Path, *, allow_fp32: str | None = None, **options) -> None:
    with export_precision.export_scope(allow_fp32):
        export_precision.require_fp32("ACE-Music workflow activation, state and PCM contracts")
        _convert_all(snapshot, out_dir, **options)


def _convert_all(
    snapshot: Path,
    out_dir: Path,
    *,
    only: set[str] | None = None,
    lm_positions: int = ace_music_generation.LM_POSITIONS,
    affine_lm: Path | None = None,
    drafter: Path | None = None,
    draft_width: int | None = None,
    **plan,
) -> None:
    if draft_width is not None and (drafter is None or (only is not None and "lm" not in only)):
        raise ValueError("A draft width requires a drafter and LM export")
    out_dir.mkdir(parents=True, exist_ok=True)
    want = lambda k: (only is None) or (k in only)

    if want("decoder"):
        export_audio_decoder(snapshot, out_dir)
    if want("dit") or want("text"):
        dit_dir = snapshot / "dit"
        dit_cfg = json.loads((dit_dir / "config.json").read_text())
        dit_tensors = map_safetensors(dit_dir / "weights.safetensors", destination=out_dir / "dit.safetensors")
        if want("text"):
            print("[2/5] Exporting prompt_encoder.onnx & lyrics_encoder.onnx...")
            export_text_encoder(dit_tensors, dit_cfg, "prompt_encoder", out_dir / "prompt_encoder.onnx")
            export_text_encoder(dit_tensors, dit_cfg, "lyrics_encoder", out_dir / "lyrics_encoder.onnx")
        if want("dit"):
            export_dit_prepare(dit_tensors, out_dir)
            export_dit_step(dit_tensors, dit_cfg, out_dir)
        del dit_tensors
        gc.collect()
    if want("lm"):
        export_lm(
            snapshot, out_dir, max_pos=lm_positions, drafter=drafter, affine_lm=affine_lm,
            draft_width=draft_width, seed=plan.get("seed", 42), planning=plan.get("planning", False),
        )
    if want("metadata"):
        depth = None
        if drafter is not None:
            depth = json.loads((snapshot / "lm/loop/config.json").read_text())["depth"]
        write_real_metadata(out_dir, snapshot, draft_depth=depth, **plan)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="Local Hugging Face model snapshot")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--affine-lm", type=Path, help="Directory of the official lm-mlx-4bit checkpoint for portable Unpack and Gemm export")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["decoder", "text", "dit", "lm", "metadata"],
        default=None,
    )
    parser.add_argument("--drafter", type=Path,
                        help="Export DSpark proposal and all-row target verification graphs alongside the ordinary LM")
    parser.add_argument("--draft-width", type=int,
                        help="Maximum proposals per verification round (default checkpoint block size)")
    parser.add_argument("--planning", action="store_true",
                        help="Export shared text projection and plan/abc generation variants")
    parser.add_argument("--lyrics-language", help="Require request lyrics in instructions using this language code, e.g. en, zh or zxx for instrumental section tags")
    parser.add_argument("--abc-file", type=Path, help="UTF-8 ABC score without wrapper tags for the music prompt")
    parser.add_argument("--bpm", type=int, default=104)
    parser.add_argument("--key", default="C major")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--lm-positions", type=int, default=ace_music_generation.LM_POSITIONS,
                        help="Total prompt and music-code positions for the LM export (default 8192)")
    parser.add_argument("--buffered-chunk-frames", type=int,
                        help="Buffered codec window in latent frames (default from decoder config)")
    parser.add_argument("--stream-chunk-frames", type=int,
                        help="Streaming decoder window in latent frames (default decoder capacity)")
    parser.add_argument("--stream-first-frames", type=int,
                        help="First streaming decoder window in latent frames (default shortens the window by up to one overlap)")
    parser.add_argument("--stream-denoise-hops", type=int, default=1,
                        help="Codec hops per DiT pass after the first streaming window (default 1)")
    parser.add_argument("--stream-startup-hops", type=int, default=0,
                        help="Advance one codec hop per pass this many times before grouping hops")
    parser.add_argument("--stream-reuse-first-window", action="store_true",
                        help="Keep the first decoder and denoiser window sizes during startup hops")
    parser.add_argument("--stream-prevent-clipping", action="store_true",
                        help="Soft-limit streaming PCM16 peaks with one gain across channels per sample frame")
    parser.add_argument("--cache-encoders", action="store_true",
                        help="Declare exact prompt and lyric encoder reuse for repeated inputs")
    parser.add_argument("--group-denoising", action="store_true",
                        help="Prefer finishing each flow solver loop before another worker starts one")
    export_precision.add_precision_argument(parser)
    args = parser.parse_args()
    if args.allow_fp32 is None:
        parser.error('ACE-Music declares FP32 state and audio ports. Supply --allow-fp32 "reason" to export.')
    if args.stream_prevent_clipping and args.only and "metadata" not in args.only:
        parser.error("--stream-prevent-clipping requires metadata export")
    if args.group_denoising and args.only and "metadata" not in args.only:
        parser.error("--group-denoising requires metadata export")
    if args.cache_encoders and args.only and "metadata" not in args.only:
        parser.error("--cache-encoders requires metadata export")
    schedule = {
        "--buffered-chunk-frames": args.buffered_chunk_frames is not None,
        "--stream-first-frames": args.stream_first_frames is not None,
        "--stream-chunk-frames": args.stream_chunk_frames is not None,
        "--stream-denoise-hops": args.stream_denoise_hops != 1,
        "--stream-startup-hops": args.stream_startup_hops != 0,
        "--stream-reuse-first-window": args.stream_reuse_first_window,
    }
    if any(schedule.values()):
        if args.only and "metadata" not in args.only:
            option = next(name for name, enabled in schedule.items() if enabled)
            parser.error(f"{option} requires metadata export")
        config = args.snapshot / "decoder/config.json"
        try:
            decoder = json.loads(config.read_text())
            ace_music_generation.audio.buffered_window(decoder, args.buffered_chunk_frames)
            ace_music_generation.audio.stream_geometry(
                decoder,
                args.stream_first_frames,
                args.stream_chunk_frames,
                args.stream_denoise_hops,
                args.stream_startup_hops,
                args.stream_reuse_first_window,
            )
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot plan audio windows from {config}: {exc}")
    if not 1 <= args.lm_positions <= ace_music_generation.INITIAL_STATE_ROWS:
        parser.error(f"--lm-positions must fit the initial-state table (1..{ace_music_generation.INITIAL_STATE_ROWS})")
    if args.affine_lm and args.only and "lm" not in args.only:
        parser.error("--affine-lm requires LM export")
    if args.draft_width is not None and not args.drafter:
        parser.error("--draft-width requires --drafter")
    if args.planning and args.only and not {"lm", "metadata"}.intersection(args.only):
        parser.error("--planning requires exporting at least the LM or metadata")
    if args.drafter and args.only and "lm" not in args.only:
        parser.error("--drafter requires exporting the LM. Use --only lm")
    if args.only and "lm" not in args.only and args.lm_positions != ace_music_generation.LM_POSITIONS:
        parser.error("--lm-positions requires exporting the LM. Use --only lm metadata")
    if (args.lyrics_language is not None or args.abc_file is not None) and args.only and "metadata" not in args.only:
        parser.error("--lyrics-language and --abc-file require metadata export")
    try:
        score = args.abc_file.read_text(encoding="utf-8-sig") if args.abc_file else None
        ace_music_generation.conditions("x", args.bpm, args.key, 1, lyrics="x" if args.lyrics_language else None,
                                        language=args.lyrics_language, score=score)
    except (OSError, ValueError) as exc:
        parser.error(f"Check --abc-file and the song conditions: {exc}")
    convert_all(
        args.snapshot,
        args.output_dir,
        allow_fp32=args.allow_fp32,
        only=set(args.only) if args.only else None,
        lm_positions=args.lm_positions,
        affine_lm=args.affine_lm,
        drafter=args.drafter,
        draft_width=args.draft_width,
        bpm=args.bpm,
        planning=args.planning,
        lyrics_language=args.lyrics_language,
        score=score,
        key=args.key,
        seed=args.seed,
        steps=args.steps,
        stream_first_frames=args.stream_first_frames,
        buffered_chunk_frames=args.buffered_chunk_frames,
        stream_chunk_frames=args.stream_chunk_frames,
        stream_denoise_hops=args.stream_denoise_hops,
        stream_startup_hops=args.stream_startup_hops,
        stream_reuse_first_window=args.stream_reuse_first_window,
        stream_prevent_clipping=args.stream_prevent_clipping,
        cache_encoders=args.cache_encoders,
        group_denoising=args.group_denoising,
    )
    print(f"Done converting ACE-Music-V1-Flash to opset {OPSET} in {args.output_dir}")


if __name__ == "__main__":
    main()
