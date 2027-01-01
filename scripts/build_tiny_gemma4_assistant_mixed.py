"""Build the tiny Gemma4 ``*-assistant`` shared-KV fixture with MIXED per-layer head_dim.

Run from the nxrt repository root::

    python3 scripts/build_tiny_gemma4_assistant_mixed.py

This is the companion to ``build_tiny_gemma4_assistant.py`` (the uniform-head_dim
fixture). Unlike the uniform fixture (``HEAD_DIM=8`` for every layer), this one
mirrors Gemma-4 E2B's actual geometry at tiny scale:

* ``sliding_attention`` layer (layer 0): ``head_dim=8``  (mirrors E2B's 256)
* ``full_attention``    layer (layer 1): ``head_dim=16`` (mirrors E2B's 512)

The generated package exposes separate target and assistant tensor programs.
The native relocation test runs both with their declared cache geometry.

Layer → head_dim map
---------------------------------------------
Layer 0 (sliding_attention, target_layers=[0]):
    past_key_values.0.key/value: [batch, 2, past_seq, 8]
    present.0.key/value:         [batch, 2, total_seq_len, 8]

Layer 1 (full_attention, target_layers=[1]):
    past_key_values.1.key/value: [batch, 2, past_seq, 16]
    present.1.key/value:         [batch, 2, total_seq_len, 16]

Assistant shared-KV inputs:
    shared_kv.sliding_attention.key/value: [batch, 2, kv_len, 8]
    shared_kv.full_attention.key/value:    [batch, 2, kv_len, 16]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx_ir as ir
from build_tiny_gemma4_assistant import build_assistant
from tiny_graph_workflows import write_graphs

SEED = 20260713
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "tests" / "fixtures" / "tiny-gemma4-assistant-mixed"

VOCAB = 32
HIDDEN = 16
KV_HEADS = 2
# Per-layer head dims — mirroring E2B's 256(sliding) / 512(full) at tiny scale
SLIDING_HEAD_DIM = 8
FULL_HEAD_DIM = 16
NUM_LAYERS = 2  # layer 0 = sliding, layer 1 = full

FLOAT = ir.DataType.FLOAT
INT64 = ir.DataType.INT64

# Map layer index → (group name, head_dim)
LAYER_CONFIG = [
    ("sliding_attention", SLIDING_HEAD_DIM),
    ("full_attention", FULL_HEAD_DIM),
]


def _rng(tag: str) -> np.random.Generator:
    return np.random.default_rng(SEED + sum(ord(ch) for ch in tag))


def _initializer(name: str, array: np.ndarray) -> ir.Value:
    return ir.Value(name=name, const_value=ir.tensor(array.astype(np.float32), name=name))


def _int_initializer(name: str, array: np.ndarray) -> ir.Value:
    return ir.Value(name=name, const_value=ir.tensor(array.astype(np.int64), name=name))


def _node(op_type, inputs, out_specs, attrs=None, name=None):
    """Create a node and return its named/typed output Values."""
    outputs = [ir.val(out_name, dtype, shape) for (out_name, dtype, shape) in out_specs]
    node = ir.node(op_type, inputs=inputs, attributes=attrs or {}, outputs=outputs, name=name)
    return node, outputs


def build_target() -> ir.Model:
    """Build the tiny target decoder with heterogeneous per-layer KV head_dim.

    Layer 0 (sliding_attention): KV head_dim = SLIDING_HEAD_DIM (8)
    Layer 1 (full_attention):    KV head_dim = FULL_HEAD_DIM (16)

    KV output shapes:
        present.0.key/value: [batch, KV_HEADS, total_seq_len, 8]
        present.1.key/value: [batch, KV_HEADS, total_seq_len, 16]
    """
    input_ids = ir.val("input_ids", INT64, ["batch", "sequence_len"])
    attention_mask = ir.val("attention_mask", INT64, ["batch", "total_seq_len"])
    position_ids = ir.val("position_ids", INT64, ["batch", "sequence_len"])

    past_inputs = []
    for layer, (_, head_dim) in enumerate(LAYER_CONFIG):
        past_inputs.append(
            ir.val(
                f"past_key_values.{layer}.key",
                FLOAT,
                ["batch", KV_HEADS, "past_seq", head_dim],
            )
        )
        past_inputs.append(
            ir.val(
                f"past_key_values.{layer}.value",
                FLOAT,
                ["batch", KV_HEADS, "past_seq", head_dim],
            )
        )

    lm_table = _initializer("lm_table", _rng("lm").standard_normal((VOCAB, VOCAB)))
    hidden_table = _initializer(
        "hidden_table", _rng("hidden").standard_normal((VOCAB, HIDDEN)) * 0.02
    )
    kv_heads_const = _int_initializer("kv_heads_const", np.array([KV_HEADS]))
    idx0 = _int_initializer("idx0", np.array([0]))
    idx1 = _int_initializer("idx1", np.array([1]))
    # Per-layer head_dim constants (one for each distinct dim)
    sliding_hd_const = _int_initializer(
        "sliding_head_dim_const", np.array([SLIDING_HEAD_DIM])
    )
    full_hd_const = _int_initializer("full_head_dim_const", np.array([FULL_HEAD_DIM]))

    layer_hd_consts = [sliding_hd_const, full_hd_const]

    nodes = []

    _, (logits,) = _node(
        "Gather",
        [lm_table, input_ids],
        [("logits", FLOAT, ["batch", "sequence_len", VOCAB])],
        {"axis": 0},
        name="target_logits",
    )
    nodes.append(logits.producer())

    _, (hidden,) = _node(
        "Gather",
        [hidden_table, input_ids],
        [("hidden_states.0", FLOAT, ["batch", "sequence_len", HIDDEN])],
        {"axis": 0},
        name="target_hidden",
    )
    nodes.append(hidden.producer())

    # Extract batch and sequence dims from input_ids shape
    _, (shape_ids,) = _node(
        "Shape", [input_ids], [("ids_shape", INT64, [2])], name="ids_shape"
    )
    nodes.append(shape_ids.producer())
    _, (batch_dim,) = _node(
        "Gather", [shape_ids, idx0], [("batch_dim", INT64, [1])], {"axis": 0}, name="batch_dim"
    )
    nodes.append(batch_dim.producer())
    _, (seq_dim,) = _node(
        "Gather", [shape_ids, idx1], [("seq_dim", INT64, [1])], {"axis": 0}, name="seq_dim"
    )
    nodes.append(seq_dim.producer())

    outputs = [logits]
    for layer, (group_name, head_dim) in enumerate(LAYER_CONFIG):
        hd_const = layer_hd_consts[layer]

        # Build zero-valued [B, KV_HEADS, S, head_dim] tensor for new KV rows
        _, (new_shape,) = _node(
            "Concat",
            [batch_dim, kv_heads_const, seq_dim, hd_const],
            [(f"new_kv_shape_{layer}", INT64, [4])],
            {"axis": 0},
            name=f"new_kv_shape_{layer}",
        )
        nodes.append(new_shape.producer())
        _, (new_kv,) = _node(
            "ConstantOfShape",
            [new_shape],
            [(f"new_kv_zeros_{layer}", FLOAT, ["batch", KV_HEADS, "sequence_len", head_dim])],
            {"value": ir.tensor(np.zeros((1,), dtype=np.float32), name=f"new_kv_fill_{layer}")},
            name=f"new_kv_zeros_{layer}",
        )
        nodes.append(new_kv.producer())

        past_key = past_inputs[2 * layer]
        past_value = past_inputs[2 * layer + 1]
        _, (present_key,) = _node(
            "Concat",
            [past_key, new_kv],
            [(f"present.{layer}.key", FLOAT, ["batch", KV_HEADS, "total_seq_len", head_dim])],
            {"axis": 2},
            name=f"present_{layer}_key",
        )
        nodes.append(present_key.producer())
        _, (present_value,) = _node(
            "Concat",
            [past_value, new_kv],
            [(f"present.{layer}.value", FLOAT, ["batch", KV_HEADS, "total_seq_len", head_dim])],
            {"axis": 2},
            name=f"present_{layer}_value",
        )
        nodes.append(present_value.producer())
        outputs.append(present_key)
        outputs.append(present_value)
    outputs.append(hidden)

    graph = ir.Graph(
        inputs=[input_ids, attention_mask, position_ids, *past_inputs],
        outputs=outputs,
        nodes=nodes,
        initializers=[
            lm_table,
            hidden_table,
            kv_heads_const,
            idx0,
            idx1,
            sliding_hd_const,
            full_hd_const,
        ],
        opset_imports={"": 29},
        name="tiny_gemma4_target_mixed",
    )
    return ir.Model(graph, ir_version=11, producer_name="onnx-genai-tests")


def _copy_tokenizer(dest: Path) -> None:
    source = ROOT / "tests" / "fixtures" / "tiny-llm" / "tokenizer.json"
    dest.write_text(source.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT_DIR)
    output = parser.parse_args().output
    assistant_dir = output / "assistant"
    assistant_dir.mkdir(parents=True, exist_ok=True)

    target = build_target()
    assistant = build_assistant(LAYER_CONFIG, "tiny_gemma4_assistant_mixed")

    ir.save(target, str(output / "model.onnx.textproto"), format="textproto")
    ir.save(assistant, str(assistant_dir / "model.onnx.textproto"), format="textproto")
    _copy_tokenizer(output / "tokenizer.json")

    # The shared-KV proposer builds inputs_embeds from the target input-token
    # embedding of the last token (concat(embed(last_token), hidden)). The tiny
    # target uses `hidden_table` as its embedding — export it as raw little-endian
    # f32 [VOCAB, HIDDEN] so the engine's LinearEmbedder / read_f32_weights loads it.
    input_embedding = (_rng("hidden").standard_normal((VOCAB, HIDDEN)) * 0.02).astype("<f4")
    (output / "input_embedding.f32").write_bytes(input_embedding.tobytes())
    write_graphs(output, [
        ("target", "model.onnx.textproto"),
        ("assistant", "assistant/model.onnx.textproto"),
    ])

    manifest = {
        "generator": "scripts/build_tiny_gemma4_assistant_mixed.py",
        "seed": SEED,
        "vocab_size": VOCAB,
        "backbone_hidden_size": HIDDEN,
        "kv_heads": KV_HEADS,
        "head_dim_per_layer": {
            "0": {"group": "sliding_attention", "head_dim": SLIDING_HEAD_DIM},
            "1": {"group": "full_attention", "head_dim": FULL_HEAD_DIM},
        },
        "num_target_layers": NUM_LAYERS,
        "shared_kv": [
            {"name": "sliding_attention", "target_layers": [0]},
            {"name": "full_attention", "target_layers": [1]},
        ],
        "kv_output_shapes": {
            "present.0.key": ["batch", KV_HEADS, "total_seq_len", SLIDING_HEAD_DIM],
            "present.0.value": ["batch", KV_HEADS, "total_seq_len", SLIDING_HEAD_DIM],
            "present.1.key": ["batch", KV_HEADS, "total_seq_len", FULL_HEAD_DIM],
            "present.1.value": ["batch", KV_HEADS, "total_seq_len", FULL_HEAD_DIM],
        },
        "assistant_shared_kv_shapes": {
            "shared_kv.sliding_attention.key": ["batch", KV_HEADS, "kv_len", SLIDING_HEAD_DIM],
            "shared_kv.sliding_attention.value": ["batch", KV_HEADS, "kv_len", SLIDING_HEAD_DIM],
            "shared_kv.full_attention.key": ["batch", KV_HEADS, "kv_len", FULL_HEAD_DIM],
            "shared_kv.full_attention.value": ["batch", KV_HEADS, "kv_len", FULL_HEAD_DIM],
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote mixed-head_dim fixture to {output}")
    print()
    print("Layer → head_dim map (for W5b assertions):")
    for layer, (group, hd) in enumerate(LAYER_CONFIG):
        print(f"  Layer {layer} ({group}): head_dim={hd}")
    print()
    print("KV output shapes:")
    for name, shape in manifest["kv_output_shapes"].items():
        print(f"  {name}: {shape}")


if __name__ == "__main__":
    main()
