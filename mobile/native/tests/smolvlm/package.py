"""Assemble the pinned single-image SmolVLM ONNX export for offline NXRT tests."""

import hashlib
import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

# The rewrites below are specific to the verified ONNX producer output.
DIGESTS = {
    "config.json": "b70fb4bfde88df9eeebc9d8ff523733b8bf70d6c9b06c610325960e06ae9db52",
    "generation_config.json": "067a2a54e5f87162ecac6e0e911cc4665fc8f7f3324794ecbac0f76badb56636",
    "processor_config.json": "e7bff42da73ae9eec9042ef20e066e11f1ee20f025358ff79131e3c0fb549b46",
    "preprocessor_config.json": "6cb6e36d6fcb88ca1502c4a26750715dc3e7dedddc9a8f17b27d8d167d1457e7",
    "tokenizer.json": "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a",
    "chat_template.json": "12462caec000542ca1bb73cd0ba25aaf320d90335fc46731fa6a8355ea34bd26",
    "onnx/decoder_model_merged_fp16.onnx": "925ffaf3af9336b4b4c064d77fa64128868d8cb915c257520708d3aa853bb4ae",
    "onnx/embed_tokens_fp16.onnx": "019af59078b8e4775216dd278c66574c39bfefa36cab68573db64d7ac7a11691",
    "onnx/vision_encoder_fp16.onnx": "275c41d775508b7f7410580c4aaf67583a34acf23c31259effa8e53f67e8d9ae",
}


def verify(root):
    for name, digest in DIGESTS.items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(
                    f"{name} differs from the pinned export. Fetch the revision in README.md."
                )


def info(x, dims, dtype=T.INT64):
    return h.make_tensor_value_info(x, dtype, dims)


def build(root, output):
    verify(root)

    def config(name):
        return json.loads((root / name).read_text())

    def graph(name):
        return onnx.load(root / "onnx" / f"{name}_fp16.onnx").graph

    vision = graph("vision_encoder")
    decoder = graph("decoder_model_merged")
    embed = graph("embed_tokens").initializer[0]
    vocab, hidden = embed.dims
    cfg = config("config.json")
    tokens = config("processor_config.json")["image_seq_len"]
    edge = config("preprocessor_config.json")["max_image_size"]["longest_edge"]
    nodes = []
    weights = []

    def op(kind, args, name, **attrs):
        nodes.append(h.make_node(kind, args, [name], **attrs))
        return name

    def const(name, value, dtype=np.int64):
        weights.append(nh.from_array(np.array(value, dtype=dtype), name))
        return name

    # Full-frame RGB without padding or tiled crops.
    op("Cast", ["photo"], "pixels", to=T.FLOAT)
    op("Transpose", ["pixels"], "channels", perm=[0, 3, 1, 2])
    op(
        "Resize",
        ["channels", "", "", const("size", [1, 3, edge, edge])],
        "square",
        mode="cubic",
    )
    op("Div", ["square", const("half", 127.5, np.float32)], "scaled")
    op("Sub", ["scaled", const("one", 1, np.float32)], "normalized")
    op("Cast", ["normalized"], "frame", to=T.FLOAT16)
    const("axis", [-1])
    # A full patch grid uses every learned position in row-major order.
    # Remove the producer's empty-image filtering and padded-grid indexing.
    heads = cfg["vision_config"]["num_attention_heads"]
    for n in vision.node:
        # This export implements full unmasked self-attention. Let the EP
        # tile it without materializing a dense score tensor per head.
        if n.output[0].endswith("/self_attn/Reshape_3_output_0"):
            prefix = n.output[0].rsplit("/", 1)[0]
            n.CopyFrom(
                h.make_node(
                    "Attention",
                    [f"{prefix}/{kind}_proj/Add_output_0" for kind in "qkv"],
                    [n.output[0]],
                    q_num_heads=heads,
                    kv_num_heads=heads,
                )
            )
        if n.op_type == "Conv":
            n.input[0] = "frame"
        if n.op_type == "Gather" and "position_embedding" in n.input[0]:
            n.input[1] = const("grid", [list(range(tokens * cfg["scale_factor"] ** 2))])
        if n.op_type == "ReduceMean":
            axes = next(a for a in n.attribute if a.name == "axes")
            assert list(axes.ints) == [-1]
            n.attribute.remove(axes)
            n.input.append("axis")
    live = {vision.output[0].name}
    keep = []
    for n in reversed(vision.node):
        if live.intersection(n.output):
            keep.append(n)
            live.update(n.input)
    nodes.extend(reversed(keep))
    weights.extend(w for w in vision.initializer if w.name in live)
    weights.append(embed)
    op("Gather", [embed.name, "ids"], "words")
    op("Equal", ["ids", const("image_id", cfg["image_token_id"])], "slots")
    op("Cast", ["slots"], "bits", to=T.INT64)
    op("CumSum", ["bits", const("sequence", 1)], "counts")
    op("Sub", ["counts", "sequence"], "offsets")
    op(
        "Clip",
        ["offsets", const("zero", 0), const("last_patch", tokens - 1)],
        "indices",
    )
    op("Squeeze", [vision.output[0].name, const("batch", [0])], "patches")
    op("Gather", ["patches", "indices"], "selected")
    op("Cast", ["selected"], "visual", to=T.FLOAT16)
    op("Unsqueeze", ["slots", "axis"], "selector")
    first = decoder.node[0]
    assert first.op_type == "Cast" and first.input[0] == "inputs_embeds"
    op("Where", ["selector", "visual", "words"], first.output[0])
    # The decoder carries the visual prefix after prefill.
    visual_nodes = nodes[:]
    nodes.clear()
    op("Identity", ["pos"], "position_ids")
    op("Gather", ["pos", const("begin", 0)], "cursor", axis=1)
    op("Equal", ["cursor", "begin"], "at_start")
    op("Squeeze", ["at_start"], "prefill")
    visual_nodes[-1].output[0] = "combined"
    then = h.make_graph(
        visual_nodes, "encode", [], [info("combined", [1, "seq", hidden], T.FLOAT16)]
    )
    otherwise = h.make_graph(
        [h.make_node("Gather", [embed.name, "ids"], ["text_only"])],
        "decode",
        [],
        [info("text_only", [1, "seq", hidden], T.FLOAT16)],
    )
    op("If", ["prefill"], first.output[0], then_branch=then, else_branch=otherwise)
    # With batch one, no padding and contiguous history, standard causal
    # Attention derives the visible width from the cache and current IDs.
    for n in decoder.node[1:]:
        x, y = n.input, n.output
        attrs = {a.name: h.get_attribute_value(a) for a in n.attribute}
        if n.op_type == "RotaryEmbedding":
            op(
                "RotaryEmbedding",
                [x[0], x[2], x[3], x[1]],
                y[0],
                num_heads=cfg["text_config"][
                    "num_attention_heads"
                    if "q_rotary" in y[0]
                    else "num_key_value_heads"
                ],
            )
        elif n.op_type == "GroupQueryAttention":
            nodes.append(
                h.make_node(
                    "Attention",
                    [*x[:3], "", *x[3:5]],
                    y,
                    q_num_heads=attrs["num_heads"],
                    kv_num_heads=attrs["kv_num_heads"],
                    scale=attrs["scale"],
                    is_causal=1,
                )
            )
        elif n.op_type == "SkipSimplifiedLayerNormalization":
            skip = op("Add", x[:2], y[3] if len(y) > 3 and y[3] else y[0] + "_residual")
            op("RMSNormalization", [skip, x[2]], y[0], epsilon=attrs["epsilon"])
        elif n.op_type == "SimplifiedLayerNormalization":
            op("RMSNormalization", x, y[0], epsilon=attrs["epsilon"])
        elif (
            n.op_type in ("MatMul", "Sigmoid", "Mul", "Cast")
            and "attn_mask_reformat" not in x[0]
        ):
            nodes.append(n)
    # Keep every KV pair independent and expose matching_zero names.
    outputs = [info("logits", [1, "seq", vocab], T.FLOAT)]
    inputs = [
        info("ids", [1, "seq"]),
        info("pos", [1, "seq"]),
        info("photo", [1, "h", "w", 3], T.UINT8),
    ]
    ports = {
        "ids": {"dtype": "int64", "shape": [1, "seq"]},
        "pos": {"dtype": "int64", "shape": [1, "seq"]},
        "photo": {"dtype": "uint8", "shape": [1, "h", "w", 3]},
    }
    results = {"logits": {"dtype": "float32", "shape": [1, "seq", vocab]}}
    feeds = {k: k for k in ports}
    takes = {"logits": "scores"}
    for i, (a, b) in enumerate(zip(decoder.input[3:], decoder.output[1:], strict=True)):
        _, heads, _, width = a.type.tensor_type.shape.dim
        shape = [1, heads.dim_value, "prior", width.dim_value]
        key = f"cache{i}"
        ports[key] = {"dtype": "float16", "shape": shape}
        inputs.append(info(a.name, shape, T.FLOAT16))
        feeds[a.name] = key
        new = [*shape[:2], "total", shape[3]]
        results[key] = {"dtype": "float16", "shape": new}
        outputs.append(info(b.name, new, T.FLOAT16))
        takes[b.name] = f"next{i}"
    used = {v for n in nodes for v in n.input}
    weights.extend(w for w in decoder.initializer if w.name in used)
    model = h.make_model(
        h.make_graph(nodes, "photo", inputs, outputs, weights),
        opset_imports=[h.make_opsetid("", 24)],
        ir_version=11,
    )
    onnx.checker.check_model(model)
    call = {"component": "decoder", "inputs": feeds, "outputs": takes}
    step = {
        "inputs": ports,
        "outputs": results,
        "body": [{"invoke": call}]
        + [
            {"emit": {"output": k, "value": v}}
            for k, v in zip(results, takes.values(), strict=True)
        ],
    }
    flags = {"add_special": False, "parse_special": True}
    params = {
        **flags,
        "tokenizer": "tokenizer.json",
        "chat": {**flags, "rgb": "photo", "template": "chat.jinja"},
        "ids": "ids",
        "positions": "pos",
        "logits": "logits",
        "feedback": "matching_zero",
        "vocab_size": vocab,
        "max_rows": cfg["text_config"]["max_position_embeddings"],
        "stop_ids": [config("generation_config.json")["eos_token_id"]],
        "sampling": {"select": "greedy"},
    }
    metadata = {
        "schema_version": "v3",
        "default": "step",
        "components": {"decoder": {"graph": "step.onnx"}},
        "programs": {"step": step},
        "interfaces": {
            "reply": {
                "program": "step",
                "contract": "pkg.nxrt.text.generate@1",
                "parameters": params,
            }
        },
    }
    # Expand only the template slot, never user text.
    boundary = "<fake_token_around_image>"
    template = config("chat_template.json")["chat_template"].replace(
        "<image>", boundary + "<global-img>" + "<image>" * tokens + boundary
    )
    # Keep weights in a stored archive member for file-backed loading.
    blob = bytearray()
    for tensor in model.graph.initializer:
        if len(tensor.raw_data) < 4096:
            continue
        blob.extend(bytes(-len(blob) % 4096))
        onnx.external_data_helper.set_external_data(
            tensor, "weights.bin", offset=len(blob), length=len(tensor.raw_data)
        )
        blob.extend(tensor.raw_data)
        tensor.ClearField("raw_data")
    entries = {
        "weights.bin": blob,
        "step.onnx": model.SerializeToString(),
        "inference_metadata.json": json.dumps(metadata).encode(),
        "tokenizer.json": (root / "tokenizer.json").read_bytes(),
        "chat.jinja": template.encode(),
    }
    with zipfile.ZipFile(output, "w") as z:
        for name, data in entries.items():
            entry = zipfile.ZipInfo(name)
            pad = -(z.fp.tell() + 30 + len(name) + 4) % 4096
            entry.extra = struct.pack("<HH", 65535, pad) + bytes(pad)
            z.writestr(entry, data)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
