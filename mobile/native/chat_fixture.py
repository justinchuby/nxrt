"""Build mobile text packages and their synthetic offline pins from a V3 logits program with growing feedback."""

import hashlib
import json
import struct
import zipfile
from io import BytesIO
from pathlib import Path

TEMPLATE = (
    "{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}"
    "{% if add_generation_prompt %}assistant{% endif %}"
)

TOKENIZER = {
    "version": "1.0",
    "pre_tokenizer": {"type": "WhitespaceSplit"},
    "added_tokens": [
        {
            "id": 5,
            "content": "[EOS]",
            "special": True,
            "normalized": False,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
        }
    ],
    "model": {
        "type": "WordLevel",
        "vocab": {
            "[UNK]": 0,
            "user": 1,
            "hello": 2,
            "assistant": 3,
            "reply": 4,
            "[EOS]": 5,
        },
        "unk_token": "[UNK]",
    },
}

# Append only consumed IDs' embeddings. Positive history selects reply,
# negative history selects EOS. All scores are produced by the graph.
GRAPH = b"""ir_version: 11
opset_import { version: 21 }
graph {
  name: "history"
  input { name:"tokens" type { tensor_type { elem_type:7 shape { dim {dim_value:1} dim {dim_param:"seq"} } } } }
  input { name:"past" type { tensor_type { elem_type:1 shape { dim {dim_value:1} dim {dim_param:"prior"} dim {dim_value:1} } } } }
  initializer { name:"embeddings" data_type:1 dims:6 dims:1 float_data:[0,-5,8,0,-8,0] }
  initializer { name:"axis" data_type:7 dims:1 int64_data:1 }
  initializer { name:"head" data_type:1 dims:6 float_data:[0,0,0,0,1,-1] }
  node { op_type:"Gather" input:"embeddings" input:"tokens" output:"current" }
  node { op_type:"Concat" input:"past" input:"current" output:"present" attribute { name:"axis" type:INT i:1 } }
  node { op_type:"ReduceSum" input:"present" input:"axis" output:"sum" }
  node { op_type:"Mul" input:"sum" input:"head" output:"scores" }
  output { name:"present" type { tensor_type { elem_type:1 shape { dim {dim_value:1} dim {dim_param:"total"} dim {dim_value:1} } } } }
  output { name:"scores" type { tensor_type { elem_type:1 shape { dim {dim_value:1} dim {dim_value:1} dim {dim_value:6} } } } }
}
"""


# Respond with the dominant channel, then EOS. Read the last consumed
# embedding so previous replies in the template do not terminate a new turn.
PHOTO_GRAPH = b"""ir_version: 11
opset_import { version: 29 }
graph {
  name: "image_chat"
  input { name:"pixels" type { tensor_type { elem_type:2 shape { dim {dim_value:1} dim {dim_param:"h"} dim {dim_param:"w"} dim {dim_value:3} } } } }
  input { name:"tokens" type { tensor_type { elem_type:7 shape { dim {dim_value:1} dim {dim_param:"seq"} } } } }
  input { name:"past" type { tensor_type { elem_type:1 shape { dim {dim_value:1} dim {dim_param:"prior"} dim {dim_value:1} } } } }
  initializer { name:"embeddings" data_type:1 dims:6 dims:1 float_data:[1,1,1,0,1,1] }
  initializer { name:"last" data_type:7 dims:1 int64_data:-1 }
  initializer { name:"spatial" data_type:7 dims:2 int64_data:1 int64_data:2 }
  initializer { name:"head" data_type:1 dims:6 float_data:[0,0,0,0,0,512] }
  initializer { name:"project" data_type:1 dims:3 dims:6 float_data:[0,1,0,0,0,0, 0,0,1,0,0,0, 0,0,0,0,1,0] }
  node { op_type:"Gather" input:"embeddings" input:"tokens" output:"current" }
  node { op_type:"Concat" input:"past" input:"current" output:"present" attribute { name:"axis" type:INT i:1 } }
  node { op_type:"Gather" input:"present" input:"last" output:"state" attribute { name:"axis" type:INT i:1 } }
  node { op_type:"Mul" input:"state" input:"head" output:"stop" }
  node { op_type:"Cast" input:"pixels" output:"rgb" attribute { name:"to" type:INT i:1 } }
  node { op_type:"ReduceMean" input:"rgb" input:"spatial" output:"channels" attribute { name:"keepdims" type:INT i:0 } }
  node { op_type:"MatMul" input:"channels" input:"project" output:"color" }
  node { op_type:"Add" input:"stop" input:"color" output:"scores" }
  output { name:"present" type { tensor_type { elem_type:1 shape { dim {dim_value:1} dim {dim_param:"total"} dim {dim_value:1} } } } }
  output { name:"scores" type { tensor_type { elem_type:1 shape { dim {dim_value:1} dim {dim_value:1} dim {dim_value:6} } } } }
}
"""


def build(
    max_rows: int,
    *,
    multiple: bool = False,
    completion_only: bool = False,
    photo: bool = False,
) -> bytes:
    step = {
        "inputs": {
            "ids": {"dtype": "int64", "shape": [1, "seq"]},
            "history": {"dtype": "float32", "shape": [1, "prior", 1]},
        },
        "outputs": {
            "logits": {"dtype": "float32", "shape": [1, 1, 6]},
            "history": {"dtype": "float32", "shape": [1, "total", 1]},
        },
        "body": [
            {
                "invoke": {
                    "component": "decoder",
                    "inputs": {"tokens": "ids", "past": "history"},
                    "outputs": {"present": "next", "scores": "row"},
                }
            },
            {"emit": {"value": "next", "output": "history"}},
            {"emit": {"value": "row", "output": "logits"}},
        ],
    }
    parameters = {
        "tokenizer": "tokenizer.json",
        "chat": {
            "template": "chat.jinja",
            "add_special": False,
            "parse_special": False,
        },
        "add_special": False,
        "parse_special": False,
        "ids": "ids",
        "logits": "logits",
        "feedback": "matching_zero",
        "max_rows": max_rows,
        "vocab_size": 6,
        "stop_ids": [5],
        "sampling": {"select": "greedy"},
    }
    metadata = {
        "schema_version": "v3",
        "default": "step",
        "components": {"decoder": {"graph": "step.onnx.textproto"}},
        "programs": {"step": step},
        "interfaces": {
            "reply": {
                "program": "step",
                "contract": "pkg.nxrt.text.generate@1",
                "parameters": parameters,
            }
        },
    }
    if completion_only:
        del parameters["chat"]
    elif multiple:
        del metadata["default"]
        raw = {**parameters, "max_rows": 6}
        del raw["chat"]
        metadata["interfaces"]["complete"] = {
            **metadata["interfaces"]["reply"],
            "parameters": raw,
        }
    template, graph, tokenizer = TEMPLATE, GRAPH, TOKENIZER
    if photo:
        parameters["chat"]["rgb"] = "photo"
        step["inputs"]["photo"] = {"dtype": "uint8", "shape": [1, "h", "w", 3]}
        step["body"][0]["invoke"]["inputs"]["pixels"] = "photo"
        graph = PHOTO_GRAPH
        template = (
            "{% for m in messages %}{% if m.content is string %}{{ m.content }} "
            "{% else %}{% for p in m.content %}{% if p.type == 'image' %}image "
            "{% else %}{{ p.text }} {% endif %}{% endfor %}{% endif %}{% endfor %}assistant"
        )
        tokenizer = {
            **TOKENIZER,
            "model": {
                **TOKENIZER["model"],
                "vocab": {
                    "[UNK]": 0,
                    "red": 1,
                    "green": 2,
                    "assistant": 3,
                    "blue": 4,
                    "[EOS]": 5,
                },
            },
        }
    entries = {
        "chat.jinja": template.encode(),
        "step.onnx.textproto": graph,
        "inference_metadata.json": json.dumps(metadata, separators=(",", ":")).encode(),
        "tokenizer.json": json.dumps(tokenizer, separators=(",", ":")).encode(),
    }
    if completion_only:
        del entries["chat.jinja"]
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            padding = -(buffer.tell() + 30 + len(name) + 4) % 4096
            info.extra = struct.pack("<HH", 0xFFFF, padding) + bytes(padding)
            archive.writestr(info, data)
    return buffer.getvalue()


if __name__ == "__main__":
    root = Path(__file__).parent
    (root / "tests/photoChat.nxrtpackage").write_bytes(build(4096, photo=True))
    for name, data in (
        ("generation", build(6)),
        ("dual", build(4096, multiple=True)),
        ("chat", build(4096)),
        ("completion", build(6, completion_only=True)),
    ):
        digest = hashlib.sha256(data).hexdigest()
        pin = {
            "repository": "org/demo",
            "revision": digest[:40],
            "filename": "nested/model.nxrtpackage",
            "bytes": len(data),
            "sha256": digest,
        }
        (root / f"{name}.nxrtpackage").write_bytes(data)
        (root / f"{name}.pin.json").write_text(json.dumps(pin, indent=2) + "\n")
