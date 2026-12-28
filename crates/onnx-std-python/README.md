# onnx-std Python bindings

`onnx_std` is the Python extension for the `onnx-std` ONNX serialization
library. It provides an opaque `Model` handle plus binary protobuf, readable
text, protobuf JSON, and protobuf TextFormat round-trips.

The distribution name is `onnx-std`; the import name is `onnx_std`, so it does
not collide with the `onnx` package.

## Install

From this directory, install directly with pip:

```bash
python -m pip install .
```

For development, create/activate a virtual environment and use maturin:

```bash
python -m pip install maturin
maturin develop
```

The extension uses PyO3's stable ABI with a minimum CPython version of 3.10.

## Quickstart

```python
from pathlib import Path

import onnx_std

model = onnx_std.load_model("model.onnx")  # str, os.PathLike, or bytes

# onnx-std readable text DSL
text = onnx_std.to_text(model)
model_from_text = onnx_std.from_text(text)

# Canonical ONNX protobuf JSON
json_document = onnx_std.to_json(model)
model_from_json = onnx_std.from_json(json_document)

# Protobuf TextFormat (.onnxtxt/.pbtxt)
textproto = onnx_std.to_textproto(model)
model_from_textproto = onnx_std.from_textproto(textproto)

onnx_std.save_model(model_from_textproto, Path("roundtrip.onnx"))

# Return a converted copy, leaving the input model untouched.
converted = onnx_std.convert_version(model, target_opset=onnx_std.TARGET_OPSET)
onnx_std.save_model(converted, "opset29.onnx")

# Upgrade the separately versioned ONNX ML domain to its latest opset.
# The standard-domain import stays as declared.
ml_converted = onnx_std.convert_version(model, domain="ai.onnx.ml")
```

Conversion is transactional: an operator whose semantics cannot be proven
compatible raises `ValueError` with its scope, operator and revision. Custom
domains retain their own opset imports; downgrades are not supported. The
supported conversion targets are the default domain (`ai.onnx`, latest 29) and
`ai.onnx.ml` (latest 5).

The readable text DSL describes graph structure but intentionally replaces
initializer payloads with typed placeholders. Use JSON, TextProto, or binary
protobuf when tensor bytes must be preserved.

Raw protobuf bytes are accepted directly:

```python
model = onnx_std.load_model(Path("model.onnx").read_bytes())
```

Pass a filesystem path, rather than bytes, for models with external tensor
data so relative external-data paths resolve beside the model.

### Load a ProtoJSON path

```python
import onnx_std

model = onnx_std.load_model("model.onnx.json")
```

The case-insensitive compound suffix selects protobuf JSON. Keep external
weights beside the source at their declared relative paths. For an in-memory
JSON string use `onnx_std.from_json`. Byte inputs use binary protobuf. `save_model` selects the
representation from the destination just like `load_model`. Save next to the
original to keep relative external weight references valid.

```python
onnx_std.save_model(model, "copy.onnx")
onnx_std.save_model(model, "copy.onnx.textproto")
onnx_std.save_model(model, "copy.onnx.json")
```
