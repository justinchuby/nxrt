"""Freeze ONNX's deterministic LinearAttention-29 backend vectors.

Requires NumPy and ONNX. Run from any directory; writes the sibling fixture.
The pinned upstream source is Apache-2.0 (ONNX Project Contributors).
"""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

PIN = "622adf94d4e720142950aa8178f7357d52e63db0"
BASE = f"https://raw.githubusercontent.com/onnx/onnx/{PIN}/onnx"


DIGESTS = {
    "reference/ops/op_linear_attention.py": "ba6678dd9b96b3638220f6ccc93255c62baa75340540d8dc829bf886ac5a5b91",
    "backend/test/case/node/linear_attention.py": "8a2d59a1ea9136679a5469db53190d6fce67a94702eb6cb9256b5221ea555c9e",
}


def source(path):
    expected = DIGESTS[path]
    with urlopen(f"{BASE}/{path}", timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected upstream source for {path} at {PIN}")
    return data.decode()


def generate():
    ref = {}
    exec(source("reference/ops/op_linear_attention.py"), ref)
    lines = source("backend/test/case/node/linear_attention.py")
    start = lines.index("from onnx.reference.ops.op_linear_attention")
    lines = lines[:start] + lines[lines.index("\n_OPSET", start):]
    lines = lines.replace("from onnx.backend.test.case.base import Base\n", "")
    lines = lines.replace("from onnx.backend.test.case.node import expect\n", "")
    fixture = bytearray()

    def expect(node, inputs, outputs, name, opset_imports):
        assert opset_imports[0].version == 29
        attrs = {a.name: a for a in node.attribute}
        name = name.removeprefix("test_linear_attention_").encode()
        rule = attrs["update_rule"].s if "update_rule" in attrs else b"gated_delta"
        fixture.extend(bytes([len(name), len(rule), len(outputs)]))
        fixture.extend(name + rule)
        fixture.extend(attrs[a].i for a in ("q_num_heads", "kv_num_heads", "v_num_heads"))
        packed_inputs = iter(inputs)
        for array in [*(next(packed_inputs) if name else None for name in node.input), *outputs]:
            if array is None:
                fixture.append(0)
                continue
            width = array.dtype.itemsize
            assert width in (2, 4)
            fixture.extend(bytes([array.ndim, width, *array.shape]))
            fixture.extend(array.astype(np.dtype(f"<f{width}"), copy=False).tobytes())

    ns = dict(_RefLinearAttention=ref["LinearAttention"], Base=object, expect=expect)
    exec(lines, ns)
    ns["LinearAttention"].export_state_trajectory()
    ns["LinearAttention"].export_compact_value_heads()
    Path(__file__).with_name("linear_attention29.bin").write_bytes(fixture)


if __name__ == "__main__":
    generate()
