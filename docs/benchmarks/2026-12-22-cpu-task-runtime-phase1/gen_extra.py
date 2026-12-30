#!/usr/bin/env python3
"""ConvTranspose and large-input host-copy models for the task-runtime gate.

usage: gen_extra.py OUT_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def save(graph, name):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, str(out / f"{name}.onnx"))


# (name, cin, cout, hw, kernel, stride, pad, group)
for name, cin, cout, hw, k, s, p, g in [
    ("convt_vae_c512_h64_k4s2", 512, 256, 64, 4, 2, 1, 1),
    ("convt_unet_c256_h128_k3s1", 256, 128, 128, 3, 1, 1, 1),
    ("convt_seg_c128_h32_k2s2", 128, 64, 32, 2, 2, 0, 1),
    ("convt_gan_c1024_h8_k4s2", 1024, 512, 8, 4, 2, 1, 1),
]:
    w = (rng.standard_normal((cin, cout // g, k, k)) * 0.02).astype(np.float32)
    ohw = (hw - 1) * s - 2 * p + k
    node = helper.make_node(
        "ConvTranspose", ["x", "w"], ["y"], strides=[s, s], pads=[p, p, p, p], group=g
    )
    graph = helper.make_graph(
        [node],
        name,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, cin, hw, hw])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, cout, ohw, ohw])],
        initializer=[numpy_helper.from_array(w, "w")],
    )
    save(graph, name)

# Large graph inputs: the input binding copy dominates a cheap elementwise op.
for mib in (4, 16, 64):
    elems = mib * (1 << 20) // 4
    shape = [elems // 1024, 1024]
    node = helper.make_node("Relu", ["x"], ["y"])
    graph = helper.make_graph(
        [node],
        f"copy_{mib}mib",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
    )
    save(graph, f"copy_relu_{mib}mib")
print("ok")
