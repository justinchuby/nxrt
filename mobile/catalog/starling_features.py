"""Streaming Kaldi-style fbank for the pinned Starling Zipformer export."""

import math
from pathlib import Path

import onnx
from google.protobuf import text_format
from onnx import TensorProto as T, helper


def build():
    nodes, constants = [], []

    def const(name, values, dims=None, dtype=T.FLOAT):
        constants.append(helper.make_tensor(name, dtype, [len(values)] if dims is None else dims, values))

    def ints(name, values, dims=None):
        const(name, values, dims, T.INT64)

    def op(name, kind, *inputs, **attrs):
        nodes.append(helper.make_node(kind, inputs, [name], **attrs))

    # 45 overlapping 25 ms frames. Center and pre-emphasize each separately.
    ints("starts", list(range(0, 45 * 160, 160)), [45, 1])
    ints("offsets", list(range(400)))
    op("indices", "Add", "starts", "offsets")
    op("frames", "Gather", "pcm", "indices")
    ints("last", [-1])
    op("mean", "ReduceMean", "frames", "last")
    op("centered", "Sub", "frames", "mean")
    ints("delays", [0] + list(range(399)))
    op("previous", "Gather", "centered", "delays", axis=1)
    const("coefficient", [0.97])
    op("history", "Mul", "previous", "coefficient")
    op("signal", "Sub", "centered", "history")
    ints("pads", [0, 0, 0, 112])
    op("padded", "Pad", "signal", "pads")
    op("audio", "Unsqueeze", "padded", "last")
    const("window", [(0.5 - 0.5 * math.cos(2 * math.pi * i / 399)) ** 0.85 for i in range(400)] + [0] * 112)
    ints("fft", [512], [])
    op("stft", "STFT", "audio", "fft", "window", "fft", onesided=1)
    op("squared", "Mul", "stft", "stft")
    op("power", "ReduceSum", "squared", "last", keepdims=0)
    # Unnormalized triangular filters in mel space, 20 Hz to Nyquist - 400 Hz.
    def mel(hz):
        return 1127 * math.log1p(hz / 700)

    step = (mel(7600) - mel(20)) / 81
    const("bin", [(mel(i * 16000 / 512) - mel(20)) / step for i in range(257)], [257, 1])
    const("centers", list(range(1, 81)))
    const("one", [1])
    op("delta", "Sub", "bin", "centers")
    op("distance", "Abs", "delta")
    op("triangle", "Sub", "one", "distance")
    op("filters", "Relu", "triangle")
    op("energy", "MatMul", "power", "filters")
    const("epsilon", [2**-23])
    op("guarded", "Max", "energy", "epsilon")
    op("logmel", "Log", "guarded")
    op("x", "Transpose", "logmel", perm=[1, 0, 2])
    port = helper.make_tensor_value_info
    graph = helper.make_graph(nodes, "starling_features", [port("pcm", T.FLOAT, [7440])],
                              [port("x", T.FLOAT, [1, 45, 80])], constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 29)])
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    Path(__file__).with_suffix(".onnx.textproto").write_text(text_format.MessageToString(build()))
