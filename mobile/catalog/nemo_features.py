# /// script
# dependencies = ["onnx==1.19.1"]
# ///
"""Generate the bundled 16 kHz mono waveform to NeMo feature graph."""

import math
from pathlib import Path

import onnx
from google.protobuf import text_format
from onnx import TensorProto, helper


def build() -> onnx.ModelProto:
    constants = []
    nodes = []

    def const(name, values, dims=None, dtype=TensorProto.FLOAT):
        if dims is None:
            dims = [len(values)]
        constants.append(helper.make_tensor(name, dtype, dims, values))

    def op(output, kind, *inputs, **attrs):
        nodes.append(helper.make_node(kind, inputs, [output], **attrs))

    def integer(name, values, dims=None):
        const(name, values, dims, TensorProto.INT64)

    # Zero-history preemphasis followed by centered, reflected STFT.
    integer("delay", [0, 1, 0, -1])
    const("coefficient", [0.97])
    op("previous", "Pad", "pcm", "delay")
    op("history", "Mul", "previous", "coefficient")
    op("emphasized", "Sub", "pcm", "history")
    integer("padding", [0, 256, 0, 256])
    op("padded", "Pad", "emphasized", "padding", mode="reflect")
    integer("last", [-1])
    op("signal", "Unsqueeze", "padded", "last")
    integer("hop", [160], [])
    integer("fft", [512], [])
    hann = [0.5 - 0.5 * math.cos(2 * math.pi * i / 399) for i in range(400)]
    const("window", [0] * 56 + hann + [0] * 56)
    op("spectrum", "STFT", "signal", "hop", "window", "fft", onesided=1)
    op("squares", "Mul", "spectrum", "spectrum")
    op("power", "ReduceSum", "squares", "last", keepdims=0)

    # Slaney triangular filters with area normalization. Keep the constants
    # compact and let the provider fold construction of the 257 x 80 bank.
    def hz(mel):
        if mel < 15:
            return mel * 200 / 3
        return 1000 * math.exp((mel - 15) * math.log(6.4) / 27)

    high = 15 + 27 * math.log(8) / math.log(6.4)
    edges = [hz(i * high / 81) for i in range(82)]
    const("freq", [i * 16000 / 512 for i in range(257)], [257, 1])
    const("left", edges[:-2])
    const("peak", edges[1:-1])
    const("right", edges[2:])
    const("two", [2])
    op("rise", "Sub", "freq", "left")
    op("fall", "Sub", "right", "freq")
    op("up", "Sub", "peak", "left")
    op("down", "Sub", "right", "peak")
    op("leading", "Div", "rise", "up")
    op("trailing", "Div", "fall", "down")
    op("triangle", "Min", "leading", "trailing")
    op("positive", "Relu", "triangle")
    op("width", "Sub", "right", "left")
    op("area", "Div", "two", "width")
    op("bank", "Mul", "positive", "area")
    op("energy", "MatMul", "power", "bank")
    const("floor", [2**-24])
    op("guarded", "Add", "energy", "floor")
    op("logmel", "Log", "guarded")
    op("features", "Transpose", "logmel", perm=[0, 2, 1])

    # Sample standard deviation per frequency, with epsilon outside sqrt.
    op("length", "Shape", "features", start=2)
    op("mean", "ReduceMean", "features", "last")
    op("centered", "Sub", "features", "mean")
    op("squared", "Mul", "centered", "centered")
    op("sum", "ReduceSum", "squared", "last")
    op("count", "Cast", "length", to=TensorProto.FLOAT)
    const("one", [1])
    op("dof", "Sub", "count", "one")
    op("variance", "Div", "sum", "dof")
    op("std", "Sqrt", "variance")
    const("epsilon", [1e-5])
    op("denominator", "Add", "std", "epsilon")
    op("audio_signal", "Div", "centered", "denominator")

    port = helper.make_tensor_value_info
    graph = helper.make_graph(
        nodes,
        "nemo_features",
        [port("pcm", TensorProto.FLOAT, [1, "samples"])],
        [
            port("audio_signal", TensorProto.FLOAT, [1, 80, "frames"]),
            port("length", TensorProto.INT64, [1]),
        ],
        constants,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    Path(__file__).with_suffix(".onnx.textproto").write_text(text_format.MessageToString(build()))
