"""Compare two resident sessions with automatic model rotation on macOS or Linux."""

import fcntl
import itertools
import json
import os
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from google.protobuf import text_format

ROOT = Path(__file__).resolve().parents[3]


def make_peer(peer: Path) -> None:
    """Widen only the feed-forward layer, keeping the tokenizer and state ABI."""
    source = ROOT / "tests/fixtures/tiny-llm"
    for name in ("inference_metadata.yaml", "tokenizer.json"):
        shutil.copy(source / name, peer / name)
    model = text_format.Parse(
        (source / "model.onnx.textproto").read_text(), onnx.ModelProto()
    )
    width = 262144
    rng = np.random.default_rng(4186)
    changed = 0
    for tensor in model.graph.initializer:
        if ".mlp." in tensor.name and 32 in tensor.dims:
            shape = tuple(width if d == 32 else d for d in tensor.dims)
            values = rng.standard_normal(shape, dtype=np.float32) * np.float32(0.001)
            tensor.CopyFrom(onnx.numpy_helper.from_array(values, tensor.name))
            changed += 1
    assert changed == 3
    for value in model.graph.value_info:
        if ".mlp." in value.name:
            for dim in value.type.tensor_type.shape.dim:
                if dim.dim_value == 32:
                    dim.dim_value = width
    onnx.save_model(
        model,
        peer / "model.onnx.textproto",
        save_as_external_data=True,
        location="weights.bin",
    )


def run(peer: Path, limit: int) -> dict:
    env = dict(
        os.environ,
        NXRT_TRACE_MODELS=str(limit),
        NXRT_TRACE_PEER=str(peer),
        NXRT_ORT_LIB="/nonexistent/nxrt-no-ort",
        RUST_MIN_STACK="16777216",
    )
    exe = str(ROOT / "bazel-bin/_nxrt-serving-test")
    with tempfile.TemporaryFile() as out:
        pid = os.posix_spawn(
            exe,
            [exe, "--ignored", "--nocapture", "model_rotation_trace"],
            env,
            file_actions=[(os.POSIX_SPAWN_DUP2, out.fileno(), 1)],
        )
        _, status, usage = os.wait4(pid, 0)
        out.seek(0)
        log = out.read().decode()
    if status:
        raise RuntimeError(log)
    trace = json.loads(
        next(
            line.removeprefix("ROTATION ")
            for line in log.splitlines()
            if line.startswith("ROTATION ")
        )
    )
    assert len(trace) == 8
    assert sum(row["miss"] for row in trace) == (7 if limit == 1 else 1)
    # Readiness includes the previous owner's park and the next load + bind.
    switches = [
        a["park_us"] + b["load_us"] + b["bind_us"]
        for a, b in itertools.pairwise(trace)
        if b["turn"]
    ]
    return {
        "limit": limit,
        "rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "median_switch_us": statistics.median(switches),
        "trace": trace,
    }


def main() -> None:
    os.chdir(ROOT / "crates/nxrt-serving")
    with (
        tempfile.TemporaryDirectory() as folder,
        open(f"/tmp/onnx-genai-hostlock-{sys.platform}.flock", "a") as lock,
    ):
        make_peer(Path(folder))
        fcntl.flock(lock, fcntl.LOCK_EX)
        reference = None
        for limit in (2, 1, 1, 2, 2, 1):
            result = run(Path(folder), limit)
            outputs = [(r["model"], r["cursor"], r["tokens"]) for r in result["trace"]]
            if reference is None:
                reference = outputs
            assert outputs == reference, outputs
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
