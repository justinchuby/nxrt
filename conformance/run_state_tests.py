"""Generate ONNX backend vectors, then replay the serialized cases on Native CPU."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from run_onnx_tests import read_tensor, write_tensor

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "kv_portable": 5,
    "kv_direct": 5,
    "kv_expanded": 5,
    "kv_explicit": 5,
    "kv_linear": 5,
    "kv_circular": 5,
    "kv_linear_explicit": 5,
    "kv_circular_explicit": 5,
    "kv_linear_expanded": 5,
    "kv_circular_expanded": 5,
    "kv_positions": 5,
    "kv_positions_explicit": 5,
    "kv_positions_expanded": 5,
    "philox_block": 3,
    "philox_tensor": 6,
    "philox_loop": 5,
    "state_verify": 2,
    "state_select": 29,
    "state_step": 26,
    "rnn": 5,
    "gru": 5,
    "lstm": 5,
    "window_drop": 11,
    "window_pad": 11,
}
# State copies, discrete results and Philox uniforms are exact.
TOLERANCE = {
    "context": 2e-5,
    "normal": 2e-6,
    "readout": 2e-5,
    "next_matrix": 2e-5,
    "trace": 2e-5,
    "sequence": 2e-5,
    "next_h": 2e-5,
    "next_c": 2e-5,
}


def generate(output: Path) -> Path:
    vectors = output / "backend"
    output.mkdir(parents=True, exist_ok=True)
    for example in ("state_kv", "state_rng", "state_recovery", "state_stream"):
        destination = output / "rng.onnx" if example == "state_rng" else output
        models = [destination]
        if example == "state_rng":
            models.extend([output / "rng_loop.onnx", output / "rng_tensor.onnx"])
        subprocess.run(
            [
                "cargo",
                "run",
                "--locked",
                "-p",
                "nxrt-mobius",
                "--example",
                example,
                "--",
                *models,
            ],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                ROOT / "scripts" / f"verify_{example}.py",
                *models,
                "--vectors",
                vectors,
            ],
            check=True,
        )
    return vectors


def arrays(dataset, ports, role):
    paths = [dataset / f"{role}_{i}.pb" for i in range(len(ports))]
    assert set(dataset.glob(f"{role}_*.pb")) == set(paths), dataset
    for path, port in zip(paths, ports, strict=True):
        proto = onnx.TensorProto.FromString(path.read_bytes())
        assert proto.name == port.name, (path, proto.name, port.name)
        yield onnx.numpy_helper.to_array(proto)


def datasets(directory, count):
    paths = [directory / f"test_data_set_{index}" for index in range(count)]
    assert set(directory.glob("test_data_set_*")) == set(paths), directory
    return paths


def check_outputs(dataset, ports, outputs, feeds):
    for port, got, want in zip(
        ports, outputs, arrays(dataset, ports, "output"), strict=True
    ):
        label = f"{dataset} output {port.name}"
        if port.name in TOLERANCE:
            tol = TOLERANCE[port.name]
            np.testing.assert_allclose(
                got, want, rtol=tol, atol=tol, strict=True, err_msg=label
            )
            if port.name in ("next_h", "next_c"):
                inactive = feeds["lens"] == 0
                prior = feeds[port.name.removeprefix("next_")]
                assert got[:, inactive].tobytes() == prior[:, inactive].tobytes(), label
            if port.name == "sequence":
                for lane, length in enumerate(feeds["lens"]):
                    assert not got[length:, :, lane].any(), label
        else:
            np.testing.assert_array_equal(got, want, strict=True, err_msg=label)


def replay(runner: Path, directory: Path, count: int):
    path = directory / "model.onnx"
    model = onnx.load(path)
    graph = model.graph
    imports = {o.domain: o.version for o in model.opset_import}
    explicit = "pkg.nxrt.state" in imports
    assert explicit == directory.name.endswith("_explicit"), (path, imports)
    for index, dataset in enumerate(datasets(directory, count)):
        # Each invocation starts empty so missing outputs cannot pass via stale files.
        with tempfile.TemporaryDirectory() as scratch:
            work = Path(scratch)
            names = (p.name for p in graph.input)
            feeds = dict(zip(names, arrays(dataset, graph.input, "input"), strict=True))
            for i, value in enumerate(feeds.values()):
                write_tensor(work / f"input_{i}.nxrt", value)
            if explicit and index == 0:
                refusal = subprocess.run(
                    [runner, path, work], check=False, capture_output=True, text=True
                )
                assert (
                    refusal.returncode == 3
                    and "requires explicit admission" in refusal.stdout
                ), refusal
                assert not list(work.glob("output_*.nxrt"))
            command = [runner, "--state"] if explicit else [runner]
            result = subprocess.run(
                [*command, path, work], check=False, capture_output=True, text=True
            )
            if (
                result.returncode
                or result.stdout.strip() != f"OK\t{len(graph.output)} outputs"
            ):
                raise RuntimeError(f"{dataset}: {result.stdout} {result.stderr}")
            outputs = (
                read_tensor(work / f"output_{i}.nxrt") for i in range(len(graph.output))
            )
            check_outputs(dataset, graph.output, outputs, feeds)
    print(f"{directory.name} passed {count} serialized datasets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runner", type=Path, required=True, help="built conformance_runner executable"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="directory for generated models and vectors",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("run Python without -O to enable conformance assertions")
    os.environ["NXRT_ORT_LIB"] = "/nonexistent/nxrt-no-ort"
    # A cached CI target may already contain old vectors. Only inspect
    # artifacts from this invocation, then retain them for other consumers.
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        vectors = generate(root)
        for name, count in CASES.items():
            replay(args.runner.resolve(), vectors / f"test_{name}", count)
        shutil.copytree(root, args.output, dirs_exist_ok=True)
    print(
        f"Passed {sum(CASES.values())} Native datasets and default-admission negative controls"
    )


if __name__ == "__main__":
    main()
