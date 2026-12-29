"""Offline cross-check against a tiny randomly initialized Transformers model."""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import nxrt
import onnx
import pytest
import torch
import xarray as xr
from forecast import initial_state
from transformers import WeatherNext2Config, WeatherNext2ForWeatherForecasting


def test_weather_step(tmp_path: Path):
    torch.manual_seed(13)
    cfg = WeatherNext2Config(
        grid_latitudes=3,
        grid_longitudes=4,
        mesh_splits=0,
        attention_bandwidth=5,
        num_grid_to_mesh_edges=18,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_hidden_layers=2,
        noise_channels=4,
        graph_config={
            "hidden_size": 8,
            "noise_channels": 4,
            "edge_hidden_size": 4,
            "aggregate_normalization": 4.0,
        },
    )
    model = WeatherNext2ForWeatherForecasting(cfg).eval()
    with torch.no_grad():
        geometry = model.model.geometry
        for key, value in geometry.named_buffers():
            if value.is_floating_point():
                value.normal_()
            elif key.endswith("senders"):
                value.copy_(torch.arange(value.numel()) % 12)
        geometry.grid_to_mesh_receivers.copy_(torch.arange(18) // 2)
        for param in model.parameters():
            param.uniform_(-0.25, 0.25)
    model.save_pretrained(tmp_path)
    # Some Transformers versions omit default settings on save. Export the
    # full manifest, as in the public checkpoint.
    cfg.to_json_file(tmp_path / "config.json", use_diff=False)
    graph = tmp_path / "model.onnx"
    cli = os.environ.get("NXRT_BIN", "nxrt")
    subprocess.run([cli, "import", tmp_path, "-o", graph], check=True)
    onnx.checker.check_model(str(graph))
    step = onnx.load(graph, load_external_data=False).graph
    # Only the irregular grid-to-mesh fan-in needs a scatter. All affine
    # projections consume their original bias directly as Gemm input C.
    assert sum(n.op_type == "ScatterND" for n in step.node) == 1
    assert not any(i.name.endswith("mesh_to_grid_receivers") for i in step.initializer)
    assert all(
        n.op_type == "Gemm" and pos == 2
        for n in step.node
        for pos, key in enumerate(n.input)
        if key.endswith(".bias")
    )
    assert sum(n.op_type == "Slice" for n in step.node) == 1  # remove mesh padding
    live = {o.name for o in step.output}
    for node in reversed(step.node):
        assert not live.isdisjoint(node.output), node.name
        live.update(node.input)
    assert all(i.name in live for i in step.initializer)
    session = nxrt.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    for batch in (1, 2):
        mask = torch.rand(3, 1, 5, 15) > 0.4
        mask[:, :, :, 5] = True
        inputs = {
            "grid_features": torch.randn(batch, cfg.num_grid_input_channels - 3, 3, 4),
            "global_features": torch.randn(batch, cfg.num_mesh_input_channels - 3),
            "noise": torch.randn(batch, cfg.noise_channels),
            "attention_mask": mask,
        }
        with torch.no_grad():
            ref = model(**inputs).prediction.numpy()
        (result,) = session.run(None, {k: v.numpy() for k, v in inputs.items()})
        np.testing.assert_allclose(result, ref, rtol=2e-5, atol=2e-5)
    config = json.loads((tmp_path / "config.json").read_text())
    config["graph_config"]["hidden_size"] += 1
    (tmp_path / "config.json").write_text(json.dumps(config))
    bad = tmp_path / "bad.onnx"
    run = subprocess.run(
        [cli, "import", tmp_path, "-o", bad],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode != 0 and "graph widths" in run.stderr and not bad.exists()


def test_missing_winds(tmp_path: Path):
    sample = tmp_path / "weather.nc"
    xr.Dataset(
        coords={"batch": [0], "time": [0, 1, 2], "level": [500], "lat": [0], "lon": [0]}
    ).to_netcdf(sample)
    processor = SimpleNamespace(
        num_input_timesteps=2,
        pressure_levels=[500],
        forcing_variables=["clock"],
        input_variables=[
            "clock",
            "100m_u_component_of_wind",
            "100m_v_component_of_wind",
        ],
    )
    with pytest.raises(
        ValueError, match="100m_u_component_of_wind.*100m_v_component_of_wind"
    ):
        initial_state(processor, sample)
