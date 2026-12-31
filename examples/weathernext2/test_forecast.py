"""Offline cross-check against a tiny randomly initialized Transformers model."""

import json
import os
import subprocess
import zipfile
from pathlib import Path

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
    check_package(tmp_path, cfg, cli, mask, model)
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
    processor = {
        "history": 2,
        "inputs": [
            {"name": name, "source": "history"}
            for name in ("100m_u_component_of_wind", "100m_v_component_of_wind")
        ],
    }
    with pytest.raises(
        ValueError, match="100m_u_component_of_wind.*100m_v_component_of_wind"
    ):
        initial_state(processor, sample)


def check_package(directory, cfg, cli, mask, model):
    from safetensors.torch import save_file
    from transformers import WeatherNext2FeatureExtractor

    keys = (
        "input_variables",
        "forcing_variables",
        "global_variables",
        "static_variables",
        "target_variables",
        "atmospheric_variables",
        "pressure_levels",
        "num_input_timesteps",
        "noise_channels",
        "time_step_hours",
        "grid_latitudes",
        "grid_longitudes",
    )
    config = {k: getattr(cfg, k) for k in keys}
    mean = {
        v: ([1.0] * len(cfg.pressure_levels) if v in cfg.atmospheric_variables else 1.0)
        for v in set(cfg.input_variables) | set(cfg.target_variables)
    }
    std = {k: ([2.0] * len(v) if isinstance(v, list) else 2.0) for k, v in mean.items()}
    config.update(
        mean_by_level=mean,
        stddev_by_level=std,
        diffs_stddev_by_level=std,
        nan_fill_values={"sea_surface_temperature": 269.0},
    )
    (directory / "preprocessor_config.json").write_text(json.dumps(config))
    (directory / "generation_config.json").write_text(
        json.dumps({"num_members": 2, "num_steps": 2})
    )
    save_file({"attention_mask": mask}, directory / "attention_mask.safetensors")
    package = directory / "forecast"
    processor = directory / "preprocessor_config.json"
    processor.write_text(json.dumps(config | {"time_step_hours": 12}))
    wrong = subprocess.run(
        [cli, "import", directory, "--package-dir", package],
        capture_output=True,
        text=True,
        check=False,
    )
    assert wrong.returncode and "disagree" in wrong.stderr and not package.exists()
    processor.write_text(json.dumps(config))
    for name in ("preprocessor_config.json", "generation_config.json", "attention_mask.safetensors"):
        file = directory / name
        hidden = file.rename(file.with_suffix(".missing"))
        try:
            result = subprocess.run(
                [cli, "import", directory, "--package-dir", package],
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode and name in result.stderr and not package.exists()
        finally:
            hidden.rename(file)
    subprocess.run([cli, "import", directory, "--package-dir", package], check=True)
    graph = onnx.load(package / "portable/graph-0.onnx", load_external_data=False).graph
    assert [v.name for v in graph.input] == [
        "grid_features",
        "global_features",
        "noise",
    ]
    assert any(
        v.name == "attention_mask" and v.external_data for v in graph.initializer
    )
    assert not any(
        f.is_symlink() or f.stat().st_nlink != 1
        for f in package.rglob("*")
        if f.is_file()
    )
    for f in directory.glob("*.safetensors"):
        f.rename(f.with_suffix(".hidden"))
    s = nxrt.load(package)
    for f in directory.glob("*.hidden"):
        f.rename(f.with_suffix(".safetensors"))
    io = s.describe()
    assert "parameters" not in io and io["transform"]["step_seconds"] == 21600
    assert s.inputs["noise"]["shape"] == [
        "steps",
        "batch",
        "members",
        cfg.noise_channels,
    ]
    assert s.inputs["state"]["required"]
    assert s.inputs["members"]["default"] == 2
    assert s.inputs["members"]["dtype"] == "uint64"
    assert io["exactly_one"] == [["seconds_since_epoch", "forcings"]]
    assert io["at_most_one"] == [["seed", "noise"]]
    assert s.outputs["temperature"]["shape"] == [
        "published_steps",
        "batch",
        "members",
        len(cfg.pressure_levels),
        3,
        4,
    ]
    proc = WeatherNext2FeatureExtractor(**config, attention_mask=mask)
    state = {}
    for k in cfg.input_variables:
        if k in cfg.forcing_variables:
            continue
        axes = [] if k in cfg.static_variables else [2, 2]
        if k in cfg.atmospheric_variables:
            axes.append(len(cfg.pressure_levels))
        state[k] = torch.randn(*axes, 3, 4).numpy()
    state["sea_surface_temperature"][:, :, :, 1] = np.nan
    first = np.array([0, 1728280800])
    times = first[:, None] + np.arange(-2, 2) * 21600
    clocks = proc.compute_forcings(times)
    noise = torch.randn(2, 2, 2, cfg.noise_channels)
    args = {"seconds_since_epoch": first.tolist(), "noise": noise.numpy()}
    actual = s.run({"state": state, **args})
    assert actual.keys() == set(cfg.target_variables)
    assert actual["temperature"].shape == (2, 2, 2, len(cfg.pressure_levels), 3, 4)
    expanded = {
        k: torch.as_tensor(v)
        if k in cfg.static_variables
        else torch.as_tensor(v).repeat_interleave(2, 0)
        for k, v in state.items()
    }
    expanded.update({k: v[:, :2].repeat_interleave(2, 0) for k, v in clocks.items()})
    with torch.no_grad():
        for i in range(2):
            valid = times[:, 2 + i].repeat(2)
            inputs = proc(
                expanded, seconds_since_epoch=valid, noise=noise[i].flatten(0, 1)
            )
            expected = proc.postprocess_forecasts(model(**inputs).prediction, expanded)
            for k, v in expected.items():
                np.testing.assert_allclose(
                    actual[k][i].reshape(v.shape),
                    v.numpy(),
                    atol=5e-5,
                    rtol=5e-5,
                    equal_nan=True,
                )
            expanded = proc.advance_state(expanded, expected, valid)
    selected = s.run(
        {
            "state": state,
            "forcings": {k: v.numpy() for k, v in clocks.items()},
            "noise": noise.numpy(),
            "last_only": True,
            "outputs": ["2m_temperature"],
        }
    )
    assert list(selected) == ["2m_temperature"]
    np.testing.assert_allclose(
        selected["2m_temperature"], actual["2m_temperature"][-1:], rtol=1e-5, atol=1e-5
    )
    options = {
        "seconds_since_epoch": first.tolist(),
        "steps": 1,
        "members": 1,
        "outputs": ["temperature"],
        "seed": 23,
    }
    one = s.run({"state": state, **options})["temperature"]
    assert one.shape[:3] == (1, 2, 1)
    archive = directory / "portable.nxrtpackage"
    with zipfile.ZipFile(archive, "w") as z:
        for path in (package / "portable").iterdir():
            z.write(path, path.name)
    packed = nxrt.load(archive)
    assert packed.describe() == io
    np.testing.assert_array_equal(
        packed.run({"state": state, **options})["temperature"], one
    )
    np.testing.assert_array_equal(
        one, s.run({"state": state, **options})["temperature"]
    )
    for bad in (
        {"steps": 0},
        {"members": 0},
        {"noise": noise.numpy()[0]},
        {"outputs": ["absent"]},
        {"seed": 1},
        {"forcings": {}},
        {"seconds_since_epoch": [0]},
    ):
        with pytest.raises(ValueError):
            s.run({"state": state, **args, **bad})

    # Change the external names without rebuilding the graph. Only the
    # package's application bindings determine how requests are interpreted.
    sidecar = package / "portable/inference_metadata.json"
    metadata = json.loads(sidecar.read_text())
    ports = metadata["interfaces"]["forecast"]["parameters"]["inputs"]
    ports["cycles"] = ports.pop("steps") | {"default": 1, "maximum": 1}
    ports["samples"] = ports.pop("members") | {"default": 1}
    ports["initial"] = ports.pop("state")
    ports["first"] = ports.pop("seconds_since_epoch")
    sidecar.write_text(json.dumps(metadata))
    renamed = nxrt.load(package)
    assert renamed.inputs["cycles"]["maximum"] == 1
    req = {"initial": state, "first": first, "seed": 23, "outputs": ["temperature"]}
    np.testing.assert_array_equal(renamed.run(req)["temperature"], one)
    for bad in ({"cycles": 2}, {"steps": 1}, {"samples": False}):
        with pytest.raises(ValueError):
            renamed.run(req | bad)

    for invalid in (
        {"cycles": ports["cycles"] | {"default": 2}},
        {"duplicate": ports["cycles"]},
        {"cycles": ports["cycles"] | {"minimum": 0}},
    ):
        metadata["interfaces"]["forecast"]["parameters"]["inputs"] = ports | invalid
        sidecar.write_text(json.dumps(metadata))
        with pytest.raises(ValueError):
            nxrt.load(package)
