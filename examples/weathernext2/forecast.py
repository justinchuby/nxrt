"""Roll a WeatherNext 2 step graph forward from the public HRES example."""

import argparse
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from transformers import WeatherNext2FeatureExtractor


def initial_state(processor, sample):
    data = xr.load_dataset(sample).sortby("lat")
    count = processor.num_input_timesteps
    initial = data.isel(time=slice(0, count)).sel(level=processor.pressure_levels)
    initial = initial.transpose("batch", "time", "level", "lat", "lon")
    missing = (
        set(processor.input_variables) - set(processor.forcing_variables) - set(initial)
    )
    if missing:
        raise ValueError(
            f"{sample} lacks required weather fields {sorted(missing)}. "
            "Supply all conditioning frames on the checkpoint grid or use a matching checkpoint."
        )
    state = {
        key: initial[key].values.astype(np.float32)
        for key in processor.input_variables
        if key not in processor.forcing_variables
    }
    times = data.datetime.values.astype("datetime64[s]").astype(np.int64)
    state.update(processor.compute_forcings(times[:, :count]))
    return state, times[:, count], data.lat.values, data.lon.values


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("graph", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=17)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--check", action="store_true", help="compare first step against Transformers"
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    import nxrt

    processor = WeatherNext2FeatureExtractor.from_pretrained(
        args.checkpoint, local_files_only=True
    )
    state, valid, lat, lon = initial_state(processor, args.sample)
    rng = torch.Generator().manual_seed(args.seed)
    session = nxrt.InferenceSession(str(args.graph), providers=["CPUExecutionProvider"])
    fields = {
        key: []
        for key in (
            "mean_sea_level_pressure",
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
        )
    }
    times = []
    for i in range(args.steps):
        inputs = processor(state, seconds_since_epoch=valid, generator=rng)
        feeds = {k: np.ascontiguousarray(v.numpy()) for k, v in inputs.items()}
        (prediction,) = session.run(["prediction"], feeds)
        if not np.isfinite(prediction).all():
            raise ValueError(f"nonfinite prediction at step {i + 1}")
        if args.check and i == 0:
            from transformers import WeatherNext2ForWeatherForecasting

            reference = (
                WeatherNext2ForWeatherForecasting.from_pretrained(
                    args.checkpoint, local_files_only=True
                )
                .eval()(**inputs)
                .prediction.numpy()
            )
            diff = np.abs(prediction - reference)
            print(
                f"Normalized output error: MAE {diff.mean():.6g}, max {diff.max():.6g}"
            )
            # Check both the complete normalized field and its worst outlier.
            relative = np.linalg.norm(diff) / max(np.linalg.norm(reference), 1e-12)
            print(
                f"Relative L2 {relative:.6g}, elements outside atol=rtol=1e-3: {np.count_nonzero(diff > 1e-3 + 1e-3 * np.abs(reference))}"
            )
            if not (relative < 1e-4 and diff.max() < 0.01):
                raise ValueError(
                    "First-step normalized forecast deviates from Transformers"
                )
        forecast = processor.postprocess_forecasts(torch.from_numpy(prediction), state)
        for key, frames in fields.items():
            frames.append(forecast[key][0].numpy())
        times.append(valid[0])
        print(
            f"{i + 1}/{args.steps} valid {np.datetime64(int(valid[0]), 's')} UTC",
            flush=True,
        )
        state = processor.advance_state(state, forecast, valid)
        valid = valid + processor.time_step_hours * 3600
    np.savez(args.output, lat=lat, lon=lon, valid=times, **fields)


if __name__ == "__main__":
    main()
