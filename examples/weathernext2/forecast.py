"""Read HRES physical fields and forecast with a self-contained nxrt package."""

import argparse
from pathlib import Path

import numpy as np
import nxrt
import xarray as xr


def initial_state(spec, sample):
    names = [f["name"] for f in spec["inputs"] if f["source"] in {"history", "static"}]
    count = spec["history"]
    with xr.open_dataset(sample) as data:
        missing = set(names) - set(data)
        if missing:
            raise ValueError(
                f"{sample} lacks required weather fields {sorted(missing)}. "
                "Supply all conditioning frames on the checkpoint grid or use a matching checkpoint."
            )
        initial = (
            data[names]
            .isel(time=slice(0, count))
            .sortby("lat")
            .sel(level=spec["pressure_levels_hpa"])
        )
        lat, lon = initial.lat.values, initial.lon.values
        if not (
            np.array_equal(lat, np.linspace(-90, 90, spec["height"]))
            and np.array_equal(lon, np.arange(spec["width"]) * 360 / spec["width"])
        ):
            raise ValueError(
                "Expected a regular global grid from the South Pole and 0° east"
            )
        times = data.datetime.isel(time=slice(0, count)).values.astype("datetime64[s]")
        if (
            np.isnat(times).any()
            or times.shape[1] != count
            or not np.all(np.diff(times.astype(np.int64)) == spec["step_seconds"])
        ):
            raise ValueError(
                "Expected consecutive UTC conditioning frames at the package cadence"
            )
        initial = initial.transpose("batch", "time", "level", "lat", "lon")
        state = {
            name: np.ascontiguousarray(initial[name].values, dtype=np.float32)
            for name in names
        }
    return state, times[:, -1].astype(np.int64) + spec["step_seconds"], lat, lon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=17)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    session = nxrt.load(args.package)
    spec = session.describe()["transform"]
    state, first, lat, lon = initial_state(spec, args.sample)
    if len(first) != 1:
        parser.error("The video example takes a single initial condition")
    fields = session.run(
        {
            "state": state,
            "seconds_since_epoch": first,
            "steps": args.steps,
            "seed": args.seed,
            "members": 1,
            "outputs": [
                "mean_sea_level_pressure",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
            ],
        }
    )
    valid = first[0] + np.arange(args.steps) * spec["step_seconds"]
    np.savez(
        args.output,
        lat=lat,
        lon=lon,
        valid=valid,
        **{k: v[:, 0, 0] for k, v in fields.items()},
    )


if __name__ == "__main__":
    main()
