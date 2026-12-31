# WeatherNext 2 Mini on nxrt

Run 17 autoregressive six-hour forecasts with the original FP32
[WeatherNext 2 Mini weights](https://huggingface.co/weathernext-community/weathernext2-mini)
and the public 1° HRES case from the
[Transformers example](https://huggingface.co/docs/transformers/model_doc/weathernext2).
The sample initializes at 00 UTC on October 7, 2024. The video follows the
Gulf of Mexico during Hurricane Milton. This is a historical model simulation
for research. Do not use it for safety decisions.

## Reproduce

Use the CLI and [Python extension](../../crates/nxrt-python/) from the same
checkout, built with the default Python features. Run from the repository root.
Fetch the source once with the Hugging Face CLI. Import runs locally in Rust.

```sh
hf download weathernext-community/weathernext2-mini --revision d6dc14db73874d36285b9cfd34c4e1fd8723605c --local-dir mini
nxrt import mini --package-dir forecast
```

Move the entire `forecast` directory to the inference machine. The package
contains the graph, weights, fixed mesh mask, field transforms and generation
defaults. The mask is external ONNX initializer data, mapped with the weights
once per session. Keep the default weight export for a standalone package.
`--exclude-weights` creates references that require the original backing files.

The v3 declaration exposes a public normalized tensor program named `step`.
The optional `forecast` interface binds physical fields, clock features and
ensemble generation to this program. A loose export with `--metadata-out`
declares only the normalized step and requires the attention mask as an input.
Without a metadata request the loose graph has no inference declaration.

To smoke test an exported package with field means and a fixed clock on CPU,
run `NXRT_GRID_PACKAGE=forecast cargo test -p nxrt-engine --lib physical_checkpoint -- --ignored`.
Set `NXRT_GRID_REFERENCE` to a second package to compare every predicted field.

For direct import and offline parity, run
`NXRT_GRID_SOURCE=mini RUST_MIN_STACK=33554432 cargo test -p nxrt-cli --lib physical_grid_direct_and_moved -- --ignored --nocapture`.
This opt-in CPU test imports the checkpoint in memory and moves an exported
archive before opening it in a new process. It compares the final atmospheric
and surface temperatures for two forecast steps and two ensemble members
using the same seeded noise, synthetic history and clock. The reopened
request selects those two fields and the last step only.

The Python runtime needs nxrt and NumPy. This example uses xarray and a NetCDF
reader for physical observations. The last two commands render the video.

```sh
python -m pip install numpy xarray scipy h5py h5netcdf
curl -fL 'https://storage.googleapis.com/dm_graphcast/weathernext2/dataset/source-hres_forecast_init-2024-10-07%2000%3A00%3A00_res-1.0_levels-13_steps-01.nc' -o hres.nc
python examples/weathernext2/forecast.py forecast hres.nc fields.npz --steps 17 --seed 0
python -m pip install pillow matplotlib imageio-ffmpeg
curl -fL https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson -o land.json
python examples/weathernext2/render.py fields.npz land.json milton.mp4
```

## Application IO

```python
import nxrt
from examples.weathernext2.forecast import initial_state

session = nxrt.load("forecast")
print(session.inputs["state"]["fields"]["temperature"])
print(session.inputs["steps"])
spec = session.describe()["transform"]
state, first, lat, lon = initial_state(spec, "hres.nc")
result = session.run({
    "state": state, "seconds_since_epoch": first,
    "steps": 2, "members": 2, "seed": 42,
    "outputs": ["2m_temperature", "mean_sea_level_pressure"], "last_only": True,
})
print(result["2m_temperature"].shape)  # (1, 1, 2, 181, 360)
```

Reimport older step packages to obtain the application input declarations.
Use FP32 arrays in the checkpoint's physical units (temperature in K, pressure
in Pa, wind in m/s). Supply every `state` field listed by `describe()`. The
regular grid runs south to north, then east from 0° without duplicating 360°.
Pressure levels follow `pressure_levels_hpa` in order.

| Argument | Shape or meaning |
| --- | --- |
| Dynamic state | [batch, history, (pressure levels), height, width], oldest first |
| Static state | [height, width] shared by all conditions and members |
| `seconds_since_epoch` | One UTC Unix second per condition for the **first prediction**, six hours after the latest input |
| `forcings` | Alternative to timestamps. Supply all physical clock fields for both history and forecast, [batch, history + steps] for year and [batch, history + steps, width] for local day |
| `steps`, `members` | Positive runtime counts. Both public checkpoints default to one step and one member |
| `noise` | Optional [steps, batch, members, noise_channels] standard normal draws. Omit `seed` when supplying them |
| `seed` | Defaults to zero. Use explicit noise for cross-framework comparison because generators differ |
| `outputs` | Unique names from `session.outputs`. Omit for all variables |
| `last_only` | Retain just the final prediction, keeping the leading time axis at length one |

Results have axes [published steps, batch, members, (pressure levels), height,
width]. Member varies fastest within each initial condition on the graph.
For this sample the history is October 6 at 18 UTC and October 7 at 00 UTC.
The first prediction is October 7 at 06 UTC. A two-step final result is
valid at 12 UTC. Each call starts from the supplied state.

nxrt fills missing sea temperatures before normalization and restores the
missing mask in physical outputs. Each intermediate step updates the previous
physical field with its scaled residual and shifts normalized history. Static
planes stay in place. Selection avoids decoding unrequested diagnostics and
retaining unrequested frames. The network still produces its joint prediction
tensor and all fields needed for feedback. There is no feedback after the final
step. For large ensembles, split explicit noise along the member axis to bound
the graph batch size.

## Full-resolution inputs

The [0.25° checkpoint](https://huggingface.co/weathernext-community/weathernext2)
uses the same import command. Its public 721 × 1440 HRES sample lacks
`100m_u_component_of_wind` and `100m_v_component_of_wind`. Supply both
fields for both initial frames on the same grid and at the same valid times.
The 10 m winds are separate inputs. A mixed HRES and reanalysis fixture
can test inference but changes the initial conditions.

Check memory availability before running the full step. At batch one, the
boolean attention mask alone is 1.27 GB and a single FP32 mesh-to-grid
message tensor is 9.57 GB. Peak memory depends on provider scheduling,
temporary buffers and retained allocations. The Mini example above targets
machines that cannot fit the full graph.

## Low-level interface and verification

`nxrt import mini -o step.onnx` retains the original normalized interface.
Keep its source weights alongside the loose graph. It accepts FP32
`grid_features` [B,C,H,W], `global_features` [B,G], `noise` [B,Z] and a
shared boolean `attention_mask` [blocks,1,width,3×width]. The packaged graph
binds that mask internally. Both return normalized FP32 `prediction`
[B,targets,H,W]. Mini uses 180 grid channels and 101 target planes. The
full checkpoint uses 184 and 103. Both have six global features and 32
noise channels. The leading axis B is dynamic.

The renderer uses the first member. Colors show 10 m wind speed. Tracers
illustrate direction. L marks the lowest sea level pressure grid cell within
101°W–69°W, 16°N–34°N. It can jump between systems and is not a cyclone
tracker. The display interpolates wind fields, sampled minima and positions
between six-hour outputs. The renderer is specific to this grid and case.

For a separate development check, install the reference dependencies in
a test environment with the extension and NetCDF dependencies. Set `NXRT_BIN`
to the built CLI if necessary. The test covers the loose graph and compares
two steps, two initial conditions and two ensemble members to Transformers.

```sh
python -m pip install transformers==5.27.1 torch "onnx>=1.24" pytest
python -m pytest examples/weathernext2/test_forecast.py
```

Model credit: Google DeepMind and Google Research, community Transformers
conversion by Hugging Face, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The graph adapts the original inference equations to ONNX.
Initial conditions: ECMWF HRES sample distributed by Google DeepMind.
Coastlines: [Natural Earth](https://www.naturalearthdata.com/).
