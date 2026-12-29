# WeatherNext 2 Mini on nxrt

Run 17 autoregressive six-hour forecasts with the original FP32
[WeatherNext 2 Mini weights](https://huggingface.co/weathernext-community/weathernext2-mini)
and the public 1° HRES case from the
[Transformers example](https://huggingface.co/docs/transformers/model_doc/weathernext2).
The sample initializes at 00 UTC on October 7, 2024. The video follows the
Gulf of Mexico during Hurricane Milton. This is a historical model simulation
for research. Do not use it for safety decisions.

## Reproduce

Use the CLI and [Python extension](../../crates/nxrt-python/) built from
the same checkout. Run from the repository root in a Python 3.12 environment.
The optional check needs the Transformers model weights as well as its processor.

```sh
python -m pip install transformers==5.27.1 torch numpy "onnx>=1.24" xarray scipy h5py h5netcdf pillow matplotlib imageio-ffmpeg pytest
hf download weathernext-community/weathernext2-mini --revision d6dc14db73874d36285b9cfd34c4e1fd8723605c --local-dir mini
curl -fL 'https://storage.googleapis.com/dm_graphcast/weathernext2/dataset/source-hres_forecast_init-2024-10-07%2000%3A00%3A00_res-1.0_levels-13_steps-01.nc' -o hres.nc
curl -fL https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson -o land.json
nxrt import mini -o mini/model.onnx
python examples/weathernext2/forecast.py mini hres.nc mini/model.onnx fields.npz --check
python examples/weathernext2/render.py fields.npz land.json milton.mp4
```

The importer reads local config and SafeTensors directly. Keep the source files
immutable beside the loose graph. Use `--package-dir forecast` instead to copy
the backing file once and pass `forecast/portable/model.onnx` to the script.
Keep the matching feature extractor files, including `attention_mask.safetensors`,
available separately for both modes.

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

## Contract

The graph performs one normalized forecast step. It takes FP32 `grid_features`
[B,C,lat,lon], FP32 `global_features` [B,G], FP32 `noise` [B,Z] and the shared
boolean `attention_mask` [blocks,1,width,3×width]. It returns FP32 `prediction`
[B,targets,lat,lon]. Grid, geometry, levels and channel order come from the
checkpoint. B is symbolic. Each ensemble member needs its own draw.

The feature extractor handles field ordering, time-dependent forcings, missing
values, physical units and history updates. nxrt executes all neural network
steps. Only `--check` also runs the Transformers network for step one.
The check reports normalized errors including the count outside elementwise
atol=rtol=0.001. It gates relative L2 below 0.0001 and maximum absolute
error below 0.01 for this Mini case. These are numerical regression checks,
not estimates of meteorological skill.

The renderer uses the first member. Colors show 10 m wind speed. Tracers
illustrate direction. L marks the lowest sea level pressure grid cell within
101°W–69°W, 16°N–34°N. It can jump between systems and is not a cyclone
tracker. The display interpolates wind fields, sampled minima and positions
between six-hour outputs. The renderer is specific to this grid and case.

For an offline parity test with a random, tiny padded mesh and batch sizes
one and two, run `python -m pytest examples/weathernext2/test_forecast.py`.
Set `NXRT_BIN` to the built executable if it is not on PATH.

Model credit: Google DeepMind and Google Research, community Transformers
conversion by Hugging Face, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The graph adapts the original inference equations to ONNX.
Initial conditions: ECMWF HRES sample distributed by Google DeepMind.
Coastlines: [Natural Earth](https://www.naturalearthdata.com/).
