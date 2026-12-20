# nxrt-ep-drift

This platform wheel ships the native plugin and ML Drift together. macOS uses
Metal. Linux and Windows default to OpenCL. With the Linux OpenGL ES backend
installed, select it with `ml_drift:opengl_es`. The operating system supplies the
GPU driver. Install the optional `onnxruntime` extra for ORT registration.

```python
import nxrt_ep_drift

path = nxrt_ep_drift.get_library_path()
nxrt_ep_drift.register()
```

Build from the nxrt source checkout. Follow the
[Drift build instructions](../../crates/nxrt-ep-drift-plugin/README.md)
to stage a fresh `drift-artifacts/` directory, then run
`python -m pip wheel --no-deps ./python/nxrt-ep-drift`.
The wheel contains the native libraries. No backend path variable is required.
