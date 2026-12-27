# onnx-diffusers-importer

Inspect an immutable local Diffusers snapshot in Rust. This first interface
reads configuration files only. It never downloads models, runs Python or
maps weights. A successful inventory does not prove inference support.

```rust,no_run
use onnx_diffusers_importer::{inspect_diffusers, Limits, Role};
use std::path::Path;

let model = inspect_diffusers(Path::new("snapshot"), Limits::default())?;
println!("{:?} {}", model.pipeline, model.components[&Role::Denoiser].class);
# Ok::<(), anyhow::Error>(())
```

| Pipeline | Denoiser | Sequence conditioning | Latent input |
| --- | --- | --- | --- |
| Stable Diffusion | Conditional UNet | CLIP hidden states | VAE channels |
| Stable Diffusion XL | Conditional UNet | Concatenated CLIP hidden states | VAE channels |
| FLUX | Transformer | T5 hidden states plus separate CLIP pooled input | Four times VAE channels |

Supply materialized component directories and regular JSON files. The caller
must keep the snapshot immutable. Symlinked members, custom code and unknown
pipeline declarations are rejected. The inspector records declared safety
and watermark requirements. It does not execute them.
