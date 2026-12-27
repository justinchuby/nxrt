//! Explicit component-local SafeTensors selection. Dtype comes from the
//! container header, never the filename or an execution precision setting.
use super::*;
use nxrt_loader::{InspectedSafeTensors, SafeTensorsLayout};

#[derive(Clone, Copy, Debug)]
pub struct WeightLimits {
    pub max_shards: usize,
    pub max_index_bytes: usize,
    pub max_header_bytes: usize,
}

impl Default for WeightLimits {
    fn default() -> Self {
        Self {
            max_shards: 1024,
            max_index_bytes: 64 << 20,
            max_header_bytes: 64 << 20,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Shards {
    #[serde(rename = "metadata")]
    _metadata: Option<serde::de::IgnoredAny>,
    #[serde(deserialize_with = "nxrt_loader::deserialize_safetensors_weight_map")]
    weight_map: BTreeMap<String, String>,
}

impl Inventory {
    /// Inspect and pin the requested variant of one component. None selects
    /// only the unsuffixed checkpoint. No fallback to pickle or other variants.
    /// Call admit on the result with an explicit mapping authority to bind it.
    pub fn inspect_weights(
        &self,
        role: Role,
        variant: Option<&str>,
        limits: WeightLimits,
    ) -> Result<InspectedSafeTensors> {
        let component = self.components.get(&role).with_context(|| {
            format!(
                "{role:?} is absent in {:?}; select an inventoried component",
                self.pipeline
            )
        })?;
        component.inspect_weights(role, variant, limits)
    }
}
impl Component {
    pub(super) fn inspect_weights(
        &self,
        role: Role,
        variant: Option<&str>,
        limits: WeightLimits,
    ) -> Result<InspectedSafeTensors> {
        let stem = match role {
            Role::Autoencoder | Role::Denoiser => "diffusion_pytorch_model",
            Role::TextEncoder | Role::SecondTextEncoder | Role::SafetyChecker => "model",
            _ => {
                bail!("{role:?} has no learned SafeTensors weights; read its configuration instead")
            }
        };
        let root = self
            .config_path
            .parent()
            .context("missing component directory; inspect a local snapshot")?;
        ensure!(
            fs::symlink_metadata(root)?.is_dir(),
            "{} is no longer a local directory; inspect the immutable snapshot again",
            root.display()
        );
        let suffix = match variant {
            None => String::new(),
            Some(v) => {
                ensure!(
                    !v.is_empty()
                        && v.len() <= 64
                        && v.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')),
                    "invalid variant {v:?}; use a short filename token such as fp16"
                );
                format!(".{v}")
            }
        };
        let single = format!("{stem}{suffix}.safetensors");
        let index = format!("{single}.index.json");
        let alternate = format!("{stem}.safetensors.index{suffix}.json");
        let mut candidates = vec![&single, &index];
        if alternate != index {
            candidates.push(&alternate);
        }
        let mut selected = None;
        for name in &candidates {
            let file = root.join(name);
            match fs::symlink_metadata(&file) {
                Ok(meta) => {
                    ensure!(
                        meta.is_file(),
                        "{} must be a regular file; materialize the selected SafeTensors variant",
                        file.display()
                    );
                    ensure!(
                        selected.is_none(),
                        "ambiguous {role:?} variant in {}: found {selected:?} and {name}; keep exactly one SafeTensors layout",
                        root.display()
                    );
                    selected = Some(*name);
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("cannot inspect {}; check directory access", file.display())
                    });
                }
            }
        }
        let name = selected.with_context(|| {
            format!(
                "missing {role:?} weights in {}; supply exactly one of {candidates:?}",
                root.display()
            )
        })?;
        let shards: Shards;
        let layout = if name == &single {
            SafeTensorsLayout::Single(name)
        } else {
            shards = read_json(
                &root.join(name),
                Limits {
                    max_config_bytes: limits.max_index_bytes,
                },
            )?;
            let members = shards
                .weight_map
                .values()
                .collect::<std::collections::BTreeSet<_>>();
            ensure!(
                members.len() <= limits.max_shards,
                "{name} references {} shards; raise max_shards or select a smaller checkpoint",
                members.len()
            );
            for member in members {
                ensure!(
                    !member.contains(['/', '\\', ':']) && member.ends_with(".safetensors"),
                    "{name}: invalid shard {member:?}; use local SafeTensors filenames"
                );
                ensure!(
                    fs::symlink_metadata(root.join(member)).is_ok_and(|meta| meta.is_file()),
                    "{name}: missing or non-regular shard {member:?}; materialize all indexed files"
                );
                if let Some(v) = variant {
                    let base = member.trim_end_matches(".safetensors");
                    ensure!(
                        base.ends_with(&suffix) || base.starts_with(&format!("{stem}.{v}-")),
                        "{name}: shard {member:?} does not match variant {v}; restore the matching index"
                    );
                }
            }
            SafeTensorsLayout::Indexed(&shards.weight_map)
        };
        InspectedSafeTensors::inspect(root, layout, limits.max_shards, limits.max_header_bytes)
            .with_context(|| {
                format!(
                    "cannot inspect {} for {role:?}; check shard ownership, headers and limits",
                    root.join(name).display()
                )
            })
    }
}
