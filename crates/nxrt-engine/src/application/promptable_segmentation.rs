//! One image per prepared handle. Programs own geometry and model-specific
//! transforms. Only validated edits replace the previous feedback and revision.
use super::{ProgramAssembly, TensorExecutor};
use crate::pipeline::program::ProgramRuntime;
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::DataType;
use nxrt_metadata::program::{self, Dim, Dim::Fixed, Dtype, Family, Names, Program, Publication};
use nxrt_session::Tensor;
use serde::Serialize;
use std::sync::Arc;

pub const ID: &str = "pkg.nxrt.promptable_segmentation";

#[derive(Debug, Serialize)]
pub struct Interface {
    pub rgb: program::TensorType,
    pub edits: Vec<String>,
    /// Point-axis length declared by each point-bearing edit.
    pub point_counts: Names<Dim>,
    #[serde(skip)]
    roles: Names<String>,
}

fn input<'a>(p: &'a Program, name: &str, dtype: Dtype) -> Result<&'a [Dim]> {
    let port = p
        .inputs
        .get(name)
        .with_context(|| format!("declare required {name}"))?;
    ensure!(port.dtype == dtype, "declare {name} as {dtype:?}");
    Ok(&port.shape)
}

fn compatible(p: &Program, name: &str, output: &program::Output) -> Result<()> {
    ensure!(
        input(p, name, output.dtype)? == output.shape,
        "match the cached {name} dimensions {:?}",
        output.shape
    );
    Ok(())
}

impl Interface {
    pub(super) fn read(view: &program::Interface, programs: &Names<Program>) -> Result<Self> {
        ensure!(
            view.program.is_none() && view.parameters.is_none(),
            "bind image and edit programs by role without extra parameters"
        );
        let roles = view
            .programs
            .as_ref()
            .context("bind encode and prompt programs")?;
        let get = |key: &str| {
            let p = programs
                .get(key)
                .with_context(|| format!("missing program {key}"))?;
            ensure!(
                p.publication == Publication::CommitOnly
                    && p.inputs
                        .values()
                        .all(|v| v.default.is_none() && v.present_as.is_none())
                    && p.outputs.values().all(|v| v.family == Family::Materialized
                        && !v.optional
                        && v.protocol.is_none()),
                "programs.{key}: declare required inputs and committed materialized outputs"
            );
            Ok::<_, anyhow::Error>(p)
        };
        let encoder = get(roles.get("encode").context("bind an encode program")?)?;
        let shape = input(encoder, "rgb", Dtype::Uint8)?;
        ensure!(
            encoder.inputs.len() == 1
                && matches!(shape, [Fixed(1), h, w, Fixed(3)] if *h != Fixed(0) && *w != Fixed(0)),
            "encode expects only uint8 rgb [1,H,W,3]"
        );
        ensure!(
            !encoder.outputs.is_empty()
                && encoder.outputs.keys().all(|name| !matches!(
                    name.as_str(),
                    "points" | "labels" | "box" | "size" | "feedback" | "mask"
                )),
            "emit image features with names distinct from edit ports"
        );
        let mut edits = Vec::new();
        let mut point_counts = Names::new();
        let feedback = roles
            .iter()
            .find(|(name, _)| name.starts_with("refine_"))
            .map(|(_, key)| {
                get(key)?
                    .outputs
                    .get("feedback")
                    .context("refinement must return updated feedback")
            })
            .transpose()?;
        for (role, key) in roles {
            if role == "encode" {
                continue;
            }
            let base = role.strip_prefix("refine_").unwrap_or(role);
            ensure!(
                matches!(base, "points" | "box" | "points_box") && roles.contains_key(base),
                "unsupported edit {role}: bind points, box or points_box before its refine_ variant"
            );
            let p = get(key)?;
            let mut count = encoder.outputs.len() + 1;
            for (name, output) in &encoder.outputs {
                compatible(p, name, output)
                    .with_context(|| format!("programs.{key}: bind image features"))?;
            }
            ensure!(
                input(p, "size", Dtype::Int64)? == [Fixed(2)],
                "bind size as int64 [2] (height, width)"
            );
            if base != "box" {
                let xy = input(p, "points", Dtype::Float32)?;
                ensure!(
                    matches!(xy, [n, Fixed(2)] if *n != Fixed(0))
                        && input(p, "labels", Dtype::Int64)? == &xy[..1],
                    "{role}: use points [N,2] with matching labels [N]"
                );
                point_counts.insert(role.clone(), xy[0].clone());
                count += 2;
            }
            if base != "points" {
                ensure!(
                    input(p, "box", Dtype::Float32)? == [Fixed(4)],
                    "{role}: supply one box [4]"
                );
                count += 1;
            }
            if let Some(expected) = feedback {
                let actual = p
                    .outputs
                    .get("feedback")
                    .context("all edits must emit feedback when refinement is available")?;
                ensure!(
                    actual.dtype == expected.dtype && actual.shape == expected.shape,
                    "programs.{key}: return the same feedback dtype and shape for all edits"
                );
                if base != role {
                    count += 1;
                    compatible(p, "feedback", expected)?;
                }
            }
            let mask = p.outputs.get("mask").context("return mask probabilities")?;
            ensure!(
                p.inputs.len() == count
                    && p.outputs.len() == 1 + usize::from(feedback.is_some())
                    && mask.dtype == Dtype::Float32
                    && matches!(&mask.shape[..], [Fixed(1), h, w] if *h != Fixed(0) && *w != Fixed(0))
                    && mask
                        .shape
                        .iter()
                        .zip(shape)
                        .all(|(out, src)| !matches!((out,src), (Fixed(a),Fixed(b)) if a!=b)),
                "programs.{key}: match {role} inputs and return float32 mask [1,H,W] and feedback only when refinement is supported"
            );
            edits.push(role.clone());
        }
        ensure!(!edits.is_empty(), "bind at least one edit role");
        Ok(Self {
            rgb: program::TensorType {
                dtype: Dtype::Uint8,
                shape: shape.to_vec(),
            },
            edits,
            point_counts,
            roles: roles.clone(),
        })
    }

    pub(super) fn bind(self, assembly: ProgramAssembly, key: &str) -> Result<PromptableModel> {
        let entries = self.roles.values().map(String::as_str).collect::<Vec<_>>();
        let runtime = assembly.steps.prepare(
            &assembly.product,
            &entries,
            &assembly.options.resources,
            &Default::default(),
            Default::default(),
            assembly.options.allocator,
        )?;
        runtime
            .package()
            .interfaces()
            .get(key)
            .context("missing promptable interface")?
            .as_ref()
            .map_err(Clone::clone)?;
        Ok(PromptableModel {
            interface: self,
            runtime,
            resources: assembly.resources,
            image: None,
            revision: 0,
        })
    }
}

struct Image {
    features: Names<Arc<Tensor>>,
    shape: [usize; 3],
    feedback: Option<Arc<Tensor>>,
}

pub struct PromptableModel {
    interface: Interface,
    runtime: ProgramRuntime,
    resources: crate::EngineResources,
    image: Option<Image>,
    revision: i64,
}

impl PromptableModel {
    pub fn interface(&self) -> &Interface {
        &self.interface
    }

    /// Release all image-specific values, retaining prepared graph sessions.
    pub fn clear(&mut self) {
        self.image = None;
    }

    fn next(&self) -> Result<Tensor> {
        let next = self
            .revision
            .checked_add(1)
            .context("revision exhausted: reopen this model")?;
        Ok(self.runtime.allocator().from_i64(&[1], &[next])?)
    }

    /// Start a new image. Discard the old image before allocating its replacement.
    pub fn encode(&mut self, rgb: &Tensor) -> Result<Tensor> {
        self.clear();
        let [1, h, w, 3] = rgb.shape[..] else {
            bail!("supply oriented rgb [1,H,W,3]")
        };
        ensure!(
            rgb.dtype == DataType::Uint8 && h > 0 && w > 0,
            "supply a nonempty uint8 image"
        );
        let revision = self.next()?;
        let size = self
            .runtime
            .allocator()
            .from_i64(&[2], &[h.try_into()?, w.try_into()?])?;
        let mut features = self
            .runtime
            .run(
                &self.interface.roles["encode"],
                Names::from([("rgb".into(), rgb.try_clone()?)]),
                super::finite_budget(&self.resources),
                &|| false,
            )?
            .values;
        features.insert("size".into(), Arc::new(size));
        self.image = Some(Image {
            features,
            shape: [1, h, w],
            feedback: None,
        });
        self.revision += 1;
        Ok(revision)
    }

    /// Coordinates are normalized on the oriented source image. Refine consumes
    /// the last successful edit's private feedback. A fresh edit ignores it.
    pub fn edit(
        &mut self,
        revision: i64,
        points: Option<(&Tensor, &Tensor)>,
        bbox: Option<&Tensor>,
        refine: bool,
    ) -> Result<(Tensor, Tensor)> {
        let next = self.next()?;
        let image = self
            .image
            .as_mut()
            .context("encode an image before editing")?;
        ensure!(
            revision == self.revision,
            "stale edit: supply the latest revision for this image"
        );
        let role = match (points, bbox) {
            (Some(_), Some(_)) => "points_box",
            (Some(_), None) => "points",
            (None, Some(_)) => "box",
            _ => bail!("supply labeled points or a box"),
        };
        let role = if refine {
            format!("refine_{role}")
        } else {
            role.to_owned()
        };
        let entry = self
            .interface
            .roles
            .get(&role)
            .with_context(|| format!("unsupported {role}: inspect the declared edits"))?;
        let mut feeds = image.features.clone();
        if refine {
            feeds.insert(
                "feedback".into(),
                image
                    .feedback
                    .clone()
                    .context("make a successful initial edit before refining")?,
            );
        }
        if let Some((xy, labels)) = points {
            let [n, 2] = xy.shape[..] else {
                bail!("supply points [N,2]")
            };
            ensure!(
                n > 0 && labels.dtype == DataType::Int64 && labels.shape == [n],
                "supply one int64 label per point"
            );
            normalized(xy)?;
            let (ids, tail) = labels.try_as_host_bytes()?.as_chunks::<8>();
            ensure!(
                tail.is_empty()
                    && ids.len() == n
                    && ids.iter().all(|x| matches!(i64::from_le_bytes(*x), 0 | 1)),
                "use 1 for positive points and 0 for negative points"
            );
            feeds.insert("points".into(), Arc::new(xy.try_clone()?));
            feeds.insert("labels".into(), Arc::new(labels.try_clone()?));
        }
        if let Some(b) = bbox {
            ensure!(b.shape == [4], "use one box [left,top,right,bottom]");
            normalized(b)?;
            let v = b.to_vec_f32();
            ensure!(
                v[0] < v[2] && v[1] < v[3],
                "box must have positive width and height"
            );
            feeds.insert("box".into(), Arc::new(b.try_clone()?));
        }
        let mut values = self
            .runtime
            .run_shared(entry, feeds, super::finite_budget(&self.resources), &|| {
                false
            })?
            .values;
        let mask = values.remove("mask").context("edit omitted mask")?;
        ensure!(
            mask.shape == image.shape,
            "expected mask aligned to {:?}, got {:?}",
            image.shape,
            mask.shape
        );
        normalized(&mask)?;
        let mask = match Arc::try_unwrap(mask) {
            Ok(t) => t,
            Err(t) => t.try_clone()?,
        };
        image.feedback = values.remove("feedback");
        self.revision += 1;
        Ok((mask, next))
    }
}

fn normalized(t: &Tensor) -> Result<()> {
    let (values, tail) = t.try_as_host_bytes()?.as_chunks::<4>();
    ensure!(
        t.dtype == DataType::Float32
            && tail.is_empty()
            && t.shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) == Some(values.len())
            && values
                .iter()
                .all(|x| (0.0..=1.0).contains(&f32::from_le_bytes(*x))),
        "use finite float32 coordinates and mask probabilities in [0,1]"
    );
    Ok(())
}

impl TensorExecutor for PromptableModel {
    fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>> {
        if let [("rgb", rgb)] = inputs {
            ensure!(outputs == ["revision"], "request revision when encoding");
            return Ok(vec![self.encode(rgb)?]);
        }
        ensure!(
            outputs == ["mask", "revision"],
            "request mask and revision in that order"
        );
        let mut args = Names::new();
        for &(name, t) in inputs {
            ensure!(
                args.insert(name.to_owned(), t).is_none(),
                "duplicate {name} input"
            );
        }
        let refine = args.contains_key("previous");
        let rev = args
            .remove(if refine { "previous" } else { "revision" })
            .context("supply revision for an edit or previous for refinement")?;
        ensure!(
            rev.dtype == DataType::Int64 && rev.shape == [1],
            "supply an int64 [1] revision"
        );
        let revision = i64::from_le_bytes(rev.try_as_host_bytes()?.try_into()?);
        let points = match (args.remove("points"), args.remove("labels")) {
            (Some(xy), Some(labels)) => Some((xy, labels)),
            (None, None) => None,
            _ => bail!("supply points and labels together"),
        };
        let bbox = args.remove("box");
        ensure!(args.is_empty(), "unexpected edit inputs: {:?}", args.keys());
        let (mask, next) = self.edit(revision, points, bbox, refine)?;
        Ok(vec![mask, next])
    }
}
