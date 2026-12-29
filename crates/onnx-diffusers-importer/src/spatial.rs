//! Original parameter contracts shared by diffusion components.
use super::*;
use nxrt_ir::{DataType, Graph, WeightRef};
use nxrt_loader::{AdmittedSafeTensors, ExternalMappingAdmission, InspectedSafeTensors};
use nxrt_mobius::{
    builder::Parameter,
    component::TensorBinding,
    models::{
        diffusion::{GroupNorm, ResidualBlock, StreamAttention},
        spatial_conv::SpatialProjection,
        spatial_prompt_encoder::PromptAttention,
    },
    nn::{Linear, RmsNorm},
};
use std::sync::Arc;

/// Adapt only activations crossing a component boundary. Checkpoint tensors
/// stay in their original storage and equal types need no graph node.
pub(super) fn port_cast(
    op: &mut nxrt_mobius::builder::OpBuilder<'_>,
    value: nxrt_mobius::builder::Value,
    from: DataType,
    to: DataType,
) -> Result<nxrt_mobius::builder::Value> {
    if from == to {
        Ok(value)
    } else {
        Ok(op.cast(&value, to)?)
    }
}

pub struct ComponentGraph {
    pub graph: Graph,
    pub weights: AdmittedSafeTensors,
}
pub(crate) trait SpatialProfile: SourceProfile {
    fn groups(&self) -> usize;
    fn epsilon(&self) -> f32;
    fn time_width(&self) -> Option<usize> {
        None
    }
}
pub(crate) trait SourceProfile {
    fn skip(&self, _name: &str) -> bool {
        false
    }
    fn compute_dtype(&self, stored: DataType) -> DataType {
        stored
    }
}
pub(crate) struct Bindings<'a, C> {
    pub config: &'a C,
    pub tensors: BTreeMap<String, TensorBinding>,
    pub dtype: DataType,
}

impl<'a, C: SourceProfile> Bindings<'a, C> {
    pub fn stream_attention(
        &self,
        name: &str,
        d: usize,
        epsilon: f32,
        norms: Option<[&str; 2]>,
    ) -> Result<StreamAttention> {
        self.stream_attention_with_bias(name, d, epsilon, norms, true)
    }
    pub fn stream_attention_with_bias(
        &self,
        name: &str,
        d: usize,
        epsilon: f32,
        norms: Option<[&str; 2]>,
        bias: bool,
    ) -> Result<StreamAttention> {
        let rms = |key: &str| -> Result<_> {
            Ok(RmsNorm::new(
                self.parameter(format!("{name}.{key}.weight"), &[d])?,
                epsilon,
                self.dtype,
            )?)
        };
        Ok(StreamAttention {
            projection: self.prompt_attention(name, d, d, bias)?,
            norms: match norms {
                Some([q, k]) => Some([rms(q)?, rms(k)?]),
                None => None,
            },
        })
    }
    pub fn prompt_attention(
        &self,
        name: &str,
        width: usize,
        context: usize,
        bias: bool,
    ) -> Result<PromptAttention> {
        Ok(PromptAttention {
            query: self.linear(&format!("{name}.to_q"), width, width, bias)?,
            key: self.linear(&format!("{name}.to_k"), context, width, bias)?,
            value: self.linear(&format!("{name}.to_v"), context, width, bias)?,
            output: self.linear(&format!("{name}.to_out.0"), width, width, true)?,
        })
    }
    pub fn parameter(&self, name: String, shape: &[usize]) -> Result<Parameter> {
        let t = self
            .tensors
            .get(&name)
            .with_context(|| format!("missing original parameter {name}"))?;
        ensure!(
            t.logical_shape == shape,
            "{name} expected {shape:?}, got {:?}",
            t.logical_shape
        );
        Ok(Parameter::new(t.clone()))
    }

    pub fn linear(&self, n: &str, input: usize, out: usize, bias: bool) -> Result<Linear> {
        let w = self.parameter(format!("{n}.weight"), &[out, input])?;
        let b = bias
            .then(|| self.parameter(format!("{n}.bias"), &[out]))
            .transpose()?;
        Ok(Linear::new(w, b, self.dtype)?)
    }
}
impl<C: SpatialProfile> Bindings<'_, C> {
    pub fn raster_attention(
        &self,
        n: &str,
        c: usize,
        epsilon: f32,
    ) -> Result<(GroupNorm, PromptAttention)> {
        let [q, k, v, out] = if self.tensors.contains_key(&format!("{n}.query.weight")) {
            ["query", "key", "value", "proj_attn"]
        } else {
            ["to_q", "to_k", "to_v", "to_out.0"]
        };
        let project = |key: &str| self.linear(&format!("{n}.{key}"), c, c, true);
        Ok((
            self.norm(&format!("{n}.group_norm"), epsilon),
            PromptAttention {
                query: project(q)?,
                key: project(k)?,
                value: project(v)?,
                output: project(out)?,
            },
        ))
    }
    pub fn conv(
        &self,
        n: &str,
        input: usize,
        out: usize,
        k: usize,
        stride: usize,
    ) -> Result<SpatialProjection> {
        let weight = format!("{n}.weight");
        let bias = format!("{n}.bias");
        self.parameter(weight.clone(), &[out, input, k, k])?;
        self.parameter(bias.clone(), &[out])?;
        Ok(SpatialProjection {
            weight,
            bias,
            stride,
            padding: k / 2,
            groups: 1,
        })
    }

    pub fn norm(&self, n: &str, epsilon: f32) -> GroupNorm {
        GroupNorm {
            scale: format!("{n}.weight"),
            bias: format!("{n}.bias"),
            groups: self.config.groups(),
            epsilon,
        }
    }

    pub fn residual(&self, n: &str, input: usize, out: usize) -> Result<ResidualBlock> {
        Ok(ResidualBlock {
            norms: [1, 2].map(|j| self.norm(&format!("{n}.norm{j}"), self.config.epsilon())),
            convolutions: nxrt_mobius::models::diffusion::ResidualConvs::Dense([
                self.conv(&format!("{n}.conv1"), input, out, 3, 1)?,
                self.conv(&format!("{n}.conv2"), out, out, 3, 1)?,
            ]),
            time: self
                .config
                .time_width()
                .map(|d| self.linear(&format!("{n}.time_emb_proj"), d, out, true))
                .transpose()?,
            shortcut: (input != out)
                .then(|| self.conv(&format!("{n}.conv_shortcut"), input, out, 1, 1))
                .transpose()?,
        })
    }
}
impl<'a, C: SourceProfile> Bindings<'a, C> {
    pub fn new(config: &'a C, inspected: &InspectedSafeTensors) -> Result<Self> {
        let dtype = inspected
            .tensors()
            .find(|(name, _)| !config.skip(name))
            .context("empty diffusion component")?
            .1
            .dtype;
        ensure!(
            matches!(
                dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            ),
            "unsupported diffusion component dtype {dtype:?}"
        );
        let mut tensors = BTreeMap::new();
        for (name, t) in inspected.tensors() {
            if config.skip(name) {
                continue;
            }
            ensure!(
                t.dtype == dtype,
                "mixed diffusion component precision at {name}, expected {dtype:?}"
            );
            tensors.insert(
                name.to_owned(),
                TensorBinding {
                    name: name.to_owned(),
                    storage_dtype: dtype,
                    storage_shape: t.shape.clone(),
                    logical_shape: t.shape.clone(),
                    packed_format: None,
                },
            );
        }

        Ok(Self {
            config,
            tensors,
            dtype: config.compute_dtype(dtype),
        })
    }
    pub fn finish(
        &self,
        graph: Graph,
        inspected: InspectedSafeTensors,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        self.finish_with_auxiliary(graph, None, inspected, admission)
    }
    /// The full source block has already been bound and shape-checked.
    /// Image-only readouts omit exactly the last caption output and MLP.
    /// Check names as well as count so an extra tensor cannot substitute
    /// for an omitted or missing projection.
    pub fn finish_without_text_update(
        &self,
        graph: Graph,
        inspected: InspectedSafeTensors,
        admission: Arc<dyn ExternalMappingAdmission>,
        projections: [String; 3],
    ) -> Result<ComponentGraph> {
        let omitted = projections
            .into_iter()
            .flat_map(|stem| [format!("{stem}.weight"), format!("{stem}.bias")]);
        self.finish_omitting(graph, inspected, admission, omitted)
    }

    /// Every omitted tensor must have passed the normal source validation.
    /// Check the exact remaining names before admitting the weight files.
    pub fn finish_omitting(
        &self,
        graph: Graph,
        inspected: InspectedSafeTensors,
        admission: Arc<dyn ExternalMappingAdmission>,
        omitted: impl IntoIterator<Item = String>,
    ) -> Result<ComponentGraph> {
        let mut expected = self
            .tensors
            .keys()
            .map(String::as_str)
            .collect::<std::collections::BTreeSet<_>>();
        for key in omitted {
            ensure!(
                expected.remove(key.as_str()),
                "missing validated diffusion parameter {key}"
            );
        }
        for (&id, w) in graph.initializers() {
            if matches!(w, WeightRef::Unresolved { .. }) {
                let key = graph
                    .value(id)
                    .name
                    .as_deref()
                    .context("unnamed diffusion parameter")?;
                ensure!(
                    expected.remove(key),
                    "unexpected prediction parameter {key}, check the component layout"
                );
            }
        }
        ensure!(
            expected.is_empty(),
            "unused diffusion parameter {:?}, check the original prediction checkpoint",
            expected.first()
        );
        Ok(ComponentGraph {
            graph,
            weights: inspected.admit(admission)?,
        })
    }

    /// The predictor and its request-time position crop use disjoint keys
    /// from one checkpoint. Admit the backing files only once.
    pub fn finish_with_auxiliary(
        &self,
        graph: Graph,
        extra: Option<&Graph>,
        inspected: InspectedSafeTensors,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        self.validate_graphs(std::iter::once(&graph).chain(extra))?;
        Ok(ComponentGraph {
            graph,
            weights: inspected.admit(admission)?,
        })
    }

    pub fn validate_usage(&self, graph: &Graph) -> Result<()> {
        self.validate_graphs([graph])
    }
    fn validate_graphs<'g>(&self, graphs: impl IntoIterator<Item = &'g Graph>) -> Result<()> {
        let used = graphs
            .into_iter()
            .flat_map(|g| g.initializers().values())
            .filter(|w| matches!(w, WeightRef::Unresolved { .. }))
            .count();
        ensure!(
            used == self.tensors.len(),
            "diffusion component consumed {used} of {} tensors, check for incompatible or extra parameters",
            self.tensors.len()
        );
        Ok(())
    }
}
