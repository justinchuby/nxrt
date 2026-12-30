//! Resolve the data-only Transformers WeatherNext 2 forecast checkpoint.
use crate::{
    ComponentArtifact, Roles, TensorBinding, bind_component_files,
    family_registry::FamilyRegistration, open_checkpoint_weights,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::AdmittedSafeTensors;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::{Limits, Parameter},
    models::mesh_forecast::{Encoder, Layer, MeshForecast, Mlp, Norm, Receivers, Transfer},
    nn::Linear,
};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("weathernext2").with_export(export);
mod package;
const F: DataType = DataType::Float32;

#[derive(Deserialize)]
struct GraphConfig {
    hidden_size: usize,
    noise_channels: usize,
    edge_hidden_size: usize,
    num_edge_spatial_features: usize,
    hidden_act: String,
    layer_norm_eps: f32,
    aggregate_normalization: Option<f32>,
}
#[derive(Deserialize)]
struct Config {
    architectures: Vec<String>,
    dtype: String,
    grid_latitudes: usize,
    grid_longitudes: usize,
    mesh_splits: u32,
    num_grid_to_mesh_edges: usize,
    num_node_spatial_features: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    attention_bandwidth: usize,
    noise_channels: usize,
    hidden_act: String,
    layer_norm_eps: f32,
    graph_config: GraphConfig,
    input_variables: Vec<String>,
    target_variables: Vec<String>,
    global_variables: Vec<String>,
    atmospheric_variables: Vec<String>,
    static_variables: Vec<String>,
    forcing_variables: Vec<String>,
    pressure_levels: Vec<u32>,
    num_input_timesteps: usize,
    time_step_hours: Option<u32>,
    sigmoid_shifted_outputs: Option<BTreeMap<String, f32>>,
}

fn export(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    limits: Limits,
    bytes: &[u8],
    target: crate::ExportTarget<'_>,
) -> Result<crate::CheckpointExport> {
    let cfg: Config = serde_json::from_slice(bytes).context(
        "read WeatherNext 2 config.json, supply the original Transformers forecast config",
    )?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let network = cfg.bind(&source)?;
    let mut graph = network
        .build(limits)
        .context("build WeatherNext 2 normalized forecast graph")?;
    let mut files = source.keyed_files();
    let program = if matches!(target, crate::ExportTarget::Package(_)) {
        let program = package::program(directory, &cfg)?;
        let mask = AdmittedSafeTensors::open(
            directory,
            nxrt_loader::SafeTensorsLayout::Single("attention_mask.safetensors"),
            1,
            admission.clone(),
        )
        .context("package requires attention_mask.safetensors from the same checkpoint")?;
        let index = graph
            .inputs()
            .iter()
            .position(|&id| graph.value(id).name.as_deref() == Some("attention_mask"))
            .context("missing mesh mask port")?;
        let id = graph.remove_input(index);
        let dims = nxrt_ir::as_static_shape(graph.value(id).shape())
            .context("mesh mask must have fixed geometry")?;
        graph.set_initializer(
            id,
            nxrt_ir::WeightRef::Unresolved {
                dtype: DataType::Bool,
                dims,
            },
        );
        files.extend(mask.keyed_files());
        Some(program)
    } else {
        None
    };
    let (component, weights) = bind_component_files(
        "forecast",
        ComponentArtifact::from_graph(graph),
        &files,
        admission,
    )?;
    let graph = component.into_parts().0;
    let metadata = target
        .artifact()
        .map(|name| metadata(&graph, name, program))
        .transpose()?;
    Ok(crate::CheckpointExport::Single(Box::new(
        crate::SingleGraphExport {
            graph,
            weights,
            metadata,
        },
    )))
}

fn linear(r: &mut Roles<'_>, p: &str, input: usize, out: usize, bias: bool) -> Result<Linear> {
    Ok(Linear::new(
        r.take_parameter(&format!("{p}.weight"), &[out, input])?,
        bias.then(|| r.take_parameter(&format!("{p}.bias"), &[out]))
            .transpose()?,
        F,
    )?)
}
fn mlp(r: &mut Roles<'_>, p: &str, input: usize, inner: usize, out: usize) -> Result<Mlp> {
    Ok(Mlp(
        linear(r, &format!("{p}.fc1"), input, inner, true)?,
        linear(r, &format!("{p}.fc2"), inner, out, true)?,
    ))
}
impl Config {
    fn norm(&self, r: &mut Roles<'_>, p: &str, out: usize, epsilon: f32) -> Result<Norm> {
        Ok(Norm {
            projection: linear(
                r,
                &format!("{p}.linear"),
                self.noise_channels,
                2 * out,
                true,
            )?,
            epsilon,
        })
    }
    fn encoder(&self, r: &mut Roles<'_>, p: &str, input: usize, out: usize) -> Result<Encoder> {
        Ok(Encoder(
            mlp(r, &format!("{p}.mlp"), input, out, out)?,
            self.norm(
                r,
                &format!("{p}.norm"),
                out,
                self.graph_config.layer_norm_eps,
            )?,
        ))
    }
    fn transfer(
        &self,
        r: &mut Roles<'_>,
        source: &AdmittedSafeTensors,
        to_grid: bool,
        points: usize,
        nodes: usize,
    ) -> Result<Transfer> {
        let (name, count, src, dst, update) = if to_grid {
            (
                "mesh_to_grid",
                3 * points,
                nodes,
                points,
                "grid_node_update",
            )
        } else {
            (
                "grid_to_mesh",
                self.num_grid_to_mesh_edges,
                points,
                nodes,
                "mesh_node_update",
            )
        };
        let geom = format!("model.geometry.{name}");
        let mut index = |suffix: &str, limit: usize| -> Result<Parameter> {
            let key = format!("{geom}_{suffix}");
            let meta = r
                .source
                .remove(key.as_str())
                .with_context(|| format!("missing geometry {key}"))?;
            ensure!(
                meta.dtype == DataType::Int64 && meta.shape == [count],
                "expected {key} to be Int64[{count}], restore original geometry"
            );
            let data = source
                .tensor_bytes(&key)
                .context("missing mapped geometry indices")?;
            validate_indices(
                &key,
                data,
                limit,
                (suffix == "receivers").then_some(to_grid),
            )?;
            Ok(Parameter::new(TensorBinding {
                name: key,
                storage_dtype: DataType::Int64,
                storage_shape: vec![count],
                logical_shape: vec![count],
                packed_format: None,
            }))
        };
        let senders = index("senders", src)?;
        let receivers = index("receivers", dst)?;
        let p = format!("model.{name}");
        let e = self.graph_config.edge_hidden_size;
        let f = self.graph_config.num_edge_spatial_features;
        let h = self.hidden_size;
        // Only the updated grid reaches the prediction head. Validate the unused final mesh residual too.
        if to_grid {
            let _ = self.encoder(r, &format!("{p}.mesh_node_update"), h, h)?;
        }
        Ok(Transfer {
            features: r.take_parameter(&format!("{geom}_edge_features"), &[count, f])?,
            senders,
            receivers: if to_grid {
                Receivers::GridTriangles(linear(
                    r,
                    &format!("{p}.edge_update.receiver_proj"),
                    h,
                    h,
                    false,
                )?)
            } else {
                Receivers::Indexed(receivers)
            },
            encode: self.encoder(r, &format!("{p}.edge_encoder"), f, e)?,
            edge: linear(r, &format!("{p}.edge_update.edge_proj"), e, h, true)?,
            sender: linear(r, &format!("{p}.edge_update.sender_proj"), h, h, false)?,
            out: linear(r, &format!("{p}.edge_update.out_proj"), h, h, true)?,
            norm: self.norm(
                r,
                &format!("{p}.edge_update.norm"),
                h,
                self.graph_config.layer_norm_eps,
            )?,
            update: self.encoder(r, &format!("{p}.{update}"), 2 * h, h)?,
        })
    }
    fn output_shifts(&self, outputs: usize) -> Result<Vec<Option<f32>>> {
        let mut shifts = Vec::new();
        if let Some(values) = &self.sigmoid_shifted_outputs {
            for (name, value) in values {
                ensure!(
                    self.target_variables.contains(name) && value.is_finite(),
                    "invalid sigmoid_shifted_outputs entry {name:?}, supply a finite shift for a declared target"
                );
            }
        }
        for v in &self.target_variables {
            let n = if self.atmospheric_variables.contains(v) {
                self.pressure_levels.len()
            } else {
                1
            };
            ensure!(
                n <= outputs - shifts.len(),
                "target_variables exceed forecast head width"
            );
            // Transformers' default applies only when the mapping is absent, not explicitly empty.
            let shift = match &self.sigmoid_shifted_outputs {
                Some(map) => map.get(v).copied(),
                None => (v == "cyclone_exists_gaussian_unit_mode").then_some(2.0),
            };
            shifts.extend(std::iter::repeat_n(shift, n));
        }
        ensure!(
            outputs == shifts.len(),
            "forecast head width does not match target_variables and pressure_levels"
        );
        Ok(shifts)
    }
    fn bind(&self, source: &AdmittedSafeTensors) -> Result<MeshForecast> {
        let h = self.hidden_size;
        let g = &self.graph_config;
        ensure!(
            self.architectures == ["WeatherNext2ForWeatherForecasting"]
                && self.dtype == "float32"
                && self.hidden_act == "gelu_pytorch_tanh"
                && g.hidden_act == "silu",
            "expected original FP32 WeatherNext2ForWeatherForecasting with tanh GELU and SiLU graph updates"
        );
        let nodes = 4usize
            .checked_pow(self.mesh_splits)
            .and_then(|n| n.checked_mul(10))
            .and_then(|n| n.checked_add(2))
            .context("mesh_splits exceeds addressable geometry")?;
        let points = self
            .grid_latitudes
            .checked_mul(self.grid_longitudes)
            .context("forecast grid size overflow")?;
        ensure!(
            [
                points,
                nodes,
                self.num_grid_to_mesh_edges,
                h,
                self.noise_channels,
                self.num_attention_heads,
                self.num_hidden_layers,
                self.intermediate_size,
                self.num_input_timesteps,
                self.attention_bandwidth,
                g.edge_hidden_size,
                g.num_edge_spatial_features,
                self.num_node_spatial_features,
                self.pressure_levels.len()
            ]
            .iter()
            .all(|&n| (1..=i32::MAX as usize).contains(&n))
                && h == g.hidden_size
                && g.noise_channels == self.noise_channels
                && h.is_multiple_of(self.num_attention_heads)
                && self.num_hidden_layers <= source.tensors().count()
                && self.layer_norm_eps > 0.
                && g.layer_norm_eps > 0.
                && g.aggregate_normalization
                    .is_none_or(|d| d.is_finite() && d > 0.),
            "invalid WeatherNext 2 grid, layer count, heads, normalization or graph widths, restore matching config.json"
        );
        let levels = |v: &String| {
            if self.atmospheric_variables.contains(v) {
                self.pressure_levels.len()
            } else {
                1
            }
        };
        ensure!(
            self.static_variables
                .iter()
                .all(|v| self.input_variables.contains(v)),
            "static_variables must name input_variables in config.json"
        );
        let mut grid = 0usize;
        let mut global = 0usize;
        for (vars, steps) in [
            (&self.input_variables, self.num_input_timesteps),
            (&self.forcing_variables, 1),
        ] {
            for v in vars {
                let n = levels(v)
                    .checked_mul(if self.static_variables.contains(v) {
                        1
                    } else {
                        steps
                    })
                    .context("forecast channel overflow")?;
                grid = grid.checked_add(n).context("grid channel overflow")?;
                if self.global_variables.contains(v) {
                    global += n;
                }
            }
        }
        let mut r = Roles::new(source, "model.noise_encoder.weight", Some(F))?;
        let outputs = r
            .source
            .get("head.mlp.fc2.bias")
            .and_then(|t| t.shape.first())
            .copied()
            .context("missing forecast output bias")?;
        ensure!(
            (1..=1_048_576).contains(&outputs)
                && grid > 0
                && global > 0
                && grid <= i32::MAX as usize,
            "invalid forecast input or output channel count"
        );
        let shifts = self.output_shifts(outputs)?;
        let mut layers = Vec::new();
        for i in 0..self.num_hidden_layers {
            let p = format!("model.mesh_transformer.layers.{i}");
            let norm = |r: &mut Roles<'_>, s: &str| {
                self.norm(r, &format!("{p}.{s}"), h, self.layer_norm_eps)
            };
            let proj = |r: &mut Roles<'_>, s: &str| {
                linear(r, &format!("{p}.self_attn.{s}_proj"), h, h, s == "o")
            };
            layers.push(Layer {
                pre: norm(&mut r, "input_layernorm")?,
                post: norm(&mut r, "post_attention_layernorm")?,
                q: proj(&mut r, "q")?,
                k: proj(&mut r, "k")?,
                v: proj(&mut r, "v")?,
                out: proj(&mut r, "o")?,
                mlp: mlp(&mut r, &format!("{p}.mlp"), h, self.intermediate_size, h)?,
            });
        }
        let f = self.num_node_spatial_features;
        let net = MeshForecast {
            lat: self.grid_latitudes,
            lon: self.grid_longitudes,
            nodes,
            block: self.attention_bandwidth.min(nodes),
            heads: self.num_attention_heads,
            grid_channels: grid,
            global_channels: global,
            grid_coords: r.take_parameter("model.geometry.grid_spatial_features", &[points, f])?,
            mesh_coords: r.take_parameter("model.geometry.mesh_spatial_features", &[nodes, f])?,
            noise: linear(
                &mut r,
                "model.noise_encoder",
                self.noise_channels,
                self.noise_channels,
                false,
            )?,
            grid: self.encoder(&mut r, "model.grid_encoder", grid + f, h)?,
            mesh: self.encoder(&mut r, "model.mesh_encoder", global + f, h)?,
            to_mesh: self.transfer(&mut r, source, false, points, nodes)?,
            grid_skip: self.encoder(&mut r, "model.grid_to_mesh.grid_node_update", h, h)?,
            divisor: g.aggregate_normalization,
            layers,
            norm: self.norm(
                &mut r,
                "model.mesh_transformer.norm",
                h,
                self.layer_norm_eps,
            )?,
            to_grid: self.transfer(&mut r, source, true, points, nodes)?,
            head: mlp(&mut r, "head.mlp", h, h, outputs)?,
            shifts,
        };
        ensure!(
            r.source.is_empty(),
            "unexpected WeatherNext 2 tensor {:?}, supply the matching forecast checkpoint",
            r.source.keys().next()
        );
        Ok(net)
    }
}

/// Declare a stateless step. The shared mesh mask has no ensemble axis.
fn metadata(
    graph: &Graph,
    artifact: &str,
    program: Option<nxrt_metadata::application::ApplicationProgram>,
) -> Result<nxrt_metadata::InferenceMetadata> {
    use nxrt_metadata::{
        BatchLayout, ComponentPorts, MetadataBuilder, WorkflowBuilder, WorkflowEmitMode,
        WorkflowOutputRole,
    };
    use nxrt_mobius::assembly::tensor_contract;
    let mut ports = ComponentPorts::default();
    let mut builder = WorkflowBuilder::new();
    let mut inputs = BTreeMap::new();
    for &id in graph.inputs() {
        let name = graph
            .value(id)
            .name
            .clone()
            .context("forecast graph input missing name")?;
        let contract = tensor_contract(
            graph,
            id,
            if name == "attention_mask" {
                BatchLayout::Shared
            } else {
                BatchLayout::RequestAligned { axis: 0 }
            },
        )?;
        builder = builder.application_input(&name, &name, contract.clone());
        ports.inputs.insert(name.clone(), contract);
        inputs.insert(name.clone(), name);
    }
    let &id = graph
        .outputs()
        .first()
        .context("missing forecast prediction")?;
    let contract = tensor_contract(graph, id, BatchLayout::RequestAligned { axis: 0 })?;
    ports.outputs.insert("prediction".into(), contract.clone());
    let mut flow = builder
        .onnx_component("forecast", artifact, ports)
        .output("prediction", WorkflowOutputRole::Tensor, contract)
        .invoke(
            "forecast",
            inputs,
            [("prediction".into(), "result".into())].into(),
        )
        .emit("prediction", "result", WorkflowEmitMode::Replace)
        .build()?;
    // The graph accepts independent rows on the symbolic leading axis.
    // No other dimension varies across rows and the mask is shared.
    flow.components
        .get_mut("forecast")
        .context("missing forecast component")?
        .batch_capacity = Some(Default::default());
    let mut builder = MetadataBuilder::new().workflow(flow);
    if let Some(application) = program {
        builder = builder.preprocessing(nxrt_metadata::schema::PreprocessingSpec {
            application: Some(application),
            ..Default::default()
        });
    }
    Ok(builder.build()?)
}

fn validate_indices(
    key: &str,
    data: &[u8],
    limit: usize,
    receiver_grid: Option<bool>,
) -> Result<()> {
    let mut last = 0;
    for (i, bytes) in data.chunks_exact(8).enumerate() {
        let v = usize::try_from(i64::from_le_bytes(bytes.try_into()?))
            .with_context(|| format!("negative {key}[{i}]"))?;
        let ordered = match receiver_grid {
            None => true,
            Some(true) => v == i / 3,
            Some(false) => v >= last,
        };
        ensure!(
            v < limit && ordered,
            "invalid {key}[{i}]={v}, restore sorted checkpoint geometry within {limit} nodes"
        );
        last = v;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_identity_selects_the_shared_export_interface() -> Result<()> {
        let config = br#"{"model_type":"weathernext2"}"#;
        let identity = crate::resolver::checkpoint_identity(config)?;
        assert!(crate::family_registry::task_export(&identity.model_type).is_some());
        let error = crate::resolver::select(config, None, None)
            .err()
            .context("forecast accepted as a causal decoder")?;
        assert!(error.to_string().contains("import_for_export"));
        Ok(())
    }

    #[test]
    fn geometry_validates_receiver_layout_and_sender_bounds() {
        let check = |ids: &[i64], grid| {
            validate_indices(
                "indices",
                &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>(),
                3,
                grid,
            )
        };
        assert!(check(&[2, 0, 1], None).is_ok());
        assert!(check(&[-1], None).is_err());
        assert!(check(&[3], None).is_err());
        assert!(check(&[0, 0, 2], Some(false)).is_ok());
        assert!(check(&[0, 2, 1], Some(false)).is_err());
        assert!(check(&[0, 0, 0, 1, 1, 1], Some(true)).is_ok());
        assert!(check(&[0, 0, 1, 1, 1, 1], Some(true)).is_err());
    }

    #[test]
    fn shifts_follow_target_order_and_pressure_levels() -> Result<()> {
        let mut config: Config = serde_json::from_value(serde_json::json!({
        "architectures":["WeatherNext2ForWeatherForecasting"],"dtype":"float32","grid_latitudes":2,"grid_longitudes":3,
        "mesh_splits":0,"num_grid_to_mesh_edges":6,"num_node_spatial_features":3,"hidden_size":8,"intermediate_size":12,
        "num_attention_heads":2,"num_hidden_layers":1,"attention_bandwidth":5,"noise_channels":2,"hidden_act":"gelu_pytorch_tanh","layer_norm_eps":1e-5,
        "graph_config":{"hidden_size":8,"noise_channels":2,"edge_hidden_size":2,"num_edge_spatial_features":4,"hidden_act":"silu","layer_norm_eps":1e-5},
        "input_variables":["temperature"],"target_variables":["temperature","cyclone_exists_gaussian_unit_mode"],"global_variables":["clock"],
        "atmospheric_variables":["temperature"],"static_variables":[],"forcing_variables":["clock"],"pressure_levels":[500,850],"num_input_timesteps":2
        }))?;
        assert_eq!(config.output_shifts(3)?, [None, None, Some(2.)]);
        config.sigmoid_shifted_outputs = Some(BTreeMap::new());
        assert_eq!(config.output_shifts(3)?, [None; 3]);
        config.sigmoid_shifted_outputs = Some([("temperature".into(), 1.)].into());
        assert_eq!(config.output_shifts(3)?, [Some(1.), Some(1.), None]);
        assert!(config.output_shifts(2).is_err());
        config.sigmoid_shifted_outputs = Some([("unknown".into(), 1.)].into());
        assert!(config.output_shifts(3).is_err());
        Ok(())
    }
}
