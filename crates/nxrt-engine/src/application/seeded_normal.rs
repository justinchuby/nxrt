//! Stateless sampling for programs driven by a single normal noise tensor.
use super::{ApplicationIo, Input, TensorModel};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::{TensorDimension, application::Port};
use nxrt_session::Tensor;
use serde::{Deserialize, Serialize};

pub const ID: &str = "pkg.nxrt.seeded_normal";
pub(crate) const CONTRACT: &str = "pkg.nxrt.seeded_normal@1";
const MODULUS: i64 = 2_147_483_647;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    noise: String,
    output: String,
    algorithm: Algorithm,
}
#[derive(Debug, Deserialize, Serialize)]
enum Algorithm {
    #[serde(rename = "park_miller_48271_box_muller_cos")]
    ParkMiller,
}

#[derive(Debug, Serialize)]
pub struct SeededNormalInterface {
    pub noise: Port,
    pub sample: Port,
    binding: Binding,
    #[serde(skip)]
    shape: Vec<usize>,
}

fn dimensions(dims: &[TensorDimension]) -> Result<Vec<usize>> {
    let mut count = 1usize;
    dims.iter()
        .map(|d| {
            let TensorDimension::Fixed(n) = d else {
                anyhow::bail!("noise dimensions must be fixed")
            };
            let n = usize::try_from(*n)?;
            count = count.checked_mul(n).context("noise size overflow")?;
            ensure!(
                (1..=16_777_216).contains(&count),
                "expected nonempty noise up to 64 MiB"
            );
            Ok(n)
        })
        .collect()
}

impl SeededNormalInterface {
    pub(super) fn read(
        parameters: Option<&nxrt_metadata::program::Parameters>,
        io: &ApplicationIo,
    ) -> Result<Self> {
        let binding: Binding = serde_json::from_value(serde_json::to_value(parameters)?)
            .context("declare noise, output and sampling algorithm")?;
        let Some(Input::Tensor {
            port,
            required: true,
            ..
        }) = io.inputs.get(&binding.noise)
        else {
            anyhow::bail!("bind noise to a required tensor")
        };
        ensure!(
            io.inputs.len() == 1 && port.dtype == "float32",
            "expected one float32 noise input"
        );
        let sample = io
            .outputs
            .get(&binding.output)
            .context("bind sample to a declared output")?;
        Ok(Self {
            shape: dimensions(&port.shape)?,
            noise: port.clone(),
            sample: sample.clone(),
            binding,
        })
    }
}

impl Algorithm {
    fn noise(&self, seed: i64, shape: &[usize]) -> Result<Tensor> {
        ensure!(
            (1..MODULUS).contains(&seed),
            "seed must be in 1..2147483647"
        );
        match self {
            Self::ParkMiller => {
                let mut state = seed;
                let mut uniform = || {
                    state = state * 48_271 % MODULUS;
                    state as f64 / MODULUS as f64
                };
                // Consume two draws per element, retaining only the cosine sample.
                let values: Vec<_> = (0..shape.iter().product::<usize>())
                    .map(|_| {
                        ((-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos())
                            as f32
                    })
                    .collect();
                Ok(Tensor::from_f32(shape, &values)?)
            }
        }
    }
}

pub struct SeededNormalModel {
    pub(super) model: TensorModel,
    pub(super) io: SeededNormalInterface,
}
impl SeededNormalModel {
    pub fn sample(&mut self, seed: i64) -> Result<Tensor> {
        let b = &self.io.binding;
        let noise = b.algorithm.noise(seed, &self.io.shape)?;
        self.model
            .run(&[(&b.noise, &noise)], &[&b.output])?
            .pop()
            .context("missing sample")
    }
    pub(super) fn run(
        &mut self,
        inputs: &[(&str, &Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<Tensor>> {
        let [("seed", seed)] = inputs else {
            anyhow::bail!("supply one seed")
        };
        ensure!(
            outputs == ["sample"] && seed.dtype == nxrt_ir::DataType::Int64 && seed.shape == [1],
            "expected seed int64[1] and output sample"
        );
        Ok(vec![self.sample(i64::from_ne_bytes(
            seed.try_as_host_bytes()?.try_into()?,
        ))?])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay() -> Result<()> {
        let draw = |seed| Algorithm::ParkMiller.noise(seed, &[2, 2]);
        let a = draw(1)?;
        assert_eq!(a.shape, [2, 2]);
        assert_eq!(
            a.try_as_slice_f32().context("host floats")?,
            &[3.9818776, 0.7835598, 0.0944156, -0.92349946]
        );
        assert_ne!(
            draw(2)?.try_as_slice_f32().context("host floats")?,
            a.try_as_slice_f32().context("host floats")?
        );
        assert_eq!(
            draw(1)?.try_as_slice_f32().context("host floats")?,
            a.try_as_slice_f32().context("host floats")?
        );
        for seed in [-1, 0, MODULUS, i64::MAX] {
            assert!(draw(seed).is_err())
        }
        Ok(())
    }
    #[test]
    fn validate_dimensions() {
        use TensorDimension::{Fixed, Symbol};
        for d in [Fixed(0), Fixed(-1), Fixed(16_777_217), Symbol("n".into())] {
            assert!(dimensions(&[d]).is_err());
        }
        assert!(dimensions(&[Fixed(16), Fixed(i64::MAX)]).is_err());
    }

    #[test]
    fn binds_arbitrary_ports_and_preserves_tensor_access() -> Result<()> {
        use crate::application::InspectedModel;
        use std::fs;
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        fs::write(
            root.join("echo.onnx.textproto"),
            r#"
ir_version: 11
opset_import { version: 29 }
graph {
 name: "echo"
 input {name:"x" type {tensor_type {elem_type:1 shape {dim {dim_value:3}}}}}
 node {input:"x" output:"y" op_type:"Identity"}
 output {name:"y" type {tensor_type {elem_type:1 shape {dim {dim_value:3}}}}}
}"#,
        )?;
        let mut doc = serde_json::json!({
            "schema_version":"v3","default":"echo",
            "components":{"echo":{"graph":"echo.onnx.textproto"}},
            "programs":{"echo":{
                "inputs":{"latent":{"dtype":"float32","shape":[3]}},
                "outputs":{"vector":{"dtype":"float32","shape":[3]}},
                "body":[{"invoke":{"component":"echo","inputs":{"x":"latent"},"outputs":{"y":"result"}}},
                        {"emit":{"output":"vector","value":"result"}}]
            }},
            "interfaces":{"draw":{"program":"echo","contract":CONTRACT,"parameters":{
                "noise":"latent","output":"vector","algorithm":"park_miller_48271_box_muller_cos"
            }}}
        });
        let path = root.join("inference_metadata.json");
        fs::write(&path, serde_json::to_vec(&doc)?)?;
        let inspect = || InspectedModel::inspect(root, Default::default());
        let mut dynamic = inspect()?.resolve(None, Some((ID, 1)))?.prepare_finite()?;
        let seed = Tensor::from_i64(&[1], &[1])?;
        assert!(dynamic.run(&[("seed", &seed)], &["vector"]).is_err());
        assert!(
            dynamic
                .run(&[("seed", &Tensor::from_i64(&[1], &[0])?)], &["sample"])
                .is_err()
        );
        let sample = dynamic.run(&[("seed", &seed)], &["sample"])?;
        assert_eq!(sample[0].shape, [3]);
        let typed = inspect()?.prepare_seeded_normal()?.sample(1)?;
        assert_eq!(typed.try_as_host_bytes()?, sample[0].try_as_host_bytes()?);
        let direct = inspect()?
            .prepare_tensors(None)?
            .run(&[("latent", &typed)], &["vector"])?;
        assert_eq!(direct[0].try_as_host_bytes()?, typed.try_as_host_bytes()?);
        doc["interfaces"]["draw"]["parameters"]["algorithm"] = "unknown".into();
        fs::write(path, serde_json::to_vec(&doc)?)?;
        assert!(inspect()?.prepare_seeded_normal().is_err());
        Ok(())
    }
}
