use super::*;
use nxrt_ir::DataType;
use std::collections::BTreeMap;

fn assignments(args: &[String]) -> Result<BTreeMap<&str, &str>> {
    let mut fields = BTreeMap::new();
    for arg in args {
        let (k, v) = arg.split_once('=').context("expected name=value")?;
        ensure!(fields.insert(k, v).is_none(), "duplicate input {k}");
    }
    Ok(fields)
}

fn decode(dt: DataType, x: &[u8]) -> Option<f64> {
    Some(match dt {
        DataType::Float32 => f32::from_le_bytes(x.try_into().ok()?) as f64,
        DataType::Float16 => half::f16::from_le_bytes(x.try_into().ok()?).to_f64(),
        DataType::BFloat16 => half::bf16::from_le_bytes(x.try_into().ok()?).to_f64(),
        DataType::Float64 => f64::from_le_bytes(x.try_into().ok()?),
        _ => return None,
    })
}

impl Args {
    pub(super) fn inputs(&self, session: &InferenceSession) -> Result<Vec<(String, Tensor)>> {
        let mut shapes = assignments(&self.shape)?;
        let mut files = assignments(&self.input)?;
        let mut inputs = Vec::new();
        for meta in session.inputs() {
            let name = meta.name.as_str();
            let shape = match shapes.remove(name) {
                Some(raw) => raw
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()?,
                None => nxrt_ir::as_static_shape(&meta.shape)
                    .with_context(|| format!("dynamic input {name} needs --shape {name}=..."))?,
            };
            ensure!(
                shape.len() == meta.shape.len()
                    && shape
                        .iter()
                        .zip(&meta.shape)
                        .all(|(n, d)| d.as_static().is_none_or(|k| k == *n)),
                "invalid dimensions for {name} {shape:?}"
            );
            let tensor = if let Some(path) = files.remove(name) {
                Tensor::from_raw(
                    meta.dtype,
                    shape,
                    &std::fs::read(path).with_context(|| format!("read {name} from {path}"))?,
                )?
            } else if matches!(
                meta.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float64
            ) {
                let count =
                    nxrt_ir::checked_numel(&shape).context("overflow computing input elements")?;
                let mut data = Vec::new();
                data.try_reserve_exact(
                    count
                        .checked_mul(meta.dtype.bit_size() / 8)
                        .context("input byte count overflow")?,
                )?;
                for i in 0..count {
                    let x = ((i % 31) as f32 - 15.) / 32.;
                    match meta.dtype {
                        DataType::Float16 => data.extend(half::f16::from_f32(x).to_le_bytes()),
                        DataType::BFloat16 => data.extend(half::bf16::from_f32(x).to_le_bytes()),
                        DataType::Float64 => data.extend(f64::from(x).to_le_bytes()),
                        _ => data.extend(x.to_le_bytes()),
                    }
                }
                Tensor::from_raw(meta.dtype, shape, &data)?
            } else {
                Tensor::zeros(meta.dtype, shape)?
            };
            inputs.push((meta.name.clone(), tensor));
        }
        ensure!(
            shapes.is_empty() && files.is_empty(),
            "unused input overrides {shapes:?} {files:?}"
        );
        Ok(inputs)
    }

    pub(super) fn compare(&self, a: &[Tensor], b: &[Tensor]) -> Result<(f64, bool)> {
        ensure!(
            !a.is_empty() && a.len() == b.len(),
            "output arity differs or empty"
        );
        let mut max = 0.0_f64;
        let mut ok = true;
        for (l, r) in a.iter().zip(b) {
            ensure!(
                l.shape == r.shape && l.dtype == r.dtype,
                "output shape or dtype changed"
            );
            let (x, y) = (l.try_as_host_bytes()?, r.try_as_host_bytes()?);
            ensure!(x.len() == y.len(), "output byte count changed");
            if !matches!(
                l.dtype,
                DataType::Float16 | DataType::Float32 | DataType::BFloat16 | DataType::Float64
            ) {
                ok &= x == y;
                continue;
            }
            let n = l.dtype.bit_size() / 8;
            for (a, b) in x.chunks_exact(n).zip(y.chunks_exact(n)) {
                let x = decode(l.dtype, a).context("invalid float output")?;
                let y = decode(l.dtype, b).context("invalid float output")?;
                ensure!(
                    x.is_finite() && y.is_finite(),
                    "nonfinite output cannot establish parity"
                );
                let diff = (x - y).abs();
                max = max.max(diff);
                ok &= diff <= self.atol + self.rtol * x.abs();
            }
        }
        Ok((max, ok))
    }
}

impl Args {
    /// Only accept complete, ordered, inline ONNX references. Use the live
    /// output geometry before allocating so a file cannot dictate its shape.
    pub(super) fn references(
        &self,
        session: &InferenceSession,
        actual: &[Tensor],
    ) -> Result<Option<Vec<Tensor>>> {
        use nxrt_loader::proto::onnx::TensorProto;
        use prost::Message;
        if self.reference_output.is_empty() {
            return Ok(None);
        }
        ensure!(
            self.reference_output.len() == actual.len() && session.outputs().len() == actual.len(),
            "provide one --reference-output TensorProto per model output in order, expected {}, got {}",
            actual.len(),
            self.reference_output.len()
        );
        let mut tensors = Vec::with_capacity(actual.len());
        for ((path, meta), live) in self
            .reference_output
            .iter()
            .zip(session.outputs())
            .zip(actual)
        {
            let bytes = std::fs::read(path)
                .with_context(|| format!("reading reference {}", path.display()))?;
            let file = TensorProto::decode(bytes.as_slice())
                .with_context(|| format!("decoding reference {}", path.display()))?;
            ensure!(
                file.name == meta.name
                    && file.data_type == live.dtype.to_onnx()
                    && file
                        .dims
                        .iter()
                        .copied()
                        .eq(live.shape.iter().map(|&n| n as i64))
                    && file.data_location == 0
                    && file.external_data.is_empty()
                    && file.segment.is_none()
                    && file.float_data.is_empty()
                    && file.double_data.is_empty()
                    && file.int32_data.is_empty()
                    && file.int64_data.is_empty()
                    && file.uint64_data.is_empty()
                    && file.string_data.is_empty()
                    && file.raw_data.len() == live.try_as_host_bytes()?.len(),
                "reference {} must contain inline raw_data for output {:?} with dtype {:?} and shape {:?}",
                path.display(),
                meta.name,
                live.dtype,
                live.shape
            );
            tensors.push(Tensor::from_raw(
                live.dtype,
                live.shape.clone(),
                &file.raw_data,
            )?);
        }
        Ok(Some(tensors))
    }

    pub(super) fn compare_reference(
        &self,
        reference: Option<&[Tensor]>,
        actual: &[Tensor],
        arm: &str,
    ) -> Result<Option<f64>> {
        let Some(reference) = reference else {
            return Ok(None);
        };
        ensure!(
            reference.len() == actual.len(),
            "{arm} output count differs from --reference-output"
        );
        let mut max = 0.0_f64;
        for (index, (expected, output)) in reference.iter().zip(actual).enumerate() {
            let path = self.reference_output[index].display();
            let (error, ok) = self
                .compare(std::slice::from_ref(expected), std::slice::from_ref(output))
                .with_context(|| format!("checking {arm} output {index} against {path}"))?;
            ensure!(
                ok,
                "{arm} differs from --reference-output {path} at output {index} ({:?}), max absolute float error {error}, check inputs and tolerances",
                expected.dtype
            );
            max = max.max(error);
        }
        Ok(Some(max))
    }
}
