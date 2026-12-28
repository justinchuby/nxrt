//! Bounded SafeTensors header inspection and request tensor loading.
use crate::{Value, dtype::workflow_value_dtype};
use anyhow::{Context, Result, ensure};
use nxrt_loader::{KeyedTensorMetadata, safetensors_header_end, safetensors_index};
use nxrt_metadata::{TensorContract, TensorDimension};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
};

pub(crate) fn inspect<L, T>(
    file: &mut File,
    admit: impl FnOnce(u64) -> Result<L>,
    inspect: impl FnOnce(BTreeMap<String, KeyedTensorMetadata>, &[u8]) -> Result<T>,
) -> Result<T> {
    let metadata = file.metadata().context("inspect opened SafeTensors file")?;
    ensure!(
        metadata.is_file(),
        "SafeTensors source must be a regular file"
    );
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)
        .context("read SafeTensors header length; supply a complete SafeTensors container")?;
    let end = safetensors_header_end(&prefix)?;
    let input_len = u64::try_from(end)?;
    ensure!(
        input_len <= metadata.len(),
        "SafeTensors header ends at byte {end}, beyond opened file length {}; restore a complete SafeTensors container",
        metadata.len()
    );
    let _grant = admit(input_len)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(end)
        .context("allocate admitted SafeTensors discovery header")?;
    bytes.extend_from_slice(&prefix);
    bytes.resize(end, 0);
    file.read_exact(&mut bytes[8..])
        .context("read complete admitted SafeTensors header; replace source files atomically")?;
    let index = safetensors_index(&bytes, metadata.len())
        .context("validate SafeTensors header/ranges without reading payload")?;
    inspect(index, &bytes)
}

/// Read one named request tensor from an opened SafeTensors file at byte zero.
/// Limit the header to 1 MiB and validate fixed axes, dtype and the requested
/// byte budget before reading the payload. The workflow resolves symbolic axes.
pub fn read_safetensors_input(
    mut file: File,
    name: &str,
    contract: &TensorContract,
    max_bytes: usize,
) -> Result<Value> {
    let dtype = workflow_value_dtype(name, &contract.dtype)?;
    let tensor = inspect(
        &mut file,
        |header_bytes| {
            ensure!(
                header_bytes <= 1024 * 1024,
                "request tensor header exceeds 1 MiB, export a smaller container"
            );
            Ok(())
        },
        |mut index, _| {
            index
                .remove(name)
                .with_context(|| format!("SafeTensors file has no tensor named '{name}'"))
        },
    )?;
    ensure!(
        tensor.dtype == dtype,
        "input '{name}' requires {dtype:?}, got {:?}",
        tensor.dtype
    );
    ensure!(
        tensor.bytes <= max_bytes,
        "input '{name}' needs {} bytes, exceeding the {max_bytes} byte limit",
        tensor.bytes
    );
    let shape = tensor
        .shape
        .into_iter()
        .map(i64::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(
        shape.len() == contract.shape.len()
            && shape.iter().zip(&contract.shape).all(
                |(actual, expected)| !matches!(expected, TensorDimension::Fixed(n) if n != actual)
            ),
        "input '{name}' has shape {shape:?}, expected {:?}",
        contract.shape
    );
    file.seek(SeekFrom::Start(u64::try_from(tensor.offset)?))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(tensor.bytes)
        .context("allocate request tensor")?;
    bytes.resize(tensor.bytes, 0);
    file.read_exact(&mut bytes)
        .with_context(|| format!("read SafeTensors input '{name}'"))?;
    Ok(Value::from_raw_bytes(bytes, &shape, dtype)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn named_input_respects_range_contract_and_budget() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("inputs.safetensors");
        let header=br#"{"other":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"sample":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        let mut file = File::create(&path)?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(header)?;
        for x in [11.0_f32, 0.25, -0.5] {
            file.write_all(&x.to_le_bytes())?;
        }
        let load = |name: &str, dtype: &str, dim, limit| {
            read_safetensors_input(
                File::open(&path)?,
                name,
                &TensorContract::new(dtype, [dim]),
                limit,
            )
        };
        let tensor = load("sample", "float32", TensorDimension::Symbol("n".into()), 8)?;
        assert_eq!(tensor.shape(), &[2]);
        assert_eq!(tensor.as_slice_f32()?, &[0.25, -0.5]);
        assert!(load("other", "float32", TensorDimension::Fixed(2), 8).is_err());
        assert!(load("sample", "float32", TensorDimension::Any, 7).is_err());
        assert!(load("absent", "float32", TensorDimension::Any, 8).is_err());
        assert!(load("sample", "int32", TensorDimension::Any, 8).is_err());
        file.set_len(file.metadata()?.len() - 1)?;
        assert!(load("sample", "float32", TensorDimension::Any, 8).is_err());
        file.rewind()?;
        file.write_all(&(1024_u64 * 1024).to_le_bytes())?;
        file.set_len(1024 * 1024 + 8)?;
        let err = load("sample", "float32", TensorDimension::Any, 8)
            .err()
            .context("oversize header")?;
        assert!(err.to_string().contains("1 MiB"));
        Ok(())
    }
}
