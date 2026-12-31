use super::*;
pub(super) fn dtype(d: DataType) -> Option<Dtype> {
    Some(match d {
        DataType::Float32 => Dtype::Float32,
        DataType::Uint8 => Dtype::Uint8,
        DataType::Int8 => Dtype::Int8,
        DataType::Uint16 => Dtype::Uint16,
        DataType::Int16 => Dtype::Int16,
        DataType::Int32 => Dtype::Int32,
        DataType::Int64 => Dtype::Int64,
        DataType::String => Dtype::String,
        DataType::Bool => Dtype::Bool,
        DataType::Float16 => Dtype::Float16,
        DataType::Float64 => Dtype::Float64,
        DataType::Uint32 => Dtype::Uint32,
        DataType::Uint64 => Dtype::Uint64,
        DataType::Complex64 => Dtype::Complex64,
        DataType::Complex128 => Dtype::Complex128,
        DataType::BFloat16 => Dtype::Bfloat16,
        DataType::Float8E4M3FN => Dtype::Float8e4m3fn,
        DataType::Float8E4M3FNUZ => Dtype::Float8e4m3fnuz,
        DataType::Float8E5M2 => Dtype::Float8e5m2,
        DataType::Float8E5M2FNUZ => Dtype::Float8e5m2fnuz,
        DataType::Uint4 => Dtype::Uint4,
        DataType::Int4 => Dtype::Int4,
        DataType::Float4E2M1 => Dtype::Float4e2m1,
        DataType::Float8E8M0 => Dtype::Float8e8m0,
        DataType::Uint2 => Dtype::Uint2,
        DataType::Int2 => Dtype::Int2,
        _ => return None,
    })
}
pub(super) fn extent(d: &Dim, symbols: &Names<usize>) -> Result<usize> {
    Ok(match d {
        Dim::Fixed(n) => usize::try_from(*n)?,
        Dim::Symbol(s) => *symbols.get(s).with_context(|| {
            format!("unbound extent {s}, supply the corresponding program input")
        })?,
    })
}
pub(super) fn check(
    t: &TensorType,
    value: &Tensor,
    symbols: &mut Names<usize>,
    skip: Option<usize>,
) -> Result<()> {
    ensure!(
        dtype(value.dtype) == Some(t.dtype) && t.shape.len() == value.shape.len(),
        "expected {t:?}, got {:?} {:?}, match dtype and rank",
        value.dtype,
        value.shape
    );
    for (i, (d, &n)) in t.shape.iter().zip(&value.shape).enumerate() {
        if Some(i) == skip {
            continue;
        }
        if let Dim::Symbol(k) = d {
            symbols.entry(k.clone()).or_insert(n);
        }
        let expected = extent(d, symbols)?;
        ensure!(
            n == expected,
            "axis {i} expected {expected}, got {n}, supply a compatible shape"
        );
    }
    Ok(())
}
impl Budget {
    pub(super) fn charge(&mut self, n: usize) -> Result<()> {
        self.bytes = self.bytes.checked_sub(n).with_context(|| {
            format!(
                "need {n} bytes with {} remaining, increase the program byte budget",
                self.bytes
            )
        })?;
        Ok(())
    }
    fn allocate(
        &mut self,
        allocator: &HostTensorAllocator,
        d: DataType,
        shape: Vec<usize>,
    ) -> Result<Tensor> {
        let size = shape
            .iter()
            .try_fold(d.byte_size(), |a, &b| a.checked_mul(b))
            .context("tensor size overflow, reduce the declared extents")?;
        self.charge(size)?;
        Ok(allocator.zeros(d, shape)?)
    }
    pub(super) fn fill(
        &mut self,
        allocator: &HostTensorAllocator,
        t: &TensorType,
        x: &Scalar,
        symbols: &Names<usize>,
    ) -> Result<Tensor> {
        let shape = t
            .shape
            .iter()
            .map(|d| extent(d, symbols))
            .collect::<Result<_>>()?;
        let (d, bytes) = match (t.dtype, x) {
            (Dtype::Bool, Scalar::Boolean(b)) => (DataType::Bool, vec![u8::from(*b)]),
            (Dtype::Int8, Scalar::Number(n)) => (
                DataType::Int8,
                (n.as_i64().context("invalid numeric fill")? as i8)
                    .to_ne_bytes()
                    .to_vec(),
            ),
            (Dtype::Int16, Scalar::Number(n)) => (
                DataType::Int16,
                (n.as_i64().context("invalid numeric fill")? as i16)
                    .to_ne_bytes()
                    .to_vec(),
            ),
            (Dtype::Int32, Scalar::Number(n)) => (
                DataType::Int32,
                (n.as_i64().context("invalid numeric fill")? as i32)
                    .to_ne_bytes()
                    .to_vec(),
            ),
            (Dtype::Int64, Scalar::Number(n)) => (
                DataType::Int64,
                n.as_i64()
                    .context("invalid numeric fill")?
                    .to_ne_bytes()
                    .to_vec(),
            ),
            (Dtype::Uint8, Scalar::Number(n)) => (
                DataType::Uint8,
                (n.as_u64().context("invalid numeric fill")? as u8)
                    .to_ne_bytes()
                    .to_vec(),
            ),
            (Dtype::Uint16, Scalar::Number(n)) => (
                DataType::Uint16,
                (n.as_u64().context("invalid numeric fill")? as u16)
                    .to_ne_bytes()
                    .to_vec(),
            ),
            (Dtype::Uint32, Scalar::Number(n)) => (
                DataType::Uint32,
                (n.as_u64().context("invalid numeric fill")? as u32)
                    .to_ne_bytes()
                    .to_vec(),
            ),
            (Dtype::Uint64, Scalar::Number(n)) => (
                DataType::Uint64,
                n.as_u64()
                    .context("invalid numeric fill")?
                    .to_ne_bytes()
                    .to_vec(),
            ),
            (Dtype::Float32, Scalar::Number(n)) => (
                DataType::Float32,
                (n.as_f64().context("invalid numeric fill")? as f32)
                    .to_ne_bytes()
                    .to_vec(),
            ),
            (Dtype::Float64, Scalar::Number(n)) => (
                DataType::Float64,
                n.as_f64()
                    .context("invalid numeric fill")?
                    .to_ne_bytes()
                    .to_vec(),
            ),
            _ => bail!(
                "unsupported host fill {:?}, supply a prepared input",
                t.dtype
            ),
        };
        let mut out = self.allocate(allocator, d, shape)?;
        for dest in out.unique_host_bytes_mut()?.chunks_exact_mut(bytes.len()) {
            dest.copy_from_slice(&bytes);
        }
        Ok(out)
    }
    pub(super) fn append(
        &mut self,
        allocator: &HostTensorAllocator,
        a: &Tensor,
        b: &Tensor,
        axis: usize,
    ) -> Result<Tensor> {
        ensure!(
            a.dtype == b.dtype
                && a.dtype.byte_size() > 0
                && axis < a.shape.len()
                && a.shape.len() == b.shape.len()
                && a.shape
                    .iter()
                    .zip(&b.shape)
                    .enumerate()
                    .all(|(i, (x, y))| i == axis || x == y),
            "append requires matching fixed-width types and non-growth dimensions, got {:?} and {:?} along {axis}",
            a.shape,
            b.shape
        );
        let mut shape = a.shape.clone();
        shape[axis] = shape[axis]
            .checked_add(b.shape[axis])
            .context("append extent overflow, reduce chunk length")?;
        let mut out = self.allocate(allocator, a.dtype, shape)?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let rows: usize = a.shape[..axis].iter().product();
        let (x, y) = (a.try_as_host_bytes()?, b.try_as_host_bytes()?);
        let (m, n) = (x.len() / rows, y.len() / rows);
        for (i, row) in out
            .unique_host_bytes_mut()?
            .chunks_exact_mut(m + n)
            .enumerate()
        {
            row[..m].copy_from_slice(&x[i * m..][..m]);
            row[m..].copy_from_slice(&y[i * n..][..n]);
        }
        Ok(out)
    }
}
pub(super) fn predicate(value: &Tensor) -> Result<bool> {
    match (value.dtype, value.try_as_host_bytes()?) {
        (DataType::Bool, [b @ 0..=1]) => Ok(*b == 1),
        _ => bail!("predicate must contain one Boolean value, check graph results"),
    }
}
pub(super) fn count(value: &Tensor) -> Result<usize> {
    let b = value.try_as_host_bytes()?;
    let n = match value.dtype {
        DataType::Int8 => i128::from(i8::from_ne_bytes(b.try_into()?)),
        DataType::Int16 => i128::from(i16::from_ne_bytes(b.try_into()?)),
        DataType::Int32 => i128::from(i32::from_ne_bytes(b.try_into()?)),
        DataType::Int64 => i128::from(i64::from_ne_bytes(b.try_into()?)),
        DataType::Uint8 => i128::from(u8::from_ne_bytes(b.try_into()?)),
        DataType::Uint16 => i128::from(u16::from_ne_bytes(b.try_into()?)),
        DataType::Uint32 => i128::from(u32::from_ne_bytes(b.try_into()?)),
        DataType::Uint64 => i128::from(u64::from_ne_bytes(b.try_into()?)),
        _ => bail!(
            "supply a byte-aligned integer control, got {:?}",
            value.dtype
        ),
    };
    usize::try_from(n)
        .with_context(|| format!("control {n} must be nonnegative and fit the host index size"))
}
