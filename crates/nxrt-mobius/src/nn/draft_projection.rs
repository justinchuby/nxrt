//! Explicit proposal-only output approximation. The target never consumes
//! this shortlist as its own distribution.
use super::*;

/// A draft head over [batch, sequence, hidden] inputs. With a scorer,
/// only the winning row of each strided bucket receives a rescored logit.
/// The draft distribution is defined by these masked logits.
pub struct DraftProjection {
    output: Linear,
    shortlist: Option<(Linear, i64)>,
}

impl DraftProjection {
    pub fn full(output: Linear) -> Self {
        Self {
            output,
            shortlist: None,
        }
    }

    pub fn output_width(&self) -> usize {
        self.output.output_width()
    }

    /// Both matrices are [vocabulary, hidden]. The scorer is independently
    /// authored and may use any supported packed format. Read the original
    /// rows at storage precision before casting to FP32 for the dot products.
    pub fn with_strided_buckets(mut self, scorer: Parameter, buckets: usize) -> Result<Self> {
        let full = &self.output;
        if full.dtype != DataType::Float32
            || full.orientation != WeightOrientation::OutputInput
            || full.bounds.is_some()
            || full.bias.is_some()
            || full.output_scale.is_some()
            || full.weight.binding().packed_format.is_some()
            || !full.weight.binding().storage_dtype.is_float()
        {
            return Err(invalid(format!(
                "draft output {:?} needs an unpacked [vocabulary, hidden] matrix and plain FP32 projection for selected-row scoring",
                full.weight.binding().name
            )));
        }
        let scorer = Linear::new(scorer, None, DataType::Float32)?;
        let vocab = full.output_width();
        if scorer.output_width() != vocab || scorer.input_width() != full.input_width() {
            return Err(invalid(format!(
                "draft scorer shape {:?} differs from output {:?}; supply matching [vocabulary, hidden] matrices",
                scorer.weight.binding().logical_shape,
                full.weight.binding().logical_shape
            )));
        }
        if buckets == 0
            || buckets > vocab
            || vocab
                .div_ceil(buckets)
                .checked_mul(buckets)
                .and_then(|n| i64::try_from(n).ok())
                .is_none()
        {
            return Err(invalid(format!(
                "draft bucket count {buckets} must be in 1..={vocab} with padded vocabulary fitting INT64; adjust the draft projection"
            )));
        }
        self.shortlist = Some((scorer, buckets as i64));
        Ok(self)
    }
}

impl Module for DraftProjection {
    type Inputs = Value;
    type Outputs = Value;

    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        let Some((scorer, buckets)) = &self.shortlist else {
            return self.output.forward(op, input);
        };
        if op.type_info(&input)?.is_some_and(|info| info.rank() != 3) {
            return Err(invalid(
                "strided draft scoring requires [batch, sequence, hidden] activations; restore the leading axes",
            ));
        }
        let scores = scorer.forward(op, input.clone())?;
        let shape = op.shape(&scores)?;
        let buckets = *buckets;
        let groups = self.output_width().div_ceil(buckets as usize) as i64;
        let tail = groups * buckets - self.output_width() as i64;
        // Every bucket has a real first row. ArgMax chooses it before
        // any padded row even on a tie at negative infinity.
        let padded = if tail == 0 {
            scores
        } else {
            op.onnx(
                "Pad",
                &[
                    (&scores).into(),
                    Input::Ints(&[0, 0, 0, 0, 0, tail]),
                    Input::F32(f32::NEG_INFINITY),
                ],
                &[],
            )?
        };
        let grouped = op.reshape_to(&padded, &[0, 0, groups, buckets])?;
        let best = op.onnx(
            "ArgMax",
            &[(&grouped).into()],
            &[("axis", Attribute::Int(2)), ("keepdims", Attribute::Int(0))],
        )?;
        let base = op.onnx("Mul", &[(&best).into(), Input::I64(buckets)], &[])?;
        let offsets = op.onnx(
            "Range",
            &[Input::I64(0), Input::I64(buckets), Input::I64(1)],
            &[],
        )?;
        let ids = op.add(&base, &offsets)?;
        let rows = read_parameter_rows(op, &self.output.weight, &ids, DataType::Float32)?;
        let x = op.onnx("Unsqueeze", &[(&input).into(), Input::Ints(&[-2])], &[])?;
        let products = op.mul(&rows, &x)?;
        let exact = op.onnx(
            "ReduceSum",
            &[(&products).into(), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        // Draft consumers check every returned logit for nonfinite values.
        // Reserve the lowest finite score for rows outside the shortlist.
        let fill = nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![1],
            f32::MIN.to_le_bytes().to_vec(),
        );
        let empty = op.onnx(
            "ConstantOfShape",
            &[(&shape).into()],
            &[("value", Attribute::Tensor(fill))],
        )?;
        op.onnx(
            "ScatterElements",
            &[(&empty).into(), (&ids).into(), (&exact).into()],
            &[("axis", Attribute::Int(-1))],
        )
    }
}
