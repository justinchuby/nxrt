//! Composable modeling modules. Public graph IO belongs to tasks, not forward.
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
    functional::{self, WeightOrientation},
};
use nxrt_ir::{Attribute, DataType};

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("modeling module: {detail}"))
}
fn compute_dtype(dtype: DataType) -> Result<()> {
    if matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        Ok(())
    } else {
        Err(invalid(format!(
            "compute dtype {dtype:?} is not a declared floating computation type"
        )))
    }
}
/// Construct state or padding in its final storage type, including empty KV axes.
pub(crate) fn zeros(op: &mut OpBuilder<'_>, shape: Input<'_>, dtype: DataType) -> Result<Value> {
    compute_dtype(dtype)?;
    if dtype == DataType::Float32 {
        return op.onnx("ConstantOfShape", &[shape], &[]);
    }
    let zero = nxrt_ir::TensorData::from_raw(dtype, vec![1], vec![0; dtype.byte_size()]);
    op.onnx(
        "ConstantOfShape",
        &[shape],
        &[("value", Attribute::Tensor(zero))],
    )
}

pub(crate) fn scatter_add(
    op: &mut OpBuilder<'_>,
    base: &Value,
    indices: &Value,
    updates: &Value,
) -> Result<Value> {
    op.onnx(
        "ScatterND",
        &[base.into(), indices.into(), updates.into()],
        &[("reduction", Attribute::String(b"add".to_vec()))],
    )
}

/// Convert per-sample [batch, groups, selections] row IDs to offsets in
/// a flat [batch * rows, ...] activation without expanding over channels.
pub(crate) fn batch_row_indices(
    op: &mut OpBuilder<'_>,
    ids: &Value,
    batch: i64,
    rows: i64,
) -> Result<Value> {
    let end = batch
        .checked_mul(rows)
        .ok_or_else(|| invalid("row index overflow"))?;
    let offsets = op.onnx(
        "Range",
        &[Input::I64(0), Input::I64(end), Input::I64(rows)],
        &[],
    )?;
    let offsets = op.reshape_to(&offsets, &[batch, 1, 1])?;
    op.add(ids, &offsets)
}

/// Read an original parameter using an explicit computation precision policy.
/// This constructs graph operations; the canonical loader retains the payload.
pub fn read_parameter(
    op: &mut OpBuilder<'_>,
    parameter: &Parameter,
    dtype: DataType,
) -> Result<Value> {
    compute_dtype(dtype)?;
    parameter.validate_geometry()?;
    let binding = parameter.binding();
    if binding.storage_dtype == DataType::Float8E4M3FN && binding.packed_format.is_none() {
        return Err(invalid(format!(
            "parameter {:?} uses Float8E4M3FN, which requires an explicit selected-row or tiled-scale read; use the original quantization layout instead of an ordinary dense parameter read",
            binding.name
        )));
    }
    let raw = op.parameter(parameter)?;
    if let Some(format) = &binding.packed_format {
        let dimensions = binding
            .logical_shape
            .iter()
            .map(|&n| {
                i64::try_from(n).map_err(|_| {
                    invalid(format!(
                        "parameter {:?} logical dimension {n} exceeds int64",
                        binding.name
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        op.onnx(
            "DequantizePacked",
            &[Input::Value(&raw)],
            &[
                ("format", Attribute::String(format.as_bytes().to_vec())),
                ("shape", Attribute::Ints(dimensions)),
                ("output_dtype", Attribute::Int(i64::from(dtype.to_onnx()))),
            ],
        )
    } else {
        let logical = unpacked_parameter_view(op, binding, raw)?;
        if binding.storage_dtype == dtype {
            Ok(logical)
        } else {
            op.cast(&logical, dtype)
        }
    }
}

fn unpacked_parameter_view(
    op: &mut OpBuilder<'_>,
    binding: &crate::component::TensorBinding,
    raw: Value,
) -> Result<Value> {
    if binding.storage_shape == binding.logical_shape {
        return Ok(raw);
    }
    let dimensions = binding
        .logical_shape
        .iter()
        .map(|&n| {
            i64::try_from(n).map_err(|_| {
                invalid(format!(
                    "parameter {:?} logical dimension {n} exceeds INT64",
                    binding.name
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    op.reshape_to(&raw, &dimensions)
}

pub(crate) fn read_parameter_rows(
    op: &mut OpBuilder<'_>,
    parameter: &Parameter,
    indices: &Value,
    dtype: DataType,
) -> Result<Value> {
    lookup_rows(op, parameter, indices, dtype, false)
}

/// Collapse leading table axes as row-major views before selected-row lookup.
pub(crate) fn read_flattened_parameter_rows(
    op: &mut OpBuilder<'_>,
    parameter: &Parameter,
    indices: &Value,
    dtype: DataType,
) -> Result<Value> {
    lookup_rows(op, parameter, indices, dtype, true)
}

fn lookup_rows(
    op: &mut OpBuilder<'_>,
    parameter: &Parameter,
    indices: &Value,
    dtype: DataType,
    flatten: bool,
) -> Result<Value> {
    compute_dtype(dtype)?;
    parameter.validate_geometry()?;
    let binding = parameter.binding();
    let rank = binding.logical_shape.len();
    if flatten && rank < 2 {
        return Err(invalid(
            "flattened row lookup needs a table of rank at least two",
        ));
    }
    // Packed blocks need DequantizePacked before lookup. Fixed-width storage
    // keeps its original precision until after selection in both table views.
    let mut table = if binding.packed_format.is_some() {
        read_parameter(op, parameter, dtype)?
    } else {
        let raw = op.parameter(parameter)?;
        unpacked_parameter_view(op, binding, raw)?
    };
    if flatten {
        table = op.onnx(
            "Flatten",
            &[(&table).into()],
            &[("axis", Attribute::Int(rank as i64 - 1))],
        )?;
    }
    let rows = functional::embedding(op, &table, indices)?;
    if binding.packed_format.is_none() && binding.storage_dtype != dtype {
        op.cast(&rows, dtype)
    } else {
        Ok(rows)
    }
}

#[derive(Clone)]
pub struct Linear {
    bounds: Option<Box<[Parameter; 4]>>,
    output_scale: Option<Parameter>,
    weight: Parameter,
    bias: Option<Parameter>,
    dtype: DataType,
    orientation: WeightOrientation,
}
impl Linear {
    pub fn new(weight: Parameter, bias: Option<Parameter>, dtype: DataType) -> Result<Self> {
        Self::with_orientation(weight, bias, dtype, WeightOrientation::OutputInput)
    }

    /// Bind an original matrix with explicit input/output axes, without repacking it.
    pub fn with_orientation(
        weight: Parameter,
        bias: Option<Parameter>,
        dtype: DataType,
        orientation: WeightOrientation,
    ) -> Result<Self> {
        compute_dtype(dtype)?;
        weight.validate_geometry()?;
        if let Some(bias) = &bias {
            bias.validate_geometry()?;
        }
        let shape = &weight.binding().logical_shape;
        if shape.len() != 2 || shape.contains(&0) {
            return Err(invalid(format!(
                "linear weight {:?} has actual logical shape {shape:?}; expected positive rank-two dimensions in {orientation:?} order; correct the original projection geometry",
                weight.binding().name,
            )));
        }
        if orientation == WeightOrientation::InputOutput && weight.binding().packed_format.is_some()
        {
            return Err(invalid(format!(
                "linear weight {:?} cannot use input-major axes with packed storage; supply an unpacked original matrix",
                weight.binding().name,
            )));
        }
        let output = shape[Self::output_axis(orientation)];
        if let Some(bias) = &bias
            && bias.binding().logical_shape != [output]
        {
            return Err(invalid(format!(
                "linear weight {:?} has actual logical shape {shape:?}, but bias {:?} has actual logical shape {:?}; expected one bias value per projection output feature, shape [{}]; supply the original bias matching this weight's output width",
                weight.binding().name,
                bias.binding().name,
                bias.binding().logical_shape,
                output
            )));
        }
        Ok(Self {
            bounds: None,
            output_scale: None,
            weight,
            bias,
            dtype,
            orientation,
        })
    }
    /// Multiply the projection output by a single-element tensor before the bias.
    pub(crate) fn with_output_scale(mut self, scale: Parameter) -> Result<Self> {
        scale.validate_geometry()?;
        let shape = &scale.binding().logical_shape;
        if shape.iter().product::<usize>() != 1 {
            return Err(invalid(format!(
                "linear weight {:?} has output scale {:?} with actual logical shape {shape:?}; expected a single Float32 value; supply the original per-tensor scale",
                self.weight.binding().name,
                scale.binding().name
            )));
        }
        self.output_scale = Some(scale);
        Ok(self)
    }
    /// Apply scalar bounds before and after a projection in compute dtype.
    /// Bounds are input minimum/maximum followed by output minimum/maximum.
    pub fn with_bounds(mut self, bounds: [Parameter; 4]) -> Self {
        self.bounds = Some(Box::new(bounds));
        self
    }
    fn clip(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        low: &Parameter,
        high: &Parameter,
    ) -> Result<Value> {
        let mut scalar = |p: &Parameter| {
            let v = read_parameter(op, p, self.dtype)?;
            match p.binding().logical_shape.as_slice() {
                [] => Ok(v),
                [1] => op.onnx("Squeeze", &[(&v).into(), Input::Ints(&[0])], &[]),
                shape => Err(invalid(format!(
                    "linear bound {:?} has shape {shape:?}; supply a scalar or singleton bound",
                    p.binding().name
                ))),
            }
        };
        let lo = scalar(low)?;
        let hi = scalar(high)?;
        op.onnx("Clip", &[(&x).into(), (&lo).into(), (&hi).into()], &[])
    }
    pub fn input_width(&self) -> usize {
        self.weight.binding().logical_shape[1 - Self::output_axis(self.orientation)]
    }
    pub fn output_width(&self) -> usize {
        self.weight.binding().logical_shape[Self::output_axis(self.orientation)]
    }
    fn output_axis(orientation: WeightOrientation) -> usize {
        match orientation {
            WeightOrientation::OutputInput => 0,
            WeightOrientation::InputOutput => 1,
        }
    }
}
impl Module for Linear {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        self.project(op, input, BiasPlacement::AfterProjection)
    }
}

enum BiasPlacement {
    AfterProjection,
    Gemm,
}

impl Linear {
    /// Use Gemm's C input when the source specifies an affine map and does
    /// not require a separately rounded matrix product before adding bias.
    pub(crate) fn affine(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        self.project(op, input, BiasPlacement::Gemm)
    }

    fn project(
        &self,
        op: &mut OpBuilder<'_>,
        input: Value,
        placement: BiasPlacement,
    ) -> Result<Value> {
        op.type_info(&input)?;
        let input = match self.bounds.as_deref() {
            Some([lo, hi, _, _]) => self.clip(op, input, lo, hi)?,
            None => input,
        };
        let weight = read_parameter(op, &self.weight, self.dtype)?;
        let bias = self
            .bias
            .as_ref()
            .map(|bias| read_parameter(op, bias, self.dtype))
            .transpose()?;
        let output = match (&self.output_scale, placement, &bias) {
            (None, BiasPlacement::Gemm, Some(bias)) => {
                let trans_b = self.orientation == WeightOrientation::OutputInput;
                functional::validate_linear(op, &input, &weight, Some(bias), trans_b)?;
                op.onnx(
                    "Gemm",
                    &[(&input).into(), (&weight).into(), bias.into()],
                    &[("transB", Attribute::Int(i64::from(trans_b)))],
                )?
            }
            (None, _, _) => {
                functional::linear(op, &input, &weight, bias.as_ref(), self.orientation)?
            }
            (Some(scale), _, _) => {
                let projection = functional::linear(op, &input, &weight, None, self.orientation)?;
                let scale = read_parameter(op, scale, self.dtype)?;
                let scaled = op.mul(&projection, &scale)?;
                match &bias {
                    Some(bias) => op.add(&scaled, bias)?,
                    None => scaled,
                }
            }
        };
        match self.bounds.as_deref() {
            Some([_, _, lo, hi]) => self.clip(op, output, lo, hi),
            None => Ok(output),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    Relu,
    GeluErf,
    GeluTanh,
    QuickGelu,
    ReluSquared,
}
impl Activation {
    /// Gate two projections of the same shape. GLU inputs are ordered, gate first.
    pub(crate) fn gated(self, op: &mut OpBuilder<'_>, gate: Value, up: Value) -> Result<Value> {
        let inputs = [Input::Value(&gate), Input::Value(&up)];
        match self {
            Self::Silu => op.onnx("SwiGLU", &inputs, &[]),
            Self::QuickGelu => op.onnx("SwiGLU", &inputs, &[("alpha", Attribute::Float(1.702))]),
            Self::GeluErf => op.onnx("GeGLU", &inputs, &[]),
            Self::GeluTanh => op.onnx(
                "GeGLU",
                &inputs,
                &[("approximate", Attribute::String(b"tanh".to_vec()))],
            ),
            Self::Relu | Self::ReluSquared => {
                let activated = self.forward(op, gate)?;
                op.mul(&activated, &up)
            }
        }
    }

    fn clamped_gate(
        self,
        op: &mut OpBuilder<'_>,
        gate: Value,
        up: Value,
        limit: f32,
        after: bool,
    ) -> Result<Value> {
        let up = op.onnx(
            "Clip",
            &[Input::Value(&up), Input::F32(-limit), Input::F32(limit)],
            &[],
        )?;
        let gate = if after { self.forward(op, gate)? } else { gate };
        let gate = op.onnx(
            "Clip",
            &[Input::Value(&gate), Input::Missing, Input::F32(limit)],
            &[],
        )?;
        if after {
            op.mul(&gate, &up)
        } else {
            self.gated(op, gate, up)
        }
    }
}

impl Module for Activation {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        match self {
            Self::Silu => functional::silu(op, &input),
            Self::Relu => op.unary("Relu", &input),
            Self::ReluSquared => {
                let activated = op.unary("Relu", &input)?;
                op.mul(&activated, &activated)
            }
            Self::GeluErf => functional::gelu(op, &input, functional::GeluApproximation::Erf),
            Self::GeluTanh => functional::gelu(op, &input, functional::GeluApproximation::Tanh),
            Self::QuickGelu => op.onnx(
                "Swish",
                &[Input::Value(&input)],
                &[("alpha", Attribute::Float(1.702))],
            ),
        }
    }
}

pub(crate) fn tanh_bounded_relu_squared(
    op: &mut OpBuilder<'_>,
    x: Value,
    limit: f32,
) -> Result<Value> {
    let scaled = op.onnx("Mul", &[(&x).into(), Input::F32(1.0 / limit)], &[])?;
    let tanh = op.unary("Tanh", &scaled)?;
    let limited = op.onnx("Mul", &[(&tanh).into(), Input::F32(limit)], &[])?;
    Activation::ReluSquared.forward(op, limited)
}

#[derive(Clone)]
pub struct RmsNorm {
    scale: Parameter,
    scale_offset: f32,
    epsilon: f32,
    dtype: DataType,
}
impl RmsNorm {
    pub fn new(scale: Parameter, epsilon: f32, dtype: DataType) -> Result<Self> {
        compute_dtype(dtype)?;
        scale.validate_geometry()?;
        if !epsilon.is_finite() || epsilon <= 0. || scale.binding().logical_shape.len() != 1 {
            return Err(invalid(
                "RMS normalization requires a finite positive epsilon and a vector scale",
            ));
        }
        Ok(Self {
            scale,
            scale_offset: 0.,
            epsilon,
            dtype,
        })
    }

    /// Add a constant to the checkpoint scale in the graph, preserving source storage.
    pub fn with_scale_offset(mut self, offset: f32) -> Result<Self> {
        if !offset.is_finite() {
            return Err(invalid(
                "RMS scale offset must be finite; restore the source normalization rule",
            ));
        }
        self.scale_offset = offset;
        Ok(self)
    }
}
/// Last-axis RMS normalization for FP32 activations without a learned scale.
/// A shared scalar broadcasts across the feature axis regardless of head width.
pub(crate) fn unit_rms_norm(op: &mut OpBuilder<'_>, input: &Value, epsilon: f32) -> Result<Value> {
    functional::unit_rms_norm(op, input, epsilon)
}

impl Module for RmsNorm {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let scale = read_parameter(op, &self.scale, self.dtype)?;
        let scale = if self.scale_offset == 0. {
            scale
        } else if self.dtype == DataType::Float32 {
            op.onnx(
                "Add",
                &[Input::Value(&scale), Input::F32(self.scale_offset)],
                &[],
            )?
        } else {
            let offset = op.onnx(
                "Cast",
                &[Input::F32(self.scale_offset)],
                &[("to", Attribute::Int(i64::from(self.dtype.to_onnx())))],
            )?;
            op.add(&scale, &offset)?
        };
        functional::rms_norm(op, &input, &scale, -1, self.epsilon)
    }
}

#[derive(Clone)]
pub struct LayerNorm {
    // None is genuine non-affine normalization; a bias cannot exist alone.
    affine: Option<(Parameter, Option<Parameter>)>,
    storage_scale_offset: Option<f32>,
    epsilon: f32,
    dtype: DataType,
}
impl LayerNorm {
    pub fn new(
        scale: Parameter,
        bias: Option<Parameter>,
        epsilon: f32,
        dtype: DataType,
    ) -> Result<Self> {
        compute_dtype(dtype)?;
        scale.validate_geometry()?;
        if let Some(bias) = &bias {
            bias.validate_geometry()?;
        }
        if !epsilon.is_finite() || epsilon <= 0. || scale.binding().logical_shape.len() != 1 {
            return Err(invalid(format!(
                "LayerNorm requires a finite positive epsilon and a vector scale; actual scale {:?} has logical shape {:?}, epsilon {epsilon:?}; correct the original scale geometry or normalization epsilon",
                scale.binding().name,
                scale.binding().logical_shape
            )));
        }
        if let Some(bias) = &bias
            && bias.binding().logical_shape != scale.binding().logical_shape
        {
            return Err(invalid(format!(
                "LayerNorm bias and scale must have the same feature geometry; actual scale {:?} shape {:?}, bias {:?} shape {:?}; supply the original bias matching that scale",
                scale.binding().name,
                scale.binding().logical_shape,
                bias.binding().name,
                bias.binding().logical_shape
            )));
        }
        Ok(Self {
            affine: Some((scale, bias)),
            storage_scale_offset: None,
            epsilon,
            dtype,
        })
    }
    pub(crate) fn with_storage_scale_offset(mut self, offset: f32) -> Result<Self> {
        let Some((scale, _)) = &self.affine else {
            return Err(invalid(
                "LayerNorm scale offset requires an original affine scale",
            ));
        };
        let binding = scale.binding();
        if !offset.is_finite()
            || binding.packed_format.is_some()
            || !matches!(
                binding.storage_dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
        {
            return Err(invalid(format!(
                "LayerNorm scale {:?} needs a finite offset and unpacked floating storage; restore the original scale and offset",
                binding.name,
            )));
        }
        self.storage_scale_offset = Some(offset);
        Ok(self)
    }

    pub fn without_affine(epsilon: f32, dtype: DataType) -> Result<Self> {
        compute_dtype(dtype)?;
        if !epsilon.is_finite() || epsilon <= 0. {
            return Err(invalid(format!(
                "non-affine LayerNorm epsilon {epsilon:?} must be finite and positive; correct the source normalization declaration"
            )));
        }
        Ok(Self {
            affine: None,
            storage_scale_offset: None,
            epsilon,
            dtype,
        })
    }
}
fn validate_layer_norm_input(op: &OpBuilder<'_>, input: &Value, dtype: DataType) -> Result<()> {
    let info=op.type_info(input)?.ok_or_else(||invalid(format!("LayerNorm input {input:?} requires declared rank and dtype; supply typed activation geometry")))?;
    if info.shape.is_empty() || info.dtype != dtype {
        return Err(invalid(format!(
            "LayerNorm input {input:?} has actual shape {:?}/dtype {:?}; expected rank>=1 and computation dtype {dtype:?}; correct or explicitly cast the activation before normalization",
            info.shape, info.dtype
        )));
    }
    Ok(())
}
// Standard LayerNormalization requires Scale even for unweighted source math.
// The graph builder interns this bounded identity scalar, never an H-sized Vec.
fn unit_layer_normalize(
    op: &mut OpBuilder<'_>,
    input: Value,
    epsilon: f32,
    dtype: DataType,
) -> Result<Value> {
    validate_layer_norm_input(op, &input, dtype)?;
    if let Some(info) = op.type_info(&input)?
        && info.shape.last().and_then(|d| d.as_const()) == Some(0)
    {
        return Err(invalid(format!(
            "non-affine LayerNorm input {input:?} has actual shape {:?} with zero normalized feature extent; supply a positive feature width (symbolic extents are checked by the standard operator at runtime)",
            info.shape
        )));
    }
    if dtype == DataType::Float32 {
        return functional::layer_norm_last_axis(op, &input, Input::F32(1.), None, epsilon);
    }
    let unit = op.onnx(
        "Cast",
        &[Input::F32(1.)],
        &[("to", Attribute::Int(dtype.to_onnx() as i64))],
    )?;
    functional::layer_norm_last_axis(op, &input, (&unit).into(), None, epsilon)
}
impl Module for LayerNorm {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        let Some((scale, bias)) = &self.affine else {
            return unit_layer_normalize(op, input, self.epsilon, self.dtype);
        };
        validate_layer_norm_input(op, &input, self.dtype)?;
        let scale = if let Some(offset) = self.storage_scale_offset {
            let storage = scale.binding().storage_dtype;
            let stored = read_parameter(op, scale, storage)?;
            let effective = if storage == DataType::Float32 {
                op.onnx("Add", &[(&stored).into(), Input::F32(offset)], &[])?
            } else {
                let offset = op.onnx(
                    "Cast",
                    &[Input::F32(offset)],
                    &[("to", Attribute::Int(i64::from(storage.to_onnx())))],
                )?;
                op.add(&stored, &offset)?
            };
            op.cast(&effective, self.dtype)?
        } else {
            read_parameter(op, scale, self.dtype)?
        };
        let bias = bias
            .as_ref()
            .map(|b| read_parameter(op, b, self.dtype))
            .transpose()?;
        functional::layer_norm_last_axis(op, &input, (&scale).into(), bias.as_ref(), self.epsilon)
    }
}

#[derive(Clone)]
pub struct GatedMlp {
    pair: ProjectionPair,
    down: Linear,
    activation: Activation,
    sub_norm: Option<RmsNorm>,
    swiglu_clamp: Option<(f32, bool)>,
}
impl GatedMlp {
    pub fn new(pair: ProjectionPair, down: Linear, activation: Activation) -> Result<Self> {
        Self::with_options(pair, down, activation, None, None)
    }
    pub(crate) fn with_sub_norm(
        pair: ProjectionPair,
        down: Linear,
        activation: Activation,
        sub_norm: Option<RmsNorm>,
    ) -> Result<Self> {
        Self::with_options(pair, down, activation, sub_norm, None)
    }
    pub(crate) fn with_options(
        pair: ProjectionPair,
        down: Linear,
        activation: Activation,
        sub_norm: Option<RmsNorm>,
        swiglu_clamp: Option<(f32, bool)>,
    ) -> Result<Self> {
        let widths = pair.output_widths();
        if widths[0] != widths[1] || down.input_width() != widths[0] {
            return Err(invalid(format!(
                "gated MLP requires matching gate/up geometry and a compatible final projection: pair output widths {widths:?}, down input width {}",
                down.input_width()
            )));
        }
        if let Some(norm) = &sub_norm
            && norm.scale.binding().logical_shape != [down.input_width()]
        {
            return Err(invalid(format!(
                "gated MLP sub-norm {:?} has shape {:?}, expected intermediate width [{}]",
                norm.scale.binding().name,
                norm.scale.binding().logical_shape,
                down.input_width()
            )));
        }
        if let Some((limit, _)) = swiglu_clamp
            && !(limit.is_finite() && limit > 0.0)
        {
            return Err(invalid(
                "gated MLP SwiGLU clamp limit must be finite and positive",
            ));
        }
        Ok(Self {
            pair,
            down,
            activation,
            sub_norm,
            swiglu_clamp,
        })
    }
}
impl Module for GatedMlp {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let (gate, up) = self.pair.forward(op, input)?;
        let mut product = if let Some((limit, clamp_after_silu)) = self.swiglu_clamp {
            self.activation
                .clamped_gate(op, gate, up, limit, clamp_after_silu)?
        } else {
            self.activation.gated(op, gate, up)?
        };
        if let Some(sub_norm) = &self.sub_norm {
            product = op.with_scope("ffn_sub_norm", |op| sub_norm.forward(op, product))?;
        }
        self.down.forward(op, product)
    }
}

#[derive(Clone)]
pub struct Mlp {
    up: Linear,
    down: Linear,
    activation: Activation,
}
impl Mlp {
    pub(crate) fn input_width(&self) -> usize {
        self.up.input_width()
    }

    pub fn new(up: Linear, down: Linear, activation: Activation) -> Result<Self> {
        if up.output_width() != down.input_width() {
            return Err(invalid(
                "MLP intermediate projection geometry does not match",
            ));
        }
        Ok(Self {
            up,
            down,
            activation,
        })
    }
}
impl Module for Mlp {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let up = self.up.forward(op, input)?;
        let activated = self.activation.forward(op, up)?;
        self.down.forward(op, activated)
    }
}

/// Scalar coefficient for xIELU: either an original
/// tensor parameter or a scalar float stored in GGUF layer metadata (`llama.cpp`).
#[derive(Clone)]
pub enum XIeluScalar {
    Parameter(Parameter),
    Scalar(f32),
}

/// Plain two-layer MLP with learnable xIELU activation (`apertus`).
#[derive(Clone)]
pub struct XIeluMlp {
    up: Linear,
    down: Linear,
    alpha_p: XIeluScalar,
    alpha_n: XIeluScalar,
    beta: XIeluScalar,
    eps: XIeluScalar,
    dtype: DataType,
}
impl XIeluMlp {
    pub fn new(
        up: Linear,
        down: Linear,
        alpha_p: XIeluScalar,
        alpha_n: XIeluScalar,
        beta: XIeluScalar,
        eps: XIeluScalar,
        dtype: DataType,
    ) -> Result<Self> {
        compute_dtype(dtype)?;
        if up.output_width() != down.input_width() {
            return Err(invalid(
                "xIELU MLP intermediate projection geometry does not match",
            ));
        }
        for (role, value) in [
            ("alpha_p", &alpha_p),
            ("alpha_n", &alpha_n),
            ("beta", &beta),
            ("eps", &eps),
        ] {
            match value {
                XIeluScalar::Parameter(p) => {
                    p.validate_geometry()?;
                    let s = p.binding().logical_shape.as_slice();
                    if !(s.is_empty() || s == [1]) {
                        return Err(invalid(format!(
                            "xIELU {role} requires a scalar or [1] tensor; restore the original coefficient"
                        )));
                    }
                }
                XIeluScalar::Scalar(v) => {
                    if !v.is_finite() {
                        return Err(invalid(format!(
                            "xIELU {role} must be finite; restore the original coefficient"
                        )));
                    }
                }
            }
        }
        Ok(Self {
            up,
            down,
            alpha_p,
            alpha_n,
            beta,
            eps,
            dtype,
        })
    }
}
impl Module for XIeluMlp {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let x = self.up.forward(op, input)?;
        let read_scalar = |op: &mut OpBuilder<'_>, value: &XIeluScalar| -> Result<Value> {
            match value {
                XIeluScalar::Parameter(p) => read_parameter(op, p, self.dtype),
                XIeluScalar::Scalar(v) => op.constant(&nxrt_ir::TensorData::from_raw(
                    DataType::Float32,
                    vec![],
                    v.to_le_bytes().to_vec(),
                )),
            }
        };
        let ap = read_scalar(op, &self.alpha_p)?;
        let ap = op.unary("Softplus", &ap)?;
        let an = read_scalar(op, &self.alpha_n)?;
        let an = op.unary("Softplus", &an)?;
        let beta = read_scalar(op, &self.beta)?;
        let eps = read_scalar(op, &self.eps)?;
        let an = op.add(&an, &beta)?;
        let beta_x = op.mul(&x, &beta)?;
        let x_sq = op.mul(&x, &x)?;
        let ap_x2 = op.mul(&ap, &x_sq)?;
        let pos = op.add(&ap_x2, &beta_x)?;
        let clamped = op.onnx("Min", &[Input::Value(&x), Input::Value(&eps)], &[])?;
        let exp_m1 = op.unary("Expm1", &clamped)?;
        let an_exp = op.mul(&an, &exp_m1)?;
        let an_x = op.mul(&an, &x)?;
        let neg_base = op.sub(&an_exp, &an_x)?;
        let neg = op.add(&neg_base, &beta_x)?;
        let cond = op.onnx("Greater", &[Input::Value(&x), Input::F32(0.0)], &[])?;
        let activated = op.onnx(
            "Where",
            &[Input::Value(&cond), Input::Value(&pos), Input::Value(&neg)],
            &[],
        )?;
        self.down.forward(op, activated)
    }
}

mod routed;
mod split_routed;
pub use routed::{
    CorrectedSigmoidRouter, ExpertGateUp, ExpertLinear, GateUpValues, RoutedMlp, Routing,
    SelectedNormalization, build_corrected_sigmoid_router,
};
pub use routed::{
    ExpertActivation, ExpertGroupRouting, ExpertGroupScoring, ExpertWeightPlacement, RouterScore,
};
pub use split_routed::{SplitExpert, SplitRoutedMlp};

mod mamba;
pub(crate) use mamba::{MambaMixer, RawMambaFeedback};
mod mamba1;
pub use mamba1::{
    Mamba1Mixer, Mamba1MixerConfig, Mamba1MixerInputs, Mamba1MixerOutputs, Mamba1MixerWeights,
};
mod mamba2;
pub use mamba2::{
    Mamba2Mixer, Mamba2MixerConfig, Mamba2MixerInputs, Mamba2MixerOutputs, Mamba2MixerWeights,
};

mod projection_views;
mod tiled_fp8;
pub use projection_views::{
    GroupedProjection, HeadwiseGateOutputs, HeadwiseGateProjection, split_last,
};
pub use tiled_fp8::TiledFp8Weight;

mod ngram;
pub use ngram::{NGramConfig, NGramInputs, NGramLookup, NGramOutputs};

mod stateful;
pub use stateful::{CausalDepthwiseConv, ShortConvActivation, ShortConvInputs, ShortConvOutputs};

mod stream_residual;
pub use stream_residual::{
    GatedResidual, GroupedRmsNorm, ResidualContext, ResidualInput, ScaleConvention, StreamGeometry,
    StreamMixer,
};

pub mod grouped_selection;

mod conditioned_ngram;
pub use conditioned_ngram::{
    ConditionedNGram, ConditionedNGramInputs, ConditionedNGramOutputs, ConditionedNGramWeights,
};

mod gated_delta;
pub use gated_delta::{GatedDeltaConfig, GatedDeltaCore, GatedDeltaInputs, GatedDeltaOutputs};

mod gated_delta_mixer;
pub(crate) use gated_delta_mixer::GatedDeltaValidPrefix;
pub use gated_delta_mixer::{
    GatedDeltaMixer, GatedDeltaMixerConfig, GatedDeltaMixerInputs, GatedDeltaMixerOutputs,
    GatedDeltaMixerWeights, GatedDeltaOutputGate, RmsNormGated, RmsNormGatedInputs,
    RmsNormGatedOutputs, ValueHeadLayout,
};

pub mod rank_to_physical;

mod compression_groups;
pub use compression_groups::{
    CompressionCountLayout, CompressionGroups, CompressionGroupsInputs, CompressionGroupsOutputs,
};

mod pooled_key_indexer;
pub(crate) use pooled_key_indexer::IndexerStepInputs;
pub use pooled_key_indexer::{
    IndexProjectionWeights, PooledKeyIndexer, PooledKeyIndexerConfig, PooledKeyIndexerInputs,
    PooledKeyIndexerOutputs, PooledKeyIndexerWeights,
};

mod routed_shared;
pub use routed_shared::RoutedWithShared;
pub(crate) use routed_shared::{SharedBranch, SharedGate};

mod compression_boundaries;
pub use compression_boundaries::{
    CompressionQueryBoundaries, CompressionQueryInputs, CompressionQueryOutputs,
};
mod indexed_sparse_attention;
pub(crate) mod sparse_mask;
pub use indexed_sparse_attention::{
    IndexedAttentionCache, IndexedSparseAttention, IndexedSparseAttentionConfig,
    IndexedSparseAttentionInputs, IndexedSparseAttentionOutputs,
};

mod attention_window;
pub use attention_window::{
    ChunkedAttentionMask, PrefixWindowInputs, PrefixWindowMask, SlidingWindowMask, WindowInputs,
    prefix_lm_mask,
};

mod projection;
pub use projection::{Projection3, ProjectionPair, ProjectionPairWeights, ProjectionValues};

mod softcap;
pub use softcap::Softcap;

mod learned_position;
pub use learned_position::LearnedAbsolutePosition;

mod head_layer_norm;
pub use head_layer_norm::HeadLayerNorm;

mod linear_distance_bias;
pub use linear_distance_bias::{
    LinearDistanceBias, PositionBiasInputs, PositionCausalMask, PositionMaskValue,
};

#[test]
fn flattened_lookup_uses_logical_rank_and_retains_storage() -> Result<()> {
    use crate::{
        builder::{GraphBuilder, Limits},
        component::TensorBinding,
    };
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 256,
    });
    let indices = graph.input("indices", DataType::Int64, vec![1.into()])?;
    let parameter = Parameter::new(TensorBinding {
        name: "table".into(),
        storage_dtype: DataType::Float16,
        storage_shape: vec![6, 4],
        logical_shape: vec![2, 3, 4],
        packed_format: None,
    });
    let rows =
        read_flattened_parameter_rows(&mut graph.ops(), &parameter, &indices, DataType::Float32)?;
    graph.output("rows", &rows)?;
    let graph = graph.finish()?;
    assert_eq!(
        graph.value(graph.outputs()[0]).shape(),
        &[1.into(), 4.into()]
    );
    let table = graph
        .initializers()
        .values()
        .find(|w| w.dtype() == DataType::Float16)
        .unwrap();
    assert_eq!(table.dims(), [6, 4]);
    Ok(())
}
mod choice;
pub use choice::ExpertChoice;
