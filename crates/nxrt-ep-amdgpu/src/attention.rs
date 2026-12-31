#[cfg(target_os = "linux")]
use crate::hip::{GraphApi, HipKernel, InvocationGraph, overlaps, ptr_arg};
use nxrt_ep_api::{
    EpError, Result,
    attention_window::{AttentionWindow, validate_attention_head_attributes},
};
#[cfg(target_os = "linux")]
use nxrt_ep_api::{
    Kernel, TensorMetadata, TensorMut, TensorView,
    device_recording::{DeviceRecording, DeviceRecordingKernel},
};
#[cfg(target_os = "linux")]
use nxrt_ir::DeviceId;
use nxrt_ir::{DataType, Dim, Node, Shape, TensorLayout};
#[cfg(target_os = "linux")]
use std::{ffi::c_void, sync::Arc};

const THREADS: u32 = 128;
pub(crate) const WAVE64_LANES: usize = 64;
const INPUT_SLOTS: [usize; 5] = [0, 1, 2, 4, 5];

fn unavailable(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU opset-29 Attention: {detail}"))
}

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "Attention"
}

#[derive(Clone)]
pub(crate) struct Spec {
    q_heads: usize,
    kv_heads: usize,
    scale: Option<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cache {
    Float32,
    Float16,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MaskBinding {
    Raw,
    Converted,
}

impl MaskBinding {
    pub(crate) fn dtype(self) -> DataType {
        match self {
            Self::Raw => DataType::Int64,
            Self::Converted => DataType::Bool,
        }
    }

    fn last_axis(self) -> usize {
        match self {
            Self::Raw => 1,
            Self::Converted => 3,
        }
    }
}

impl Cache {
    fn dtype(self) -> DataType {
        match self {
            Self::Float32 => DataType::Float32,
            Self::Float16 => DataType::Float16,
        }
    }

    fn input_dtype(self, slot: usize) -> DataType {
        if slot < 3 {
            DataType::Float32
        } else {
            self.dtype()
        }
    }
}

impl Spec {
    pub(crate) fn parse(node: &Node, opset: u64) -> Result<Self> {
        Self::parse_with_mask(node, opset, false)
    }

    pub(crate) fn parse_with_mask(node: &Node, opset: u64, masked: bool) -> Result<Self> {
        if !matches(node)
            || opset != crate::ONNX_OPSET
            || !node.overload.is_empty()
            || !matches!(
                node.inputs(),
                [Some(_), Some(_), Some(_), mask, Some(_), Some(_)] if mask.is_some() == masked
            )
            || !matches!(node.outputs(), [Some(_), Some(_), Some(_)])
        {
            return Err(unavailable(
                "requires standard opset 29 with Q/K/V, explicit past K/V, and Y/present K/present V; bind a BOOL mask only for the closed masked FP16-cache region",
            ));
        }
        validate_attention_head_attributes(
            opset,
            Some(3),
            node.attr("q_num_heads").is_some(),
            node.attr("kv_num_heads").is_some(),
        )?;
        if AttentionWindow::from_node(node, opset)?.is_active()
            || node.attr("is_causal").and_then(nxrt_ir::Attribute::as_int) != Some(1)
            || node.attributes.keys().any(|key| {
                !matches!(
                    key.as_str(),
                    "is_causal"
                        | "scale"
                        | "q_num_heads"
                        | "kv_num_heads"
                        | "left_window_size"
                        | "right_window_size"
                )
            })
        {
            return Err(unavailable(
                "supports causal attention without window, softcap, or extra score outputs; use another provider for those modes",
            ));
        }
        Self::head_spec(node)
    }

    // Cache calls fix causal attention without windowing in the schema.
    // The default scale depends on runtime head width and must stay absent.
    pub(crate) fn cache_spec(node: &Node) -> Result<Self> {
        if node
            .attributes
            .keys()
            .any(|key| !matches!(key.as_str(), "q_num_heads" | "kv_num_heads" | "scale"))
        {
            return Err(unavailable("unexpected cache attention attribute"));
        }
        Self::head_spec(node)
    }

    pub(crate) fn write_cache_attributes(&self, node: &mut Node) {
        for (key, value) in [
            ("q_num_heads", self.q_heads),
            ("kv_num_heads", self.kv_heads),
        ] {
            // Both values came from positive ONNX INT attributes.
            node.attributes
                .insert(key.into(), nxrt_ir::Attribute::Int(value as i64));
        }
        if let Some(scale) = self.scale {
            node.attributes
                .insert("scale".into(), nxrt_ir::Attribute::Float(scale));
        }
    }

    fn head_spec(node: &Node) -> Result<Self> {
        let heads = |name| {
            node.attr(name)
                .and_then(nxrt_ir::Attribute::as_int)
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n != 0)
                .ok_or_else(|| {
                    unavailable(format!(
                        "declare a positive integer {name} for rank-3 inputs"
                    ))
                })
        };
        let q_heads = heads("q_num_heads")?;
        let kv_heads = heads("kv_num_heads")?;
        if !q_heads.is_multiple_of(kv_heads) {
            return Err(unavailable(format!(
                "query heads {q_heads} must be a multiple of KV heads {kv_heads}"
            )));
        }
        let scale = node
            .attr("scale")
            .map(|attr| {
                attr.as_float()
                    .filter(|n| n.is_finite() && *n > 0.0)
                    .ok_or_else(|| unavailable("scale must be a finite positive float"))
            })
            .transpose()?;
        Ok(Self {
            q_heads,
            kv_heads,
            scale,
        })
    }

    pub(crate) fn supports_inputs(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        self.supports_storage(shapes, dtypes, layouts, Cache::Float32)
    }

    pub(crate) fn supports_storage(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
        cache: Cache,
    ) -> Result<()> {
        if shapes.len() != 6
            || dtypes.len() != 6
            || layouts.len() != 6
            || INPUT_SLOTS
                .iter()
                .zip([3, 3, 3, 4, 4])
                .any(|(&slot, rank)| {
                    dtypes[slot] != cache.input_dtype(slot)
                        || shapes[slot].len() != rank
                        || !(layouts[slot].strides.is_none()
                            || nxrt_ir::as_static_shape(&shapes[slot])
                                .is_some_and(|s| layouts[slot].is_contiguous(&s)))
                })
        {
            return Err(unavailable(format!(
                "bind dense FP32 rank-3 Q/K/V and rank-4 {:?} past K/V",
                cache.dtype()
            )));
        }
        if (0..3).any(|slot| !shapes[slot][2].is_static()) {
            return Err(unavailable("declare concrete Q/K/V hidden widths"));
        }
        self.validate_known_dimensions(|input, axis| shapes[INPUT_SLOTS[input]][axis].as_static())?;
        if let Some(concrete) = INPUT_SLOTS
            .iter()
            .map(|&slot| nxrt_ir::as_static_shape(&shapes[slot]))
            .collect::<Option<Vec<_>>>()
        {
            self.geometry([
                &concrete[0],
                &concrete[1],
                &concrete[2],
                &concrete[3],
                &concrete[4],
            ])?;
        }
        Ok(())
    }

    pub(crate) fn supports_known_outputs(
        &self,
        inputs: &[Shape; 6],
        outputs: [&[Dim]; 3],
    ) -> Result<()> {
        let [q, k, v, _, past_key, past_value] = inputs;
        let batch = [q, k, v, past_key, past_value]
            .into_iter()
            .find_map(|s| s[0].as_static());
        let seq = [q, k, v].into_iter().find_map(|s| s[1].as_static());
        let key_width = k[2].as_static().map(|width| width / self.kv_heads);
        let value_width = v[2].as_static().map(|width| width / self.kv_heads);
        let value_hidden = value_width
            .map(|width| {
                width.checked_mul(self.q_heads).ok_or_else(|| {
                    unavailable("value width times query heads exceeds the output extent limit")
                })
            })
            .transpose()?;
        let present = match (past_key[2].as_static().or(past_value[2].as_static()), seq) {
            (Some(past), Some(seq)) => Some(past.checked_add(seq).ok_or_else(|| {
                unavailable("past plus current sequence exceeds the cache extent limit")
            })?),
            _ => None,
        };
        let key = [batch, Some(self.kv_heads), present, key_width];
        let value = [batch, Some(self.kv_heads), present, value_width];
        let y = [batch, seq, value_hidden];
        for (shape, known) in
            outputs
                .into_iter()
                .zip([y.as_slice(), key.as_slice(), value.as_slice()])
        {
            if shape.len() != known.len()
                || shape.iter().zip(known).any(|(actual, known)| {
                    actual
                        .as_static()
                        .zip(*known)
                        .is_some_and(|(actual, known)| actual != known)
                })
            {
                return Err(unavailable(format!(
                    "declared output {shape:?} contradicts known Attention dimensions {known:?}"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn supports_flash_mask(
        &self,
        shapes: &[Shape; 6],
        binding: MaskBinding,
    ) -> Result<()> {
        let [q, k, v, mask, pk, pv] = shapes;
        if q[2].as_static().and_then(|n| n.checked_div(self.q_heads)) != Some(64)
            || [k, v]
                .iter()
                .any(|x| x[2].as_static().and_then(|n| n.checked_div(self.kv_heads)) != Some(64))
            || [pk, pv]
                .iter()
                .any(|x| x[3].as_static().is_some_and(|n| n != 64))
            || match binding {
                MaskBinding::Raw => mask.len() != 2,
                MaskBinding::Converted => {
                    !matches!(mask.as_slice(), [_, Dim::Static(1), Dim::Static(1), _])
                }
            }
        {
            return Err(unavailable(
                "masked Flash requires 64-element heads and a dense mask matching the admitted raw or converted layout",
            ));
        }
        Self::check_mask_extents(
            q[0].as_static(),
            q[1].as_static(),
            pk[2].as_static(),
            mask[0].as_static(),
            mask[binding.last_axis()].as_static(),
        )
    }

    fn check_mask_extents(
        batch: Option<usize>,
        seq: Option<usize>,
        past: Option<usize>,
        mask_batch: Option<usize>,
        mask_total: Option<usize>,
    ) -> Result<()> {
        let total = past
            .zip(seq)
            .map(|(p, s)| {
                p.checked_add(s)
                    .ok_or_else(|| unavailable("mask length P+S exceeds addressable storage"))
            })
            .transpose()?;
        if batch.zip(mask_batch).is_some_and(|(b, m)| b != m)
            || total.zip(mask_total).is_some_and(|(t, m)| t != m)
        {
            return Err(unavailable(
                "bind the mask for the current batch and logical present length P+S",
            ));
        }
        Ok(())
    }

    fn flash_grid(&self, geometry: &Geometry) -> Result<(u32, u32, u32)> {
        if geometry.key_width != 64 || geometry.value_width != 64 {
            return Err(unavailable("masked Flash requires 64-element K/V heads"));
        }
        let overflow =
            || unavailable("masked Flash grid exceeds HIP launch limits; reduce batch or sequence");
        let copy_elements = geometry
            .key_elements
            .checked_add(geometry.value_elements)
            .ok_or_else(overflow)?;
        let rows_per_group = geometry
            .seq
            .checked_mul(self.q_heads / self.kv_heads)
            .ok_or_else(overflow)?;
        let groups = geometry.y[0]
            .checked_mul(self.kv_heads)
            .ok_or_else(overflow)?;
        let launch = |threads: u32, queries_per_block| {
            let copies = copy_elements.div_ceil(threads as usize);
            let flash = groups.checked_mul(rows_per_group.div_ceil(queries_per_block))?;
            let grid = u32::try_from(copies.checked_add(flash)?).ok()?;
            grid.checked_mul(threads)?;
            Some((grid, threads, u32::try_from(copies).ok()?))
        };
        if geometry.seq != 1 {
            return launch(256, 4).ok_or_else(overflow);
        }
        // Prefer four waves without rejecting a grid that still fits one wave.
        if geometry.past >= 255
            && let Some(grid) = launch(256, 1)
        {
            return Ok(grid);
        }
        launch(64, 1).ok_or_else(overflow)
    }

    fn validate_known_dimensions(
        &self,
        extent: impl Fn(usize, usize) -> Option<usize>,
    ) -> Result<()> {
        let equal = |name, values: &[Option<usize>]| {
            let mut known = values.iter().flatten();
            if known
                .next()
                .is_some_and(|first| known.any(|value| value != first))
            {
                Err(unavailable(format!(
                    "inconsistent {name} extents {values:?}; bind matching dimensions"
                )))
            } else {
                Ok(())
            }
        };
        let batches = std::array::from_fn::<_, 5, _>(|slot| extent(slot, 0));
        let sequence = std::array::from_fn::<_, 3, _>(|slot| extent(slot, 1));
        if batches.contains(&Some(0)) || sequence.contains(&Some(0)) {
            return Err(unavailable("batch and current sequence must be nonempty"));
        }
        equal("batch", &batches)?;
        equal("current sequence", &sequence)?;
        equal("past sequence", &[extent(3, 2), extent(4, 2)])?;
        for slot in [3, 4] {
            equal("KV head count", &[extent(slot, 1), Some(self.kv_heads)])?;
        }

        let head_width =
            |slot, heads| -> Result<_> {
                extent(slot, 2).map(|width| {
                if width == 0 || !width.is_multiple_of(heads) {
                    return Err(unavailable(format!(
                        "input {slot} needs a positive hidden width divisible by {heads} heads"
                    )));
                }
                Ok(width / heads)
            }).transpose()
            };
        let past_key_width = extent(3, 3);
        let past_value_width = extent(4, 3);
        if past_key_width == Some(0) || past_value_width == Some(0) {
            return Err(unavailable(format!(
                "past key and value head widths must be positive, got {past_key_width:?} and {past_value_width:?}"
            )));
        }
        equal(
            "key head width",
            &[
                head_width(0, self.q_heads)?,
                head_width(1, self.kv_heads)?,
                past_key_width,
            ],
        )?;
        equal(
            "value head width",
            &[head_width(2, self.kv_heads)?, past_value_width],
        )
    }

    fn geometry(&self, shapes: [&[usize]; 5]) -> Result<Geometry> {
        let [
            [b, s, _],
            [_, _, _],
            [_, _, _],
            [_, _, p, kd],
            [_, _, _, vd],
        ] = shapes
        else {
            return Err(unavailable("bind [B,S,H] Q/K/V and [B,Hkv,P,D] past K/V"));
        };
        self.validate_known_dimensions(|input, axis| Some(shapes[input][axis]))?;
        let overflow = || {
            unavailable(format!(
                "geometry {shapes:?} overflows HIP launch or tensor capacity; reduce sequence or batch"
            ))
        };
        let total = p.checked_add(*s).ok_or_else(overflow)?;
        let extent = |dims: &[usize]| {
            nxrt_ir::checked_expected_bytes(DataType::Float32, dims)
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .map(|bytes| bytes / size_of::<f32>())
                .ok_or_else(overflow)
        };
        let present_key = [*b, self.kv_heads, total, *kd];
        let present_value = [*b, self.kv_heads, total, *vd];
        let hidden = vd.checked_mul(self.q_heads).ok_or_else(overflow)?;
        let y = [*b, *s, hidden];
        let _ = extent(&y)?;
        for shape in shapes {
            extent(shape)?;
        }
        let key_elements = extent(&present_key)?;
        let value_elements = extent(&present_value)?;
        let copy_blocks = key_elements
            .checked_add(value_elements)
            .ok_or_else(overflow)?
            .div_ceil(THREADS as usize);
        let blocks = b
            .checked_mul(*s)
            .and_then(|n| n.checked_mul(self.q_heads))
            .and_then(|n| n.checked_mul(vd.div_ceil(THREADS as usize)))
            .and_then(|n| n.checked_add(copy_blocks))
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| n.checked_mul(THREADS).is_some())
            .ok_or_else(overflow)?;
        Ok(Geometry {
            seq: *s,
            past: *p,
            key_width: *kd,
            value_width: *vd,
            y,
            present_key,
            present_value,
            key_elements,
            value_elements,
            copy_blocks: copy_blocks as u32,
            blocks,
        })
    }
}

struct Geometry {
    seq: usize,
    past: usize,
    key_width: usize,
    value_width: usize,
    y: [usize; 3],
    present_key: [usize; 4],
    present_value: [usize; 4],
    key_elements: usize,
    value_elements: usize,
    copy_blocks: u32,
    blocks: u32,
}

impl Geometry {
    fn is_wave64_decode(&self) -> bool {
        self.seq == 1 && self.key_width == WAVE64_LANES && self.value_width == WAVE64_LANES
    }
}

#[cfg(target_os = "linux")]
pub(crate) struct Attention {
    pub(crate) spec: Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
    pub(crate) cache: Cache,
    pub(crate) wave64_decode: Option<Arc<HipKernel>>,
    pub(crate) masked_graph: Option<MaskedGraph>,
}

#[cfg(target_os = "linux")]
pub(crate) struct MaskedGraph {
    pub(crate) api: GraphApi,
    pub(crate) binding: MaskBinding,
    pub(crate) aggregate: bool,
    pub(crate) context_width: Option<usize>,
}

#[cfg(target_os = "linux")]
impl Attention {
    fn check_retained_context(&self, query: &[usize], g: &Geometry) -> Result<()> {
        if let Some(width) = self
            .masked_graph
            .as_ref()
            .and_then(|graph| graph.context_width)
            && (query != g.y || g.y[2] != width)
        {
            return Err(unavailable(format!(
                "retained context {:?} must preserve live query {query:?} and compiled width {width}",
                g.y
            )));
        }
        Ok(())
    }

    fn check_mask(
        &self,
        present: bool,
        dtype: DataType,
        shape: &[usize],
        g: &Geometry,
    ) -> Result<()> {
        if let Some(MaskedGraph { binding, .. }) = &self.masked_graph {
            let (batch, total) = (g.y[0], g.present_key[2]);
            let matches = match binding {
                MaskBinding::Raw => shape == [batch, total],
                MaskBinding::Converted => shape == [batch, 1, 1, total],
            };
            if !present || dtype != binding.dtype() || !matches {
                return Err(unavailable(
                    "masked Flash requires its admitted dense INT64 [B,P+S] or internal BOOL [B,1,1,P+S] mask at the current logical KV length",
                ));
            }
        } else if present {
            return Err(unavailable("mask must be omitted for unmasked Attention"));
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Kernel for Attention {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.cache == Cache::Float16
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if self.cache == Cache::Float32 {
            return Ok(None);
        }
        let [q, k, v, mask, pk, pv] = inputs else {
            return Err(unavailable(
                "bind six positional inputs with the mask omitted",
            ));
        };
        let source = [q, k, v, pk, pv];
        if INPUT_SLOTS.iter().zip(source).any(|(&slot, input)| {
            input.dtype != self.cache.input_dtype(slot)
                || (!input.present && (slot < 4 || !input.shape.contains(&0)))
        }) {
            return Err(unavailable("bind FP32 current Q/K/V and FP16 past K/V"));
        }
        let geometry = self.spec.geometry(source.map(|view| view.shape))?;
        self.check_retained_context(q.shape, &geometry)?;
        self.check_mask(mask.present, mask.dtype, mask.shape, &geometry)?;
        Ok(Some(vec![
            geometry.y.to_vec(),
            geometry.present_key.to_vec(),
            geometry.present_value.to_vec(),
        ]))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        self.masked_graph
            .as_ref()
            .filter(|graph| graph.aggregate)
            .map(|_| self as &dyn DeviceRecordingKernel)
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        if self.device_recording().is_some() {
            return Err(unavailable(
                "use the compiled strict Device recorder for aggregate masked Flash; direct execution is disabled",
            ));
        }
        self.execute_bound(inputs, outputs, None)
    }
}

#[cfg(target_os = "linux")]
impl DeviceRecordingKernel for Attention {
    fn begin_recording(&self, stream: std::num::NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        let Some(graph) = self.masked_graph.as_ref().filter(|graph| graph.aggregate) else {
            return Err(unavailable(
                "aggregate recording requires the configured masked Flash profile",
            ));
        };
        InvocationGraph::for_partition(&self.kernel, graph.api, stream)
    }

    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        if self.device_recording().is_none() {
            return Err(unavailable(
                "bind shared-mask Flash compiled for aggregate recording",
            ));
        }
        self.execute_bound(
            inputs,
            outputs,
            Some(InvocationGraph::from_recording(recording)?),
        )
    }
}

#[cfg(target_os = "linux")]
impl Attention {
    fn execute_bound(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        recording: Option<&mut InvocationGraph>,
    ) -> Result<()> {
        let ([q, k, v, mask, pk, pv], [y, k_out, v_out]) = (inputs, outputs) else {
            return Err(unavailable("bind six positional inputs and three outputs"));
        };
        let source = [q, k, v, pk, pv];
        let geometry = self.spec.geometry(source.map(|view| view.shape))?;
        self.check_retained_context(q.shape, &geometry)?;
        self.check_mask(!mask.is_absent(), mask.dtype, mask.shape, &geometry)?;
        let flash = self
            .masked_graph
            .as_ref()
            .map(|MaskedGraph { api, binding, .. }| {
                mask.validate()?;
                if mask.device != self.device
                    || !mask.is_contiguous()
                    || !mask
                        .data_ptr::<c_void>()
                        .addr()
                        .is_multiple_of(binding.dtype().byte_size())
                {
                    return Err(unavailable(
                        "bind a dense, aligned mask on the same AMD GPU as Q/K/V",
                    ));
                }
                Ok((api, *binding, self.spec.flash_grid(&geometry)?))
            })
            .transpose()?;
        let mask_ptr = mask.data_ptr::<c_void>();
        let mut destinations = [y, k_out, v_out];
        for ((out, expected), dtype) in destinations
            .iter()
            .zip([
                geometry.y.as_slice(),
                geometry.present_key.as_slice(),
                geometry.present_value.as_slice(),
            ])
            .zip([DataType::Float32, self.cache.dtype(), self.cache.dtype()])
        {
            out.validate()?;
            if out.dtype != dtype
                || out.device != self.device
                || out.is_absent()
                || !out.is_contiguous()
                || out.shape != expected
            {
                return Err(unavailable(format!(
                    "bind dense {dtype:?} output {expected:?} on {:?}; present logical length must equal past plus current length",
                    self.device
                )));
            }
        }
        for (&slot, view) in INPUT_SLOTS.iter().zip(source) {
            view.validate()?;
            if view.dtype != self.cache.input_dtype(slot)
                || view.device != self.device
                || !view.is_contiguous()
                || (view.is_absent() && view.numel() != 0)
            {
                return Err(unavailable(format!(
                    "bind dense {:?} input {slot} on {:?}",
                    self.cache.input_dtype(slot),
                    self.device
                )));
            }
        }
        let mut src = source.map(|v| v.data_ptr::<c_void>());
        let mut dst = destinations.each_mut().map(|v| v.data_ptr_mut::<c_void>());
        if self.cache == Cache::Float16
            && (source.iter().zip(src).any(|(view, ptr)| {
                view.numel() != 0 && !ptr.addr().is_multiple_of(view.dtype.byte_size())
            }) || destinations
                .iter()
                .zip(dst)
                .any(|(view, ptr)| !ptr.addr().is_multiple_of(view.dtype.byte_size())))
        {
            return Err(unavailable("bind element-aligned inputs and outputs"));
        }
        let out_sizes = destinations.map(|v| v.byte_size());
        for (index, out) in dst.iter().enumerate() {
            if source
                .iter()
                .zip(src)
                .any(|(v, ptr)| overlaps(ptr.addr(), v.byte_size(), out.addr(), out_sizes[index]))
                || dst[..index]
                    .iter()
                    .zip(out_sizes)
                    .any(|(ptr, bytes)| overlaps(ptr.addr(), bytes, out.addr(), out_sizes[index]))
                || (flash.is_some()
                    && overlaps(
                        mask_ptr.addr(),
                        mask.byte_size(),
                        out.addr(),
                        out_sizes[index],
                    ))
            {
                return Err(unavailable(
                    "bind disjoint outputs; this kernel does not update KV in place",
                ));
            }
        }
        let mut sizes = [
            geometry.seq as u64,
            geometry.past as u64,
            self.spec.q_heads as u64,
            self.spec.kv_heads as u64,
            geometry.key_width as u64,
            geometry.value_width as u64,
            geometry.key_elements as u64,
            geometry.value_elements as u64,
        ];
        let mut copy_blocks = flash.map_or(geometry.copy_blocks, |(_, _, (_, _, copies))| copies);
        let mut root_scale = self
            .spec
            .scale
            .unwrap_or_else(|| (geometry.key_width as f32).sqrt().recip())
            .sqrt();
        let [q, k, v, pk, pv] = src.each_mut().map(ptr_arg);
        let [y, present_key, present_value] = dst.each_mut().map(ptr_arg);
        let [
            seq,
            past,
            q_heads,
            kv_heads,
            key_width,
            value_width,
            key_elements,
            value_elements,
        ] = sizes.each_mut().map(ptr_arg);
        let mut args = [
            q,
            k,
            v,
            pk,
            pv,
            y,
            present_key,
            present_value,
            seq,
            past,
            q_heads,
            kv_heads,
            key_width,
            value_width,
            key_elements,
            value_elements,
            ptr_arg(&mut copy_blocks),
            ptr_arg(&mut root_scale),
        ];
        if let Some((api, binding, (blocks, threads, _))) = flash {
            if recording.is_some() && binding != MaskBinding::Converted {
                return Err(unavailable(
                    "aggregate masked Flash requires the ordered shared BOOL conversion, not invocation-private mask scratch",
                ));
            }
            // SAFETY: In strict Device execution the checked operands stay
            // bound through the fence, or are quarantined on unknown completion.
            return unsafe {
                match binding {
                    MaskBinding::Raw => self.kernel.launch_masked_graph(
                        api,
                        blocks,
                        threads,
                        args,
                        mask_ptr.cast(),
                        mask.numel(),
                    ),
                    MaskBinding::Converted => {
                        let mut converted = mask_ptr;
                        let mut bound = [std::ptr::null_mut(); 19];
                        bound[..18].copy_from_slice(&args);
                        bound[18] = ptr_arg(&mut converted);
                        if let Some(recording) = recording {
                            self.kernel.record_graph_node(
                                recording,
                                "shared-mask Flash",
                                blocks,
                                threads,
                                &mut bound,
                            )
                        } else {
                            self.kernel.launch_graph_node(
                                api,
                                "shared-mask Flash",
                                blocks,
                                threads,
                                &mut bound,
                            )
                        }
                    }
                }
            };
        }
        let kernel = if geometry.is_wave64_decode() {
            self.wave64_decode.as_ref().unwrap_or(&self.kernel)
        } else {
            &self.kernel
        };
        // SAFETY: Geometry proves each addressable extent, validates disjoint
        // destinations, and all views stay borrowed until HIP finishes.
        unsafe {
            kernel.launch_with_shared(
                geometry.blocks,
                THREADS,
                THREADS * size_of::<f32>() as u32,
                &mut args,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Dim, SymbolId, static_shape};

    #[test]
    fn masked_flash_keeps_copy_and_math_geometry_independent() -> Result<()> {
        let spec = Spec {
            q_heads: 14,
            kv_heads: 2,
            scale: None,
        };
        for (s, p, grid, block, copy) in [
            (512, 0, 2304, 256, 512),
            (1, 0, 18, 64, 4),
            (1, 254, 1034, 64, 1020),
            (1, 255, 270, 256, 256),
        ]
        .into_iter()
        .chain((512..=542).map(|p| (1, p, p as u32 + 15, 256, p as u32 + 1)))
        {
            let g = spec.geometry([
                &[1, s, 14 * 64],
                &[1, s, 2 * 64],
                &[1, s, 2 * 64],
                &[1, 2, p, 64],
                &[1, 2, p, 64],
            ])?;
            assert_eq!(spec.flash_grid(&g)?, (grid, block, copy));
        }
        Ok(())
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn masked_flash_keeps_representable_single_query_launches() -> Result<()> {
        let spec = Spec {
            q_heads: 14,
            kv_heads: 2,
            scale: None,
        };
        let geometry = |p, width| {
            spec.geometry([
                &[128, 1, 14 * width],
                &[128, 1, 2 * width],
                &[128, 1, 2 * width],
                &[128, 2, p, width],
                &[128, 2, p, width],
            ])
        };
        for (past, grid, block, copy) in [
            (131_056, 16_777_088, 256, 16_775_296),
            (131_057, 67_103_488, 64, 67_101_696),
            (131_059, 67_104_512, 64, 67_102_720),
        ] {
            assert_eq!(spec.flash_grid(&geometry(past, 64)?)?, (grid, block, copy));
        }
        // The general launch also rejects this larger shape. Exercise the
        // masked-grid limit independently using its logical copy extents.
        let present = [128, 2, 131_069, 64];
        let elements = present.iter().product();
        let too_large = Geometry {
            past: 131_068,
            present_key: present,
            present_value: present,
            key_elements: elements,
            value_elements: elements,
            ..geometry(131_059, 64)?
        };
        assert!(
            spec.flash_grid(&too_large)
                .unwrap_err()
                .to_string()
                .contains("exceeds HIP launch limits")
        );
        assert!(geometry(131_068, 64).is_err());
        assert!(
            spec.flash_grid(&geometry(131_059, 32)?)
                .unwrap_err()
                .to_string()
                .contains("64-element K/V heads")
        );
        Ok(())
    }

    #[test]
    fn wave64_decode_requires_single_query_and_full_key_and_value_heads() {
        let spec = Spec {
            q_heads: 6,
            kv_heads: 2,
            scale: None,
        };
        let geometry = |s, p, k, v| {
            spec.geometry([
                &[2, s, 6 * k],
                &[2, s, 2 * k],
                &[2, s, 2 * v],
                &[2, 2, p, k],
                &[2, 2, p, v],
            ])
            .unwrap()
        };
        for past in [0, 1, 516] {
            let g = geometry(1, past, 64, 64);
            assert!(g.is_wave64_decode());
            assert_eq!(g.past, past);
            assert_eq!(g.y, [2, 1, 384]);
            assert!(g.blocks > 0 && g.copy_blocks > 0);
            assert_eq!(g.present_key, [2, 2, past + 1, 64]);
            assert_eq!(g.present_value, g.present_key);
        }
        for (s, k, v) in [
            (2, 64, 64),
            (1, 63, 64),
            (1, 64, 63),
            (1, 65, 64),
            (1, 64, 65),
            (1, 128, 64),
        ] {
            assert!(!geometry(s, 516, k, v).is_wave64_decode(), "{s} {k} {v}");
        }
    }

    #[test]
    fn claim_checks_known_constraints_with_symbolic_past_and_sequence() {
        let spec = Spec {
            q_heads: 2,
            kv_heads: 1,
            scale: None,
        };
        let mut shapes = [
            static_shape([1, 1, 2]),
            static_shape([1, 2, 1]),
            static_shape([1, 2, 1]),
            vec![],
            vec![1.into(), 1.into(), Dim::Symbolic(SymbolId(0)), 1.into()],
            vec![1.into(), 1.into(), Dim::Symbolic(SymbolId(0)), 1.into()],
        ];
        let check = |shapes: &[Shape]| {
            spec.supports_inputs(
                shapes,
                &[DataType::Float32; 6],
                &std::array::from_fn::<_, 6, _>(|_| TensorLayout::contiguous()),
            )
        };
        assert!(
            check(&shapes)
                .unwrap_err()
                .to_string()
                .contains("current sequence")
        );
        for slot in [0, 1, 2] {
            shapes[slot][1] = Dim::Symbolic(SymbolId(1));
        }
        assert!(check(&shapes).is_ok());
        for (slot, axis, extent, diagnostic) in [
            (1, 0, 2, "batch"),
            (1, 2, 2, "key head width"),
            (4, 1, 2, "KV head count"),
            (5, 3, 2, "value head width"),
        ] {
            let mut bad = shapes.clone();
            bad[slot][axis] = extent.into();
            assert!(check(&bad).unwrap_err().to_string().contains(diagnostic));
        }
    }
}
