//! Per-reader projection of tensor KV storage onto ONNX Attention.
use super::*;
use nxrt_ir::state::{KvVisibility, kv_mask_axes};

pub(super) enum Extent<'a> {
    Full,
    Prefix(&'a Value),
    Circular {
        lengths: &'a Value,
        oldest: &'a Value,
        capacity: i64,
    },
}

impl OpBuilder<'_> {
    pub(super) fn kv_read(
        &mut self,
        query: &Value,
        key: &Value,
        value: &Value,
        options: KvAttentionOptions,
        mask: Option<&Value>,
        extent: Extent<'_>,
    ) -> Result<Value> {
        let target = self.kv_score_shape(query, key)?;
        let mut attrs = options.attributes().map_err(invalid)?;
        if let Some(mask) = mask
            && !self.type_info(mask)?.is_some_and(|ty| {
                matches!(ty.dtype, DataType::Bool | DataType::Float32)
                    && kv_mask_axes(&ty.shape, Dim::Static(1).into()).is_some_and(|axes| {
                        (ty.rank() == 0 || axes[3] == target[3])
                            && axes[..3]
                                .iter()
                                .zip(&target)
                                .all(|(dim, axis)| dim.as_const() == Some(1) || dim == axis)
                    })
            })
        {
            return Err(invalid(format!(
                "KV attention mask or bias {:?} must be a Boolean or FP32 scalar or have one to four axes right-aligned to [batch, query heads, queries, keys] {target:?} with exact key length and optional singleton batch/head/query axes. Use [B,1,1,K] for key padding",
                self.type_info(mask)?
            )));
        }

        let physical;
        let full;
        let (mask, lengths) = match extent {
            Extent::Full if options.visibility != KvVisibility::default() => {
                // Match the native KV projection and its structural proof.
                // Plain Attention with no in-op past aligns at query zero.
                let mut axis = |i| {
                    self.onnx(
                        "Shape",
                        &[key.into()],
                        &[("start", Attribute::Int(i)), ("end", Attribute::Int(i + 1))],
                    )
                };
                let keys = axis(2)?;
                let batch = axis(0)?;
                full = self.onnx("Expand", &[(&keys).into(), (&batch).into()], &[])?;
                (mask, Some(&full))
            }
            Extent::Full => (mask, None),
            Extent::Prefix(lengths) => (mask, Some(lengths)),
            Extent::Circular {
                oldest,
                lengths,
                capacity,
            } => {
                // A physical slot number has no temporal meaning. Apply the
                // interval exactly once, before the score kernel sees slots.
                physical =
                    self.ring_mask(query, mask, options.visibility, oldest, lengths, capacity)?;
                attrs.remove("is_causal");
                attrs.remove("left_window_size");
                attrs.remove("right_window_size");
                (Some(&physical), None)
            }
        };
        let attrs = attrs
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect::<Vec<_>>();
        let mut inputs = vec![
            query.into(),
            key.into(),
            value.into(),
            mask.map_or(Input::Missing, Input::Value),
        ];
        if let Some(lengths) = lengths {
            inputs.extend([Input::Missing, Input::Missing, lengths.into()]);
        }
        self.onnx("Attention", &inputs, &attrs)
    }

    fn ring_mask(
        &mut self,
        query: &Value,
        mask: Option<&Value>,
        rule: KvVisibility,
        oldest: &Value,
        lengths: &Value,
        capacity: i64,
    ) -> Result<Value> {
        // Cache only coordinate arithmetic. Old and new payload versions
        // can share a physical grid while retaining separate Attention reads.
        let mut key = b"ring.columns".to_vec();
        key.extend_from_slice(&capacity.to_le_bytes());
        let columns = self.memo_value(oldest, key, |op| {
            let slots = op.onnx(
                "Range",
                &[Input::I64(0), Input::I64(capacity), Input::I64(1)],
                &[],
            )?;
            let origin = op.onnx("Unsqueeze", &[oldest.into(), Input::Ints(&[1, 2, 3])], &[])?;
            // Safe for INT64_MAX origins. Only column indices rotate.
            let distance = op.sub(&slots, &origin)?;
            op.onnx("Mod", &[(&distance).into(), Input::I64(capacity)], &[])
        })?;
        let lengths = self.memo_value(lengths, b"ring.lengths".to_vec(), |op| {
            op.onnx("Unsqueeze", &[lengths.into(), Input::Ints(&[1, 2, 3])], &[])
        })?;
        let mut key = b"ring.visible".to_vec();
        key.extend_from_slice(&self.builder.check(&lengths)?.0.to_le_bytes());
        let mut visible = self.memo_value(&columns, key, |op| {
            op.onnx("Less", &[(&columns).into(), (&lengths).into()], &[])
        })?;
        let right = if rule.causal { Some(0) } else { rule.right };
        let left = rule.left.filter(|&n| n < capacity);
        if left.is_some() || right.is_some() {
            // Bottom-right alignment gives query i coordinate L - U + i.
            // Saturate arbitrary window bounds before adding or subtracting.
            let mut key = b"ring.cursor".to_vec();
            key.extend_from_slice(&self.builder.check(&lengths)?.0.to_le_bytes());
            let cursor = self.memo_value(query, key, |op| {
                let count = op.axis_extent(query, 2)?;
                let rows = op.onnx(
                    "Range",
                    &[Input::I64(0), (&count).into(), Input::I64(1)],
                    &[],
                )?;
                let rows = op.onnx("Unsqueeze", &[(&rows).into(), Input::Ints(&[1])], &[])?;
                let start = op.sub(&lengths, &count)?;
                op.add(&start, &rows)
            })?;
            // Keep all INT64 arithmetic on row or column vectors. Clipping
            // a negative lower bound to zero cannot exclude a real column.
            if let Some(left) = left {
                let base = self.memo_value(&cursor, b"ring.nonnegative".to_vec(), |op| {
                    op.onnx("Max", &[(&cursor).into(), Input::I64(0)], &[])
                })?;
                let lower = self.onnx("Sub", &[(&base).into(), Input::I64(left)], &[])?;
                let keep =
                    self.onnx("GreaterOrEqual", &[(&columns).into(), (&lower).into()], &[])?;
                visible = self.onnx("And", &[(&visible).into(), (&keep).into()], &[])?;
            }
            if let Some(right) = right {
                let upper = if right == 0 {
                    cursor
                } else {
                    let base = self.onnx(
                        "Min",
                        &[(&cursor).into(), Input::I64(i64::MAX - right)],
                        &[],
                    )?;
                    self.onnx("Add", &[(&base).into(), Input::I64(right)], &[])?
                };
                let keep = self.onnx("LessOrEqual", &[(&columns).into(), (&upper).into()], &[])?;
                visible = self.onnx("And", &[(&visible).into(), (&keep).into()], &[])?;
            }
        }

        let Some(mask) = mask else { return Ok(visible) };
        let mut key = b"ring.masked_visibility".to_vec();
        key.extend_from_slice(&self.builder.check(&columns)?.0.to_le_bytes());
        key.extend_from_slice(&self.builder.check(&visible)?.0.to_le_bytes());
        self.memo_value(mask, key, |op| {
            op.rotate_ring_operand(mask, &columns, &visible)
        })
    }

    fn rotate_ring_operand(
        &mut self,
        mask: &Value,
        columns: &Value,
        visible: &Value,
    ) -> Result<Value> {
        let ty = self
            .type_info(mask)?
            .ok_or_else(|| invalid("supply a typed ring mask"))?;
        let boolean = ty.dtype == DataType::Bool;
        let rank = ty.rank();
        let axes = kv_mask_axes(&ty.shape, Dim::Static(1).into())
            .ok_or_else(|| invalid("ring mask allows at most four axes"))?;
        // A mask shared by lanes needs only [B,C] gather indices even
        // when every head and query supplies a different score.
        let shared = axes[0].as_const() == Some(1);
        let per_key = axes[1..3].iter().all(|x| x.as_const() == Some(1));
        let physical = if rank == 0 {
            // No chronological key axis to permute. And/Where broadcasts
            // the scalar directly over the ring's existing visibility.
            mask.clone()
        } else if shared && per_key {
            let keys = if rank == 1 {
                mask.clone()
            } else {
                self.onnx(
                    "Squeeze",
                    &[mask.into(), Input::Ints(&[0, 1, 2][..rank - 1])],
                    &[],
                )?
            };
            self.onnx("Gather", &[(&keys).into(), columns.into()], &[])?
        } else if shared {
            // Gather on [H,U,L]. A rank-one mask took the per-key path.
            let scores = match rank {
                2 => self.onnx("Unsqueeze", &[mask.into(), Input::Ints(&[0])], &[])?,
                3 => mask.clone(),
                _ => self.onnx("Squeeze", &[mask.into(), Input::Ints(&[0])], &[])?,
            };
            let indices = self.onnx("Squeeze", &[columns.into(), Input::Ints(&[1, 2])], &[])?;
            let by_head = self.onnx(
                "Gather",
                &[(&scores).into(), (&indices).into()],
                &[("axis", Attribute::Int(2))],
            )?;
            self.transpose(&by_head, &[2, 0, 1, 3])?
        } else {
            let indices = if per_key {
                columns.clone()
            } else {
                let shape = self.shape(mask)?;
                self.onnx("Expand", &[columns.into(), (&shape).into()], &[])?
            };
            let mut key = b"ring.per_lane_mask".to_vec();
            key.extend_from_slice(&self.builder.check(&indices)?.0.to_le_bytes());
            self.memo_value(mask, key, |op| {
                op.onnx(
                    "GatherElements",
                    &[mask.into(), (&indices).into()],
                    &[("axis", Attribute::Int(3))],
                )
            })?
        };
        if boolean {
            self.onnx("And", &[visible.into(), (&physical).into()], &[])
        } else {
            self.onnx(
                "Where",
                &[
                    visible.into(),
                    (&physical).into(),
                    Input::F32(f32::NEG_INFINITY),
                ],
                &[],
            )
        }
    }
}
