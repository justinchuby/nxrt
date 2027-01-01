use super::*;

#[derive(Clone, Copy)]
pub(super) struct QuantizedExperts<'a> {
    pub(super) packed: &'a [u8],
    pub(super) scales: &'a [f32],
    pub(super) zero_points: Option<&'a [u8]>,
    pub(super) metadata: &'a QuantizedExpertMetadata,
}

pub(super) struct QuantizedExpertMetadata {
    pub(super) catalogs: Vec<WeightRegionCatalog>,
    pub(super) mapped_regions: Vec<ExternalMmapRegion>,
    pub(super) pageable: bool,
    pub(super) experts: usize,
    pub(super) out_features: usize,
    pub(super) in_features: usize,
    pub(super) packed_in: usize,
    pub(super) blocks: usize,
    pub(super) zero_point_bytes: usize,
    pub(super) dequantized_elements: usize,
    pub(super) bits: usize,
    pub(super) block_size: usize,
}

impl QuantizedExpertMetadata {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        name: &str,
        packed: &TensorView<'_>,
        scales: &TensorView<'_>,
        zero_points: Option<&TensorView<'_>>,
        experts: usize,
        out_features: usize,
        in_features: usize,
        bits: usize,
        block_size: usize,
        prefer_mmap: bool,
    ) -> Result<Self> {
        for (operand, view) in [
            ("experts_weights", Some(packed)),
            ("scales", Some(scales)),
            ("zero_points", zero_points),
        ] {
            if view.is_some_and(|view| !view.device.is_host_accessible()) {
                return Err(error(format!(
                    "{name}_{operand} must be host-accessible for CPU QMoE; move this tensor to the CPU before execution"
                )));
            }
        }
        let pack_size = 8 / bits;
        if !in_features.is_multiple_of(pack_size) {
            return Err(error(format!(
                "{name} input features {in_features} must be divisible by pack_size {pack_size}"
            )));
        }
        if !in_features.is_multiple_of(block_size) {
            return Err(error(format!(
                "{name} input features {in_features} must be divisible by block_size {block_size}"
            )));
        }
        let packed_in = in_features / pack_size;
        let expert_rows = checked_product(
            &[experts, out_features],
            &format!("{name} expert-row count"),
        )?;
        let packed_elements = checked_product(
            &[expert_rows, packed_in],
            &format!("{name} packed-weight element count"),
        )?;
        checked_byte_count(
            packed_elements,
            std::mem::size_of::<u8>(),
            &format!("{name} packed-weight byte count"),
        )?;
        require_exact_shape(
            &format!("{name}_experts_weights"),
            packed.shape,
            &[experts, out_features, packed_in],
        )?;
        let blocks = in_features / block_size;
        let scale_elements = checked_product(
            &[expert_rows, blocks],
            &format!("{name} scale element count"),
        )?;
        let scale_bytes = checked_byte_count(
            scale_elements,
            std::mem::size_of::<f32>(),
            &format!("{name} scale byte count"),
        )?;
        require_exact_shape(
            &format!("{name}_scales"),
            scales.shape,
            &[experts, out_features, blocks],
        )?;
        let zero_point_bytes = blocks
            .checked_add(pack_size - 1)
            .ok_or_else(|| error(format!("{name} zero-point row byte count overflow")))?
            / pack_size;
        let zero_point_elements = checked_product(
            &[expert_rows, zero_point_bytes],
            &format!("{name} zero-point element count"),
        )?;
        if let Some(points) = zero_points {
            checked_byte_count(
                zero_point_elements,
                std::mem::size_of::<u8>(),
                &format!("{name} zero-point byte count"),
            )?;
            require_exact_shape(
                &format!("{name}_zero_points"),
                points.shape,
                &[experts, out_features, zero_point_bytes],
            )?;
        }
        preflight_row_ranges(expert_rows, packed_in, &format!("{name} packed-weight"))?;
        preflight_row_ranges(expert_rows, blocks, &format!("{name} scale"))?;
        preflight_row_ranges(expert_rows, zero_point_bytes, &format!("{name} zero-point"))?;
        let dequantized_elements = checked_product(
            &[out_features, in_features],
            &format!("{name} per-expert dequantized element count"),
        )?;
        checked_byte_count(
            dequantized_elements,
            std::mem::size_of::<f32>(),
            &format!("{name} per-expert dequantized byte count"),
        )?;
        preflight_row_ranges(
            out_features,
            in_features,
            &format!("{name} dequantized output"),
        )?;
        let quantization = Some(ExpertQuantization {
            bits,
            block_size,
            blocks_per_row: blocks,
        });
        let catalog_for = |view: &TensorView, rows_per_expert, elements_per_row, tensor_len| {
            WeightRegionCatalog::for_mapped_tensor_view(
                view.dtype,
                view.shape,
                tensor_len,
                ExpertTensorLayout {
                    version: 1,
                    source_shape: vec![experts, rows_per_expert, elements_per_row],
                    experts,
                    rows_per_expert,
                    storage_elements_per_row: elements_per_row,
                    order: if view.is_contiguous() {
                        ExpertStorageOrder::ExpertMajor
                    } else {
                        ExpertStorageOrder::Interleaved
                    },
                    quantization,
                },
            )
        };
        let packed_catalog = catalog_for(packed, out_features, packed_in, packed_elements);
        let scale_catalog = catalog_for(scales, out_features, blocks, scale_bytes);
        let zero_point_catalog = zero_points
            .map(|points| catalog_for(points, out_features, zero_point_bytes, zero_point_elements));
        let mapped_region = |view: &TensorView| match view.backing {
            TensorBacking::ExternalMmap(region) => Some(region),
            TensorBacking::Opaque | TensorBacking::Sealed { .. } => None,
        };
        let pageable = prefer_mmap
            && packed_catalog.is_pageable()
            && scale_catalog.is_pageable()
            && zero_point_catalog
                .as_ref()
                .is_none_or(WeightRegionCatalog::is_pageable)
            && mapped_region(packed).is_some()
            && mapped_region(scales).is_some()
            && zero_points.is_none_or(|points| mapped_region(points).is_some());

        let mut catalogs = vec![packed_catalog, scale_catalog];
        catalogs.extend(zero_point_catalog);
        let mut mapped_regions = Vec::new();
        if pageable {
            mapped_regions.push(mapped_region(packed).expect("pageable packed mmap"));
            mapped_regions.push(mapped_region(scales).expect("pageable scale mmap"));
            if let Some(points) = zero_points {
                mapped_regions.push(mapped_region(points).expect("pageable zero-point mmap"));
            }
        }
        Ok(Self {
            catalogs,
            mapped_regions,
            pageable,
            experts,
            out_features,
            in_features,
            packed_in,
            blocks,
            zero_point_bytes,
            dequantized_elements,
            bits,
            block_size,
        })
    }

    pub(super) fn expanded_bytes(
        fc1: &QuantizedExpertMetadata,
        fc2: &QuantizedExpertMetadata,
        fc3: Option<&QuantizedExpertMetadata>,
    ) -> Result<usize> {
        let mut bytes = fc1.dequantized_bytes()?;
        bytes = bytes
            .checked_add(fc2.dequantized_bytes()?)
            .ok_or_else(|| error("selected expert expanded byte count overflow"))?;
        if let Some(weights) = fc3 {
            bytes = bytes
                .checked_add(weights.dequantized_bytes()?)
                .ok_or_else(|| error("selected expert expanded byte count overflow"))?;
        }
        if bytes > isize::MAX as usize {
            return Err(error(
                "selected expert expanded byte count exceeds isize::MAX",
            ));
        }
        Ok(bytes)
    }
    pub(super) fn dequantized_bytes(&self) -> Result<usize> {
        checked_byte_count(
            self.dequantized_elements,
            std::mem::size_of::<f32>(),
            "per-expert expanded byte count",
        )
    }
    pub(super) fn bind<'a>(
        &'a self,
        values: input_workspace::BankValues<'a>,
    ) -> QuantizedExperts<'a> {
        QuantizedExperts {
            packed: values.packed,
            scales: values.scales,
            zero_points: values.zero_points,
            metadata: self,
        }
    }
}

impl QuantizedExperts<'_> {
    pub(super) fn expert_source_bytes(&self, expert: usize) -> Result<usize> {
        self.metadata
            .catalogs
            .iter()
            .try_fold(0usize, |total, catalog| {
                let bytes = catalog
                    .region(expert)
                    .ok_or_else(|| error(format!("missing catalog range for expert {expert}")))?
                    .len;
                total
                    .checked_add(bytes)
                    .ok_or_else(|| error("per-expert source byte count overflow"))
            })
    }

    pub(super) fn dequantize_expert(&self, expert: usize) -> Result<Vec<f32>> {
        if expert >= self.metadata.experts {
            return Err(error(format!(
                "routed expert {expert} is out of range for {} experts",
                self.metadata.experts
            )));
        }
        let requested = self.metadata.dequantized_bytes()? as u64;
        let mut output = Vec::new();
        output
            .try_reserve_exact(self.metadata.dequantized_elements)
            .map_err(|failure| {
                EpError::Memory(nxrt_memory_api::MemoryError::AllocationFailed { tier: "host", requested, reason: format!("QMoE expert {expert} could not allocate its admitted f32 projection: {failure}; free Host memory or lower concurrent expert demand") })
            })?;
        output.resize(self.metadata.dequantized_elements, 0.0f32);
        self.dequantize_expert_into(expert, &mut output)?;
        Ok(output)
    }

    pub(super) fn validate_expert_output(&self, expert: usize, len: usize) -> Result<()> {
        if expert >= self.metadata.experts || len != self.metadata.dequantized_elements {
            return Err(error(format!(
                "expert {expert} refill length {len} does not match {} experts with {} decoded elements; use the resolved expert and complete projection buffer",
                self.metadata.experts, self.metadata.dequantized_elements
            )));
        }
        Ok(())
    }

    pub(super) fn dequantize_expert_into(&self, expert: usize, output: &mut [f32]) -> Result<()> {
        self.validate_expert_output(expert, output.len())?;
        // A complete expert span is checked once per projection, rather than
        // risking an indexing panic halfway through a corrupted source view.
        let check = |label, width: usize, len: usize| -> Result<()> {
            let end = expert
                .checked_add(1)
                .and_then(|count| count.checked_mul(self.metadata.out_features))
                .and_then(|rows| rows.checked_mul(width))
                .ok_or_else(|| {
                    error("expert source span overflow; use a valid projection geometry")
                })?;
            if end > len {
                return Err(error(format!(
                    "expert {expert} {label} span ends at {end}, beyond source length {len}; provide the complete resolved projection backing"
                )));
            }
            Ok(())
        };
        check("packed weights", self.metadata.packed_in, self.packed.len())?;
        check("scales", self.metadata.blocks, self.scales.len())?;
        if let Some(points) = self.zero_points {
            check("zero points", self.metadata.zero_point_bytes, points.len())?;
        }
        for row in 0..self.metadata.out_features {
            let output_range =
                checked_range(row, self.metadata.in_features, "dequantized output row")?;
            self.decode_expert_row(expert, row, &mut output[output_range])?;
        }
        Ok(())
    }

    pub(super) fn decode_expert_row(
        &self,
        expert: usize,
        row: usize,
        output: &mut [f32],
    ) -> Result<()> {
        if expert >= self.metadata.experts
            || row >= self.metadata.out_features
            || output.len() != self.metadata.in_features
        {
            return Err(error(format!(
                "expert {expert}, output row {row}, decoded length {} do not match [{},{},{}]; use an in-range expert/row and a complete input-feature buffer",
                output.len(),
                self.metadata.experts,
                self.metadata.out_features,
                self.metadata.in_features
            )));
        }
        let expert_row = expert
            .checked_mul(self.metadata.out_features)
            .and_then(|offset| offset.checked_add(row))
            .ok_or_else(|| error("expert-row offset overflow"))?;
        let packed_range = checked_range(
            expert_row,
            self.metadata.packed_in,
            "packed-weight expert row",
        )?;
        let scale_range = checked_range(expert_row, self.metadata.blocks, "scale expert row")?;
        let zero_point_range = checked_range(
            expert_row,
            self.metadata.zero_point_bytes,
            "zero-point expert row",
        )?;
        dequantize_nbits_row(
            &self.packed[packed_range],
            &self.scales[scale_range],
            self.zero_points
                .as_ref()
                .map(|points| &points[zero_point_range]),
            output,
            self.metadata.bits,
            self.metadata.block_size,
        );
        Ok(())
    }
}

pub(super) struct QuantizedExpertProjection<'a, 'b> {
    pub(super) source: &'a QuantizedExperts<'b>,
    pub(super) expert: usize,
}

impl ExpertProjection for QuantizedExpertProjection<'_, '_> {
    fn out_features(&self) -> usize {
        self.source.metadata.out_features
    }
    fn in_features(&self) -> usize {
        self.source.metadata.in_features
    }
}

impl QuantizedExpertProjection<'_, '_> {
    pub(super) fn apply_prepared(
        &self,
        input: &[f32],
        rows: usize,
        bias: Option<&[f32]>,
        output: &mut [f32],
        plan: DecodedProjectionPlan,
        scratch: &mut ProjectionScratch<'_>,
    ) -> Result<()> {
        (|| {
            let (columns, decoded) =
                plan.split_scratch(rows, self.in_features(), self.out_features(), scratch)?;
            plan.project::<1, _>(
                input,
                rows,
                self.in_features(),
                self.out_features(),
                bias,
                output,
                columns,
                decoded,
                || {
                    |row, output: &mut [f32]| {
                        self.source.decode_expert_row(self.expert, row, output)
                    }
                },
                |input, row, output, rows, k, _features| {
                    super::super::matmul::gemm_bt_serial(input, row, output, rows, k, 1)
                },
            )
        })()
        .map_err(|source| EpError::Backend {
            operation: "QMoE NBits expert projection",
            source: Box::new(source),
        })
    }

    #[cfg(test)]
    pub(super) fn apply_dynamic_reference(
        &self,
        input: &[f32],
        rows: usize,
        bias: Option<&[f32]>,
        output: &mut [f32],
    ) -> Result<()> {
        super::super::decoded_projection::linear_decoded_grouped_into::<1, _>(
            "QMoE NBits expert",
            input,
            rows,
            self.in_features(),
            self.out_features(),
            bias,
            output,
            || |row, output: &mut [f32]| self.source.decode_expert_row(self.expert, row, output),
            |input, row, output, rows, k, _features| {
                super::super::matmul::gemm_bt_serial(input, row, output, rows, k, 1)
            },
            super::super::decoded_projection::dispatch_decoded_columns,
        )
    }
}
