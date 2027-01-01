use super::*;
use nxrt_ir::packed_matmul::{
    PARALLEL_OP, ParallelMetadata, ProjectionStage, SliceSwish, parallel_metadata,
    parallel_successor,
};

pub(crate) fn matches(node: &Node, version: u64) -> bool {
    node.op_type == PARALLEL_OP && crate::registry::runtime_v1(node, version)
}

struct Geometry {
    depth: usize,
    banks: Vec<Matrix>,
    output_widths: Vec<usize>,
    stage: Option<ProjectionStage>,
    bytes: usize,
}

impl Geometry {
    fn from_metadata(metadata: ParallelMetadata) -> Result<Self> {
        let depth = metadata.depth;
        let output_widths = metadata.output_widths().collect();
        let mut banks = metadata
            .banks
            .iter()
            .copied()
            .map(|(width, dtype)| Matrix::new(width, depth, dtype))
            .collect::<Result<Vec<_>>>()?;
        if let Some(stage) = &metadata.stage {
            let middle = match stage {
                ProjectionStage::SwiGlu(stage) => banks[stage.gate].n,
                ProjectionStage::SliceSwish(stage) => stage.width,
            };
            banks.push(Matrix::new(stage.down_width(), middle, stage.down_dtype())?);
        }
        let combined = banks
            .iter()
            .try_fold(0usize, |bytes, bank| {
                bytes.checked_add(bank.n * bank.row_bytes)
            })
            .filter(|&bytes| bytes <= WEIGHT_TILE_BYTES)
            .ok_or_else(|| invalid("parallel banks must fit the shared 32 MiB tile"))?;
        let (block, _) = Format::Q8_0.block();
        let has_dense_bank = banks.iter().any(|bank| bank.weights != DataType::Uint8);
        if banks.iter().any(|bank| !bank.k.is_multiple_of(block))
            || has_dense_bank
                && banks
                    .iter()
                    .any(|bank| !(bank.row_bytes * bank.n).is_multiple_of(8))
        {
            return Err(invalid(
                "parallel banks need complete blocks and word-aligned dense vector inputs",
            ));
        }
        Ok(Self {
            depth,
            banks,
            output_widths,
            stage: metadata.stage,
            bytes: combined,
        })
    }

    fn append(
        &self,
        builder: &mut builder::Builder<'_>,
        activation: builder::Value,
        weights: builder::Value,
        rows: usize,
        weight_offset: usize,
        supports_subgroup: bool,
    ) -> Result<Vec<builder::Value>> {
        let (block, bytes) = Format::Q8_0.block();
        let blocks = self.depth / block;
        let partials = blocks.div_ceil(BLOCKS_PER_PARTIAL).min(MAX_PARTIALS);
        let subgroup = rows == 1 && partials > 1 && supports_subgroup;
        let banks = &self.banks[..self.banks.len() - usize::from(self.stage.is_some())];
        let parallel_columns: usize = banks.iter().map(|bank| bank.n).sum();
        let source =
            if weight_offset == 0 && banks.iter().all(|bank| bank.weights == DataType::Uint8) {
                shader(
                    parallel_columns,
                    blocks,
                    bytes,
                    banks[0].row_bytes,
                    partials,
                    subgroup,
                )
            } else {
                let mut offset = weight_offset;
                let mut start = 0;
                let mut source = String::new();
                for bank in banks {
                    let end = start + bank.n;
                    let column = format!("(column - {start})");
                    let dot = if bank.weights == DataType::Uint8 {
                        q8_bank(bytes, bank.row_bytes, offset, &column)
                    } else if bank.weights == DataType::Float32 {
                        float_bank(self.depth, offset, &column)
                    } else {
                        half_bank(bank.weights, self.depth, offset, &column)
                    };
                    source.push_str(&format!("if (column < {end}) {{ {dot} }} else "));
                    start = end;
                    offset += bank.n * bank.row_bytes;
                }
                source.push_str("{}");
                projection_shader(parallel_columns, blocks, partials, subgroup, &source)
            };
        let columns: usize = self.output_widths.iter().sum();
        let output = [1, 1, rows as i32, columns as i32];
        if let Some(stage) = &self.stage {
            let offsets: Vec<_> = banks
                .iter()
                .scan(0, |offset, bank| {
                    let start = *offset;
                    *offset += bank.n;
                    Some(start)
                })
                .collect();
            let down = &self.banks[banks.len()];
            let middle = down.k;
            let down_blocks = middle / block;
            let down_partials = down_blocks.div_ceil(BLOCKS_PER_PARTIAL).min(MAX_PARTIALS);
            let down_subgroup = rows == 1 && down_blocks >= 4 && supports_subgroup;
            let bank_offset = weight_offset + self.bytes - down.n * down.row_bytes;
            let dot = if down.weights == DataType::Uint8 {
                q8_bank(bytes, down.row_bytes, bank_offset, "column")
            } else {
                half_bank(down.weights, down.k, bank_offset, "column")
            };
            let down_shader = if down_subgroup && down_blocks <= 8 {
                short_subgroup_projection(down.n, down_blocks, &dot)
            } else {
                projection_shader(down.n, down_blocks, down_partials, down_subgroup, &dot)
            };
            let gate_shader = match stage {
                ProjectionStage::SwiGlu(stage) => {
                    swiglu_shader(middle, offsets[stage.gate], offsets[stage.up])
                }
                ProjectionStage::SliceSwish(stage) => slice_swish_shader(stage),
            };
            let join;
            let outputs = match stage {
                ProjectionStage::SliceSwish(stage)
                    if (2..=4).contains(&stage.mean_groups)
                        && down_subgroup
                        && down_blocks <= 8 =>
                {
                    let width = stage.down_width / stage.mean_groups;
                    join = subgroup_projection_mean(width, down_blocks, stage.mean_groups, &dot);
                    builder::ProjectionOutputs::SeparateWithSubgroupTail {
                        shape: [1, 1, rows as i32, width as i32],
                        shader: &join,
                    }
                }
                ProjectionStage::SliceSwish(stage) if stage.mean_groups > 1 => {
                    let width = stage.down_width / stage.mean_groups;
                    join = sigmoid_mean_shader(width, stage.mean_groups);
                    builder::ProjectionOutputs::SeparateWithTail {
                        shape: [1, 1, rows as i32, width as i32],
                        shader: &join,
                    }
                }
                ProjectionStage::SliceSwish(_) => builder::ProjectionOutputs::Separate,
                ProjectionStage::SwiGlu(_) if banks.len() == 2 => {
                    builder::ProjectionOutputs::DownOnly
                }
                ProjectionStage::SwiGlu(_) => {
                    join = join_projection_outputs(banks, &offsets, stage);
                    builder::ProjectionOutputs::Joined {
                        shape: output,
                        shader: &join,
                    }
                }
            };
            builder::append_packed_projection_chain(
                builder,
                activation,
                weights,
                (if subgroup { 0 } else { partials as i32 }, &source),
                builder::PackedProjectionStage {
                    bank_output: [1, 1, rows as i32, parallel_columns as i32],
                    gate_output: [1, 1, rows as i32, middle as i32],
                    down_output: [1, 1, rows as i32, down.n as i32],
                    gate_shader: &gate_shader,
                    down: (
                        if down_subgroup {
                            0
                        } else {
                            down_partials as i32
                        },
                        &down_shader,
                    ),
                    outputs,
                },
            )
        } else {
            Ok(vec![builder::append_projection(
                builder,
                activation,
                weights,
                output,
                if subgroup { 0 } else { partials as i32 },
                &source,
            )?])
        }
    }

    fn separate_outputs(&self) -> bool {
        matches!(self.stage, Some(ProjectionStage::SliceSwish(_)))
    }
}

struct Projections {
    first: Geometry,
    successor: Option<Geometry>,
    output_widths: Vec<usize>,
    bytes: usize,
}

impl Projections {
    fn parse(node: &Node) -> Result<Self> {
        let metadata = parallel_metadata(node).map_err(invalid)?;
        let successor = parallel_successor(node, &metadata)
            .map_err(invalid)?
            .map(Geometry::from_metadata)
            .transpose()?;
        let first = Geometry::from_metadata(metadata)?;
        let bytes = first.bytes + successor.as_ref().map_or(0, |stage| stage.bytes);
        if bytes > WEIGHT_TILE_BYTES || (successor.is_some() && !first.bytes.is_multiple_of(8)) {
            return Err(invalid(
                "composed parallel projections require aligned banks within the 32 MiB tile",
            ));
        }
        let output_widths = first
            .output_widths
            .iter()
            .copied()
            .chain(
                successor
                    .iter()
                    .flat_map(|stage| stage.output_widths.iter().copied()),
            )
            .collect();
        Ok(Self {
            first,
            successor,
            output_widths,
            bytes,
        })
    }

    fn banks(&self) -> impl Iterator<Item = &Matrix> {
        self.first
            .banks
            .iter()
            .chain(self.successor.iter().flat_map(|stage| &stage.banks))
    }

    fn bank_count(&self) -> usize {
        self.first.banks.len() + self.successor.as_ref().map_or(0, |stage| stage.banks.len())
    }

    fn compile(&self, backend: &Arc<Backend>, rows: usize) -> Result<CompiledTile> {
        let api = &backend.builder_api;
        let mut builder = builder::Builder::new(api)?;
        let activation = builder.float_input([1, 1, rows as i32, self.first.depth as i32])?;
        let weights = builder.word_input([1, 1, 1, self.bytes.div_ceil(4) as i32])?;
        let mut outputs = self.first.append(
            &mut builder,
            activation,
            weights,
            rows,
            0,
            api.supports_subgroup(),
        )?;
        if let Some(successor) = &self.successor {
            let mean = outputs[1];
            outputs.extend(successor.append(
                &mut builder,
                mean,
                weights,
                rows,
                self.first.bytes,
                api.supports_subgroup(),
            )?);
        }
        Ok(CompiledTile {
            dimensions: [rows, self.output_widths.iter().sum()],
            graph: DeviceGraph {
                handle: builder.finish(&outputs)?,
                backend: Arc::clone(backend),
            },
            resident_weights: None,
        })
    }

    fn direct_outputs(&self) -> usize {
        usize::from(self.first.separate_outputs()) * 2
    }
}

fn swiglu_shader(width: usize, gate_start: usize, up_start: usize) -> String {
    let lane_math = packed_shader::SWIGLU_LANE;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {width}) continue;
    int gate_index = {gate_start} + column;
    int up_index = {up_start} + column;
    float gate = args.projected.Read(row, 0, gate_index / 4)[gate_index % 4];
    float up = args.projected.Read(row, 0, up_index / 4)[up_index % 4];
    {lane_math}
  }}
  args.output.Write(result, row, 0, slice);
}}
"#
    )
}

pub(crate) fn slice_swish_shader(stage: &SliceSwish) -> String {
    let SliceSwish {
        start,
        width,
        divisor,
        ..
    } = *stage;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {width}) continue;
    int source = {start} + column;
    float value = args.projected.Read(row, 0, source / 4)[source % 4] / {divisor:e}f;
    float e = exp(-abs(value));
    float activated = value >= 0.0f ? value / (1.0f + e) : (value * e) / (1.0f + e);
    if (ucl::Reinterpret<float, uint>(value) == 0xff800000u) activated = 0.0f;
    result[lane] = activated;
  }}
  args.output.Write(result, row, 0, slice);
}}
"#
    )
}

pub(crate) fn sigmoid_mean_shader(width: usize, groups: usize) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {width}) continue;
    float sum = 0.0f;
    for (int group = 0; group < {groups}; ++group) {{
      int index = group * {width} + column;
      float value = args.down.Read(row, 0, index / 4)[index % 4];
      float e = exp(-abs(value));
      float gate = value >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
      float x = args.x.Read(row, 0, index / 4)[index % 4];
      sum += gate * x;
    }}
    result[lane] = sum / {groups}.0f;
  }}
  args.output.Write(result, row, 0, slice);
}}
"#
    )
}

fn join_projection_outputs(banks: &[Matrix], offsets: &[usize], stage: &ProjectionStage) -> String {
    let mut start = 0;
    let mut select = String::new();
    for (index, (bank, offset)) in banks.iter().zip(offsets).enumerate() {
        if !stage.retains_bank(index) {
            continue;
        }
        let end = start + bank.n;
        select.push_str(&format!(
                "if (column < {end}) {{ int source = {offset} + column - {start}; result[lane] = args.projected.Read(row, 0, source / 4)[source % 4]; }} else "
            ));
        start = end;
    }
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= args.output.Channels()) continue;
    {select} {{ int source = column - {start}; result[lane] = args.down.Read(row, 0, source / 4)[source % 4]; }}
  }}
  args.output.Write(result, row, 0, slice);
}}
"#
    )
}

pub(crate) fn accepts(node: &Node) -> bool {
    matches(node, 0) && Projections::parse(node).is_ok()
}

pub(crate) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let geometry = Projections::parse(node)?;
    if shapes.len() != geometry.bank_count() + 1
        || dtypes.len() != shapes.len()
        || dtypes[0] != DataType::Float32
        || shapes[0].last().and_then(|dim| dim.as_static()) != Some(geometry.first.depth)
        || geometry
            .banks()
            .zip(shapes[1..].iter().zip(&dtypes[1..]))
            .any(|(bank, (shape, &dtype))| {
                dtype != bank.weights || !bank.weight_shape_matches(shape, |dim| dim.as_static())
            })
    {
        return Err(invalid(
            "parallel projections require FP32 [...,K] and one weight bank per output",
        ));
    }
    Ok(())
}

pub(crate) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(ParallelPackedMatMul {
        geometry: Projections::parse(node)?,
        backend,
        compiled: Mutex::new([None, None, None]),
        immutable_weights: false,
    }))
}

struct ParallelPackedMatMul {
    geometry: Projections,
    backend: Arc<Backend>,
    compiled: Mutex<[Option<CompiledTile>; 3]>,
    immutable_weights: bool,
}

impl Kernel for ParallelPackedMatMul {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.immutable_weights = constants.len() == self.geometry.bank_count() + 1
            && constants[1..].iter().all(|&immutable| immutable);
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let geometry = &self.geometry;
        let Some((activation, banks)) = inputs.split_first() else {
            return Err(invalid("parallel projection is missing its activation"));
        };
        let Some((&depth, leading)) = activation.shape.split_last() else {
            return Err(invalid(
                "parallel projection activation requires a final K axis",
            ));
        };
        if depth != geometry.first.depth
            || banks.len() != geometry.bank_count()
            || outputs.len() != geometry.output_widths.len()
            || activation.dtype != DataType::Float32
            || inputs.iter().any(|input| {
                input.is_absent() || !input.is_contiguous() || !input.device.is_host_accessible()
            })
            || banks.iter().zip(geometry.banks()).any(|(input, bank)| {
                input.dtype != bank.weights
                    || !bank.weight_shape_matches(input.shape, |&dim| Some(dim))
            })
            || outputs
                .iter()
                .zip(&geometry.output_widths)
                .any(|(output, &width)| {
                    output.dtype != DataType::Float32
                        || output.is_absent()
                        || !output.is_contiguous()
                        || !output.device.is_host_accessible()
                        || output.shape.split_last() != Some((&width, leading))
                })
        {
            return Err(invalid(
                "parallel projection tensors do not match the compiled dense host geometry",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        for output in outputs.iter() {
            output.validate()?;
        }
        let rows = nxrt_ir::checked_numel(leading)
            .ok_or_else(|| invalid("parallel projection row count overflows"))?;
        if rows == 0 {
            return Ok(());
        }
        if activation.byte_size() > isize::MAX as usize
            || outputs
                .iter()
                .any(|out| out.byte_size() > isize::MAX as usize)
        {
            return Err(invalid(
                "parallel projection tensor exceeds the addressable host span",
            ));
        }
        // SAFETY: validated dense views cover the full bounded bank byte spans.
        let weights: Vec<_> = banks
            .iter()
            .map(|bank| unsafe {
                std::slice::from_raw_parts(bank.data_ptr::<u8>(), bank.byte_size())
            })
            .collect();
        let direct = geometry.direct_outputs();
        let joined_widths = &geometry.output_widths[direct..];
        let columns: usize = joined_widths.iter().sum();
        let mut joined_output = vec![0.0f32; rows.min(ROW_TILE) * columns];
        let mut staged_bank = None;
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| invalid("parallel projection cache is poisoned"))?;
        for row in (0..rows).step_by(ROW_TILE) {
            let count = ROW_TILE.min(rows - row);
            // SAFETY: the validated dense activation spans the selected row tile.
            let activation = WordInput::new(unsafe {
                std::slice::from_raw_parts(
                    activation.data_ptr::<u8>().add(row * depth * 4),
                    count * depth * 4,
                )
            });
            // The final prefill row can reuse the immutable decode bank.
            let slots = if count == 1
                && self.immutable_weights
                && self.backend.builder_api.supports_retained_fill()
            {
                std::slice::from_mut(&mut compiled[2])
            } else {
                &mut compiled[..2]
            };
            let tile = cached_tile(
                slots,
                |tile| tile.dimensions[0] == count,
                || geometry.compile(&self.backend, count),
            )?;
            let mut run = |destinations: &[*mut c_void]| -> Result<()> {
                let graph = &tile.graph;
                let mut error = [0; 1024];
                let mut sources = [activation.as_ptr().cast(), std::ptr::null()];
                if graph.backend.supports_filled_run() {
                    let status = with_weight_fill(
                        &weights,
                        self.immutable_weights
                            && graph.backend.builder_api.supports_retained_fill(),
                        &mut tile.resident_weights,
                        |context| {
                            // SAFETY: the callback and all bindings live through the synchronous run.
                            unsafe {
                                graph.handle.run_filled(
                                    &sources,
                                    destinations,
                                    1,
                                    Some(fill_weights),
                                    context,
                                    &mut error,
                                )
                            }
                        },
                    );
                    match status {
                        0 => return Ok(()),
                        2 => {}
                        _ => {
                            return Err(diagnostic("execute parallel projection", &error));
                        }
                    }
                }
                let bank = staged_bank.get_or_insert_with(|| {
                    let len: usize = weights.iter().map(|bank| bank.len()).sum();
                    let mut words = vec![0u32; len.div_ceil(4)];
                    // SAFETY: the initialized vector spans the full bank and final word padding.
                    let output = unsafe {
                        std::slice::from_raw_parts_mut(
                            words.as_mut_ptr().cast::<u8>(),
                            words.len() * 4,
                        )
                    };
                    copy_banks(&weights, output);
                    words
                });
                sources[1] = bank.as_ptr().cast();
                // SAFETY: input and output pointers match the compiled ports and remain live.
                let status = unsafe { graph.handle.run(&sources, destinations, &mut error) };
                if status == 0 {
                    Ok(())
                } else {
                    Err(diagnostic("execute parallel projection", &error))
                }
            };
            let (direct_outputs, staged_outputs) = outputs.split_at_mut(direct);
            if let [first, down] = direct_outputs {
                let first_width = geometry.output_widths[0];
                let down_width = geometry.output_widths[1];
                // SAFETY: validation proved the contiguous, disjoint output
                // views include these complete row spans. The synchronous
                // backend does not retain either pointer.
                unsafe {
                    with_word_output(
                        first.data_ptr_mut::<u8>().add(row * first_width * 4),
                        count * first_width * 4,
                        |first| {
                            with_word_output(
                                down.data_ptr_mut::<u8>().add(row * down_width * 4),
                                count * down_width * 4,
                                |down| {
                                    if joined_output.is_empty() {
                                        run(&[first.cast(), down.cast()])
                                    } else {
                                        run(&[
                                            first.cast(),
                                            down.cast(),
                                            joined_output.as_mut_ptr().cast(),
                                        ])
                                    }
                                },
                            )
                        },
                    )?;
                }
            } else {
                run(&[joined_output.as_mut_ptr().cast()])?;
            }
            if columns == 0 {
                continue;
            }
            for (local_row, joined) in joined_output[..count * columns]
                .chunks_exact(columns)
                .enumerate()
            {
                let mut offset = 0;
                for (output, &width) in staged_outputs.iter_mut().zip(joined_widths) {
                    let source = &joined[offset..offset + width];
                    let start = (row + local_row) * width * 4;
                    // SAFETY: the staging row is disjoint from every validated dense output.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            source.as_ptr().cast::<u8>(),
                            output.data_ptr_mut::<u8>().add(start),
                            width * 4,
                        );
                    }
                    offset += width;
                }
            }
        }
        EXECUTIONS.fetch_add(outputs.len(), Ordering::Relaxed);
        Ok(())
    }
}
