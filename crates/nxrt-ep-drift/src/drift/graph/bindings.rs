//! Preserve logical slots while allocating only live physical input ports.
use super::*;
pub(super) struct Inputs {
    pub(super) values: HashMap<ValueId, Value>,
    pub(super) bindings: Vec<InputBinding>,
    pub(super) row_bindings: Vec<RowBinding>,
    pub(super) compact: HashMap<ValueId, Value>,
    pub(super) chunked: HashMap<ValueId, (Vec<Value>, Option<usize>)>,
}
pub(super) fn bind(
    plan: &plan::Layout<'_>,
    builder: &mut Builder,
    shifted_filters: &dyn Fn(usize) -> bool,
    chunk_limit: usize,
    row_compiler: Option<&RowIndexCompiler>,
) -> Result<Inputs> {
    let graph = plan.graph;
    let subgroup = plan.subgroup;
    let plan::Layout {
        aliased_inputs,
        tail_layouts,
        ordered_weight_layouts,
        recurrent_layouts,
        flat_cache_layouts,
        half_conv_casts,
        ..
    } = plan;
    let mut values = HashMap::new();
    // Preserve the caller's slot numbers while omitting values that cannot
    // reach an executable output after graph rewriting.
    let mut bindings = Vec::new();
    let mut chunked = HashMap::new();
    let mut compact = HashMap::new();
    let mut row_bindings = Vec::new();
    for (slot, &id) in graph.inputs().iter().enumerate() {
        if (graph.uses(id).is_empty() && !graph.outputs().contains(&id))
            || logical_shape(graph, id)?.contains(&0)
        {
            continue;
        }
        let packed_bytes = if graph.value(id).dtype() == DataType::Uint8 {
            let shape = logical_shape(graph, id)?;
            match shape.as_slice() {
                &[bytes] if bytes > chunk_limit => Some(bytes),
                _ => None,
            }
        } else {
            None
        };
        if let Some(bytes) = packed_bytes {
            let mut chunks = None;
            for consumer in graph.consumers(id) {
                let node = graph.node(consumer);
                if !crate::packed_codecs::is_dequantize_gather(
                    node,
                    graph.effective_opset(node).unwrap_or(0),
                ) || node.inputs()[0] != Some(id)
                    || node.inputs()[1] == Some(id)
                {
                    return Err(unsupported(
                        node,
                        "oversized packed input requires row gather consumers",
                    ));
                }
                let layout = crate::packed_codecs::packed_row_chunks(node, chunk_limit)?;
                if chunks.as_ref().is_some_and(|prior| prior != &layout) {
                    return Err(unsupported(
                        node,
                        "packed row consumers disagree on chunk boundaries",
                    ));
                }
                chunks = Some(layout);
            }
            let Some((_, chunks)) =
                chunks.filter(|(_, chunks)| chunks.iter().sum::<usize>() == bytes)
            else {
                return Err(invalid(format!(
                    "oversized packed input {id:?} has no matching row metadata"
                )));
            };
            if let Some((window, start_row)) = static_packed_gather_window(graph, id, chunk_limit) {
                let words = (window.len() / 4) as i32;
                let port = builder.input(Tensor::new([1, 1, 1, words], Scalar::I32)?)?;
                chunked.insert(id, (vec![port], Some(start_row)));
                bindings.push((slot, window));
                continue;
            }
            if let [consumer] = graph.consumers(id).as_slice() {
                let node = graph.node(*consumer);
                let metadata = nxrt_ir::dequantize_packed::Metadata::from_node(node)
                    .map_err(|error| unsupported(node, error))?;
                let (rows, elements) = nxrt_ir::dequantize_packed_gather::row_geometry(&metadata)
                    .map_err(|error| unsupported(node, error))?;
                let (block, size) = metadata.format().block();
                let plan = match RowBinding::plan(
                    graph,
                    slot,
                    node.inputs()[1].expect("validated gather indices"),
                    bindings.len(),
                    rows,
                    elements / block * size,
                    row_compiler,
                ) {
                    Ok(plan) => plan,
                    Err(error) => {
                        if graph_timer().is_some() {
                            eprintln!(
                                "drift-compact-row-binding-declined node={} reason={error}",
                                node.id().0,
                            );
                        }
                        None
                    }
                };
                if let Some(plan) = plan {
                    let data = builder.input(Tensor::new(
                        [1, 1, 1, (plan.data_bytes() / 4) as i32],
                        Scalar::I32,
                    )?)?;
                    let identities =
                        builder.input(Tensor::new([1, 1, 1, plan.count as i32], Scalar::I32)?)?;
                    bindings.extend([
                        (slot, 0..plan.data_bytes()),
                        (slot, 0..plan.identities_bytes()),
                    ]);
                    chunked.insert(id, (vec![data], None));
                    compact.insert(id, identities);
                    row_bindings.push(plan);
                    continue;
                }
            }
            let mut offset = 0;
            let mut ports = Vec::with_capacity(chunks.len());
            for bytes in chunks {
                ports
                    .push(builder.input(Tensor::new([1, 1, 1, (bytes / 4) as i32], Scalar::I32)?)?);
                bindings.push((slot, offset..offset + bytes));
                offset += bytes;
            }
            chunked.insert(id, (ports, None));
        } else {
            if aliased_inputs.contains(&id) {
                continue;
            }
            if let Some(&descriptor) = tail_layouts.inputs.get(&id) {
                bindings.push((slot, 0..descriptor.bytes));
                values.insert(id, builder.input(descriptor)?);
                continue;
            }
            if let Some(&descriptor) = ordered_weight_layouts.get(&id) {
                bindings.push((slot, 0..descriptor.bytes));
                let backing = builder.input(descriptor)?;
                let logical = builder.reshape(&backing, tensor(graph, id)?.shape())?;
                values.insert(id, logical);
                continue;
            }
            let mut descriptor = match recurrent_layouts
                .get(&id)
                .or_else(|| flat_cache_layouts.get(&id))
                .copied()
                .or_else(|| conv_matrix_port(graph, id))
                .or_else(|| {
                    if subgroup && builder.supports_shader() {
                        dense_filter_port(graph, id)
                            .or_else(|| transposed_weight_port(graph, id, &plan.skipped_views))
                    } else {
                        None
                    }
                }) {
                Some(descriptor) => descriptor,
                None => tensor(graph, id)?,
            };
            if graph.value(id).dtype() == DataType::Bool
                && builder.supports_shader()
                && cfg!(target_endian = "little")
                && let Ok(count) = i32::try_from(descriptor.bytes / 4)
                && count % 4 == 0
            {
                let packed = builder.input(Tensor::new([1, 1, 1, count / 4], Scalar::I32)?)?;
                bindings.push((slot, 0..count as usize));
                values.insert(id, unpack_predicates(builder, &packed, descriptor, count)?);
                continue;
            }
            if !half_conv_casts.is_empty()
                && shifted_filters(slot)
                && private_half_filter(graph, id)
                && let [1, 1, 1, words] = descriptor.shape()
                && let Some(padded) = words.checked_add(4)
            {
                descriptor = Tensor::new([1, 1, 1, padded], Scalar::I32)?;
                descriptor.half_prefix = true;
            }
            bindings.push((slot, 0..descriptor.bytes));
            let input = if private_matrix_rhs(graph, id) {
                builder.matrix_input(descriptor)?
            } else {
                builder.input(descriptor)?
            };
            values.insert(id, input);
        }
    }
    Ok(Inputs {
        values,
        bindings,
        row_bindings,
        compact,
        chunked,
    })
}

// Host BOOL is byte-addressed. Each invocation normalizes one complete
// little-endian word to four internal predicate lanes, shared by all uses.
fn unpack_predicates(
    builder: &mut Builder,
    packed: &Value,
    descriptor: Tensor,
    count: i32,
) -> Result<Value> {
    let grid = crate::region::builder::word_grid(count as usize);
    let [gx, gy, _] = grid;
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
    int i = ucl::GetGlobalId<0>() + {gx} *
        (ucl::GetGlobalId<1>() + {gy} * ucl::GetGlobalId<2>());
    if (i >= args.output.Slices()) return;
    uint bits = uint(args.src.Read(0, 0, i / 4)[i % 4]);
    int4 result = ucl::Init<int4>(0);
    for (int lane = 0; lane < 4; ++lane) {{
        result[lane] = ((bits >> (8 * lane)) & 255u) != 0u ? 1 : 0;
    }}
    args.output.Write(result, 0, 0, i);
}}
"#
    );
    // SAFETY: count is a multiple of four. Exactly count/4 source
    // words back the count/4 output slices, including the last group.
    let output = unsafe {
        builder.shader(
            &source,
            &[(c"src", packed)],
            &[(c"output", Tensor::new([1, 1, 1, count], Scalar::I32)?)],
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    builder.reshape(&output[0], descriptor.shape())
}
