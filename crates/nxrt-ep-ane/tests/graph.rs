#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
//! Run a single-input, static FP16 or batch-one FP32 ONNX graph with no fallback or plugin ABI.
use nxrt_ep_ane::AneExecutionProvider;
use nxrt_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider, TensorMut, TensorView};
use nxrt_ir::{DataType::Float32, DeviceId, compute_contiguous_strides};
use std::{fs, io::Write, time::Instant};

#[test]
#[ignore = "requires Apple Silicon and NXRT_ANE_MODEL and NXRT_ANE_IO directory with raw input"]
fn strict_graph() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var("NXRT_ANE_MODEL")?;
    let mut limits = nxrt_loader::OnnxLoadLimits::default();
    if let Ok(items) = std::env::var("NXRT_ANE_PROTO_ITEMS") {
        limits.proto_items = items.parse()?;
    }
    use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
    let mut g = nxrt_loader::load_model(&path, &limits)?;
    // A single-feed probe may explicitly bind every optional initializer
    // to its model default. Production sessions retain override semantics.
    if std::env::var("NXRT_ANE_USE_DEFAULTS").as_deref() == Ok("1") {
        let overrides = g
            .overridable_initializer_inputs()
            .collect::<std::collections::HashSet<_>>();
        g.retain_inputs(|v| !overrides.contains(&v));
    }
    if let Ok(shape) = std::env::var("NXRT_ANE_INPUT_SHAPE") {
        let &[x] = g.inputs() else {
            return Err("expected one runtime input for the shape override".into());
        };
        let extents = shape
            .split(',')
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let dims = g
            .value(x)
            .tensor_shape()
            .ok_or("expected known input rank")?;
        if dims.len() != extents.len() || extents.contains(&0) {
            return Err("supply one positive extent per input dimension".into());
        }
        let port = g.value(x).name.as_deref().ok_or("expected a named input")?;
        let overrides = extents
            .into_iter()
            .enumerate()
            .map(|(i, n)| (port.to_owned(), i, n))
            .collect::<Vec<_>>();
        nxrt_session::apply_dimension_overrides(&mut g, &overrides)?;
    }
    // This direct kernel probe bypasses session preparation. Use the same
    // runtime converter and fail visibly if a graph cannot upgrade.
    let target = onnx_std::OpsetDomain::Standard.latest();
    let report = onnx_std::VersionConverter::for_runtime().convert_graph(&mut g, target)?;
    if !report.is_success() {
        return Err(format!(
            "cannot upgrade {path} to opset {target}. {}",
            report.diagnostics()
        )
        .into());
    }
    nxrt_optimizer::ConstantFolding.run(&mut g, &PassContext::new())?;
    // Folding shape expressions can make previously unresolved data shapes concrete.
    let imports = g.opset_imports().clone();
    nxrt_shape_inference::InferenceRegistry::default_registry().infer_graph(
        &mut g,
        &imports,
        nxrt_shape_inference::MergePolicy::Permissive,
    )?;
    nxrt_optimizer::ConstantFolding.run(&mut g, &PassContext::new())?;
    nxrt_optimizer::StandardOpFusion::new().run(&mut g, &PassContext::new())?;
    nxrt_optimizer::DeadNodeElimination.run(&mut g, &PassContext::new())?;
    println!("standard opset {:?}", g.opset_import(""));
    let ep = AneExecutionProvider;
    let start = Instant::now();
    let &[id] = g.inputs() else {
        return Err("expected a single input".into());
    };
    let dtype = g.value(id).dtype();
    let kernel = if dtype == Float32 {
        ep.compile_fp32_with_fp16_compute(&g)?
    } else {
        ep.compile_claimed_partition(&g)?
            .ok_or("ANE declined whole graph")?
    };
    println!("{} nodes, compile {:?}", g.num_nodes(), start.elapsed());
    if dtype != Float32 {
        assert!(ep.admits_whole_partition(&g));
    }
    let layout = |&v| {
        let dims = g
            .value(v)
            .tensor_shape()
            .unwrap()
            .iter()
            .map(|d| d.as_static().unwrap_or(1))
            .collect::<Vec<_>>();
        let strides = compute_contiguous_strides(&dims).unwrap();
        let len = dims.iter().product::<usize>() * dtype.byte_size();
        (dims, strides, len)
    };
    let (dims, strides, len) = layout(&id);
    let dir = std::path::PathBuf::from(std::env::var("NXRT_ANE_IO")?);
    let data = fs::read(dir.join("input"))?;
    assert!(
        !data.is_empty() && data.len().is_multiple_of(len),
        "expected complete {len}-byte input records"
    );
    let layouts = g.outputs().iter().map(layout).collect::<Vec<_>>();
    let mut buffers = layouts
        .iter()
        .map(|(_, _, n)| vec![0u8; *n])
        .collect::<Vec<_>>();
    let mut files = (0..buffers.len())
        .map(|i| fs::File::create_new(dir.join(format!("output{i}"))))
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut times = Vec::new();
    let records = data.len() / len;
    for (i, record) in data
        .chunks_exact(len)
        .cycle()
        .take(records.max(111))
        .enumerate()
    {
        let input = TensorView::new(
            DevicePtr(record.as_ptr().cast()),
            dtype,
            &dims,
            &strides,
            DeviceId::cpu(),
        );
        let mut outputs = layouts
            .iter()
            .zip(&mut buffers)
            .map(|((d, s, _), buf)| {
                TensorMut::new(
                    DevicePtrMut(buf.as_mut_ptr().cast()),
                    dtype,
                    d,
                    s,
                    DeviceId::cpu(),
                )
            })
            .collect::<Vec<_>>();

        let start = Instant::now();
        kernel.execute(std::slice::from_ref(&input), &mut outputs)?;
        if (10..111).contains(&i) {
            times.push(start.elapsed());
        }
        if i < records {
            for (file, buf) in files.iter_mut().zip(&buffers) {
                file.write_all(buf)?;
            }
        }
    }
    times.sort();
    println!("whole partition p50 {:?} p95 {:?}", times[50], times[95]);
    Ok(())
}
