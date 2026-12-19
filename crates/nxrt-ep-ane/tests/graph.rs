#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
//! Run a static FP16 or specialized FP32 ONNX graph with no fallback or plugin ABI.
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
    let (mut g, weights) = nxrt_loader::load_model_with_weights(&path, &limits)?;
    // Retain mapped backing for external data, without copying parameter payloads.
    for (_, weight) in g.initializers_mut() {
        if let nxrt_ir::WeightRef::External { dtype, dims, .. } = weight {
            let mut t = nxrt_ir::TensorData::from_raw(*dtype, dims.clone(), vec![]);
            t.data = weights
                .retained_bytes(weight)
                .ok_or("unavailable external tensor data")?;
            *weight = nxrt_ir::WeightRef::Inline(t.into());
        }
    }
    // This probe may explicitly bind every optional initializer
    // to its model default. Production sessions retain override semantics.
    if std::env::var("NXRT_ANE_USE_DEFAULTS").as_deref() == Ok("1") {
        let overrides = g
            .overridable_initializer_inputs()
            .collect::<std::collections::HashSet<_>>();
        g.retain_inputs(|v| !overrides.contains(&v));
    }
    if let Ok(shape) = std::env::var("NXRT_ANE_INPUT_SHAPE") {
        let shapes = shape.split(';').collect::<Vec<_>>();
        if shapes.len() != g.inputs().len() {
            return Err("supply one semicolon-separated shape per graph input".into());
        }
        let mut overrides = vec![];
        for (&x, shape) in g.inputs().iter().zip(shapes) {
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
            overrides.extend(
                extents
                    .into_iter()
                    .enumerate()
                    .map(|(i, n)| (port.to_owned(), i, n)),
            );
        }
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
    if g.inputs().is_empty() {
        return Err("expected graph inputs".into());
    }
    let dtype = g
        .value(*g.outputs().first().ok_or("expected graph outputs")?)
        .dtype();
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
        let len = dims.iter().product::<usize>() * g.value(v).dtype().byte_size();
        (dims, strides, len)
    };
    let dir = std::path::PathBuf::from(std::env::var("NXRT_ANE_IO")?);
    let mut feeds = vec![];
    for (i, v) in g.inputs().iter().enumerate() {
        let (dims, strides, len) = layout(v);
        let path = if i == 0 {
            dir.join("input")
        } else {
            dir.join(format!("input{i}"))
        };
        let data = fs::read(path)?;
        assert!(
            !data.is_empty() && data.len().is_multiple_of(len),
            "expected complete {len}-byte records for input {i}"
        );
        feeds.push((dims, strides, len, data, g.value(*v).dtype()));
    }
    let layouts = g.outputs().iter().map(layout).collect::<Vec<_>>();
    let mut buffers = layouts
        .iter()
        .map(|(_, _, n)| vec![0u8; *n])
        .collect::<Vec<_>>();
    let mut files = (0..buffers.len())
        .map(|i| fs::File::create_new(dir.join(format!("output{i}"))))
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut times = Vec::new();
    let records = feeds[0].3.len() / feeds[0].2;
    if feeds
        .iter()
        .any(|(_, _, len, data, _)| data.len() / len != records)
    {
        return Err("input record counts must agree".into());
    }
    for i in 0..records.max(111) {
        let inputs = feeds
            .iter()
            .map(|(dims, strides, len, data, kind)| {
                let offset = (i % records) * len;
                TensorView::new(
                    DevicePtr(data[offset..].as_ptr().cast()),
                    *kind,
                    dims,
                    strides,
                    DeviceId::cpu(),
                )
            })
            .collect::<Vec<_>>();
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
        kernel.execute(&inputs, &mut outputs)?;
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
