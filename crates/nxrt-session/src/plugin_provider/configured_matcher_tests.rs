use super::*;
use nxrt_ep_api::abi::{
    PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, PluginSessionOptions,
    StrictDevicePluginSpec,
};
use nxrt_ir::{
    Attribute, ModelFunctionKey,
    dequantize_packed::Format,
    gguf_functions::{self, PackedGetRows},
};
use std::path::Path;

fn provider(
    library: &Path,
    flash: Option<&str>,
    geometry: PluginDeviceGeometry,
) -> Result<PluginExecutionProvider, Box<dyn std::error::Error>> {
    let options = PluginSessionOptions::new(flash.into_iter().map(|mode| {
        (
            "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
            mode.into(),
        )
    }))?;
    // SAFETY: this test trusts only its stage-matched first-party image. The
    // matcher is a pure metadata query and no factory or HIP driver is loaded.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            library.to_path_buf(),
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            options,
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            geometry,
        )?
    };
    Ok(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?)
}

fn graph_with_rows(
    format: Format,
) -> Result<(Graph, NodeId, ModelFunctionKey), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import(gguf_functions::DOMAIN, 1);
    let spec = PackedGetRows {
        format,
        shape: vec![50_257, 768],
        batch_dims: 0,
        output_dtype: DataType::Float32,
    };
    let function = spec.function().ok_or("invalid test geometry")?;
    let key = ModelFunctionKey::from_function(&function);
    let table = graph.create_named_value(
        "table",
        DataType::Uint8,
        vec![(50_257 * (768 / format.block().0) * format.block().1).into()],
    );
    let ids = graph.create_named_value("ids", DataType::Int64, vec![1.into()]);
    let rows = graph.create_named_value("rows", DataType::Float32, vec![1.into(), 768.into()]);
    let mut node = Node::new(
        NodeId(0),
        &function.name,
        vec![Some(table), Some(ids)],
        vec![rows],
    );
    node.set_domain(&function.domain);
    node.overload = function.overload.clone();
    let node = graph.insert_node(node);
    graph.model_functions.insert(
        key.clone(),
        nxrt_loader::build_model_function(&function, Some(12), Arc::from([]))?,
    );
    Ok((graph, node, key))
}

fn check(
    provider: &PluginExecutionProvider,
    graph: &Graph,
    node: NodeId,
    key: &ModelFunctionKey,
    expectation: (bool, bool),
) {
    let local = &graph.model_functions[key];
    let (preserve_declaration, preserve_call) = expectation;
    assert_eq!(
        provider.retains_model_function(
            graph.node(node),
            1,
            &[DataType::Uint8, DataType::Int64],
            &local.declaration,
            false,
        ),
        preserve_declaration,
    );
    let matcher = provider
        .identity
        .function_matcher()
        .expect("AMD image matcher");
    let mut projected = graph.clone();
    attach_model_function_specializations(graph, graph, &mut projected, Some(&matcher));
    assert_eq!(
        projected
            .node(node)
            .verified_function_specialization()
            .map(std::num::NonZeroU8::get),
        preserve_call.then_some(gguf_functions::PACKED_GET_ROWS_TAG),
    );
    assert_eq!(
        verified_model_functions(graph, graph, node, Some(&matcher)),
        preserve_call
    );
}

#[test]
#[ignore = "requires stage-matched AMD plugin cdylib; pure pre-factory classification, no HIP"]
fn configured_amd_matcher_preserves_only_the_admitted_factory_calls()
-> Result<(), Box<dyn std::error::Error>> {
    let library = crate::plugin_interop::amdgpu::discover_amdgpu_plugin_library()?;
    let symbolic = PluginDeviceGeometry::Symbolic;
    let (q4, node, key) = graph_with_rows(Format::Q4K)?;
    let scoped = provider(&library, Some("aggregate"), symbolic)?;
    assert!(matches!(
        scoped.identity.function_matcher().unwrap().callback,
        ModelFunctionCallback::Configured
    ));
    check(&scoped, &q4, node, &key, (true, true));

    for (mode, geometry) in [
        (None, symbolic),
        (Some("1"), symbolic),
        (Some("aggregate"), PluginDeviceGeometry::Static),
        (Some("not-aggregate"), symbolic),
    ] {
        let off = provider(&library, mode, geometry)?;
        check(&off, &q4, node, &key, (false, false));
    }

    let mut wrong_body = q4;
    let body = &mut wrong_body.model_functions.get_mut(&key).unwrap().body;
    let gather = body
        .nodes()
        .values()
        .find(|node| node.op_type == "Gather")
        .unwrap()
        .id();
    body.node_mut(gather)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(1));
    check(&scoped, &wrong_body, node, &key, (true, false));

    for format in [Format::Q5_0, Format::Q8_0] {
        let (graph, node, key) = graph_with_rows(format)?;
        check(&scoped, &graph, node, &key, (true, true));
        check(
            &provider(&library, None, symbolic)?,
            &graph,
            node,
            &key,
            (true, true),
        );
        check(
            &provider(&library, Some("not-aggregate"), symbolic)?,
            &graph,
            node,
            &key,
            (false, false),
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires AMD_V1_MATCHER_TEST_LIBRARY with the ordinary v1 classifier only; no HIP"]
fn configured_amd_matcher_without_the_hook_preserves_only_legacy_calls()
-> Result<(), Box<dyn std::error::Error>> {
    let library = std::env::var_os("AMD_V1_MATCHER_TEST_LIBRARY")
        .ok_or("set AMD_V1_MATCHER_TEST_LIBRARY to the legacy stage-matched AMD cdylib")?;
    let old = provider(
        Path::new(&library),
        Some("aggregate"),
        PluginDeviceGeometry::Symbolic,
    )?;
    assert!(matches!(
        old.identity.function_matcher().unwrap().callback,
        ModelFunctionCallback::Image(_)
    ));
    for (format, preserve) in [
        (Format::Q4K, false),
        (Format::Q5_0, true),
        (Format::Q8_0, true),
    ] {
        let (graph, node, key) = graph_with_rows(format)?;
        check(&old, &graph, node, &key, (preserve, preserve));
    }
    Ok(())
}
