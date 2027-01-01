use super::*;

#[test]
fn automatic_parameter_factors_refuse_foreign_owner_and_public_shadowing_and_skip_disabled() {
    use nxrt_metadata::AdapterSourceParameterStorage;
    let native = automatic_parameter_decoder("in_out", DataType::Float32, [2., 7., 13., 17.], None);
    let other = automatic_parameter_decoder("in_out", DataType::Float32, [2., 7., 13., 17.], None);
    let target = native
        .resolve_parameter_target(
            "opaque.saved.matrix",
            &AdapterSourceParameterStorage::InOut,
            2,
            2,
        )
        .unwrap();
    let a = [3., 4.];
    let b = [5., 11.];
    let error = other
        .bind_parameter_factors(&[(
            target.clone(),
            vec![NativeLowRankFactors {
                rank: 1,
                a: &a,
                b: &b,
                scale: 1.,
            }],
        )])
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("another Native decoder owner"));
    assert!(
        native
            .bind_parameter_factors(&[(
                target,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &a,
                    b: &b,
                    scale: 0.
                }]
            )])
            .unwrap()
            .is_none()
    );
    let private = native.parameter_inputs[0].active();
    let values = NativeRequestInputValues::new(vec![(
        private.to_owned(),
        Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap(),
    )]);
    let error = native.bind_request_inputs(&values).err().unwrap();
    assert!(
        error.to_string().contains("private parameter-overlay port"),
        "{error:#}"
    );
    let error = native
        .resolve_parameter_target(
            "opaque.saved.matrix",
            &AdapterSourceParameterStorage::MetadataProperty {
                metadata_property: "missing.axes".into(),
            },
            2,
            2,
        )
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("explicit out_in/in_out"),
        "{error:#}"
    );
}

#[test]
fn automatic_parameter_factor_backing_is_admitted_and_refunded_before_retry() {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{
        AllocationRegistry, HolderId, LeaseLedger, MemoryAuthority, MemoryLedger,
    };
    use nxrt_metadata::AdapterSourceParameterStorage;
    let governor = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024 * 1024,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let memory = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
    let resources = CpuMemoryResources::default()
        .with_buffer_memory(memory.clone())
        .unwrap();
    let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let native = automatic_parameter_decoder(
        "in_out",
        DataType::Float32,
        [2., 7., 13., 17.],
        Some(provider),
    );
    let target = native
        .resolve_parameter_target(
            "opaque.saved.matrix",
            &AdapterSourceParameterStorage::InOut,
            2,
            2,
        )
        .unwrap();
    let a = [3., 4.];
    let b = [5., 11.];
    let before = governor.used(Tier::Host);
    let process_before = manager.process_used(Tier::Host);
    let pressure = governor
        .reserve(
            Tier::Host,
            governor.available(Tier::Host),
            MemoryRole::Activation,
            HolderId::new(989),
        )
        .unwrap();
    let pressured = governor.used(Tier::Host);
    let error = native
        .bind_parameter_factors(&[(
            target.clone(),
            vec![NativeLowRankFactors {
                rank: 1,
                a: &a,
                b: &b,
                scale: 1.,
            }],
        )])
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("admit/pack Native low-rank U"),
        "{error:#}"
    );
    assert_eq!(governor.used(Tier::Host), pressured);
    assert_eq!(native.current_len(), 0);
    drop(pressure);
    assert_eq!(governor.used(Tier::Host), before);
    let error = native
        .bind_parameter_factors(&[(
            target.clone(),
            vec![NativeLowRankFactors {
                rank: 1,
                a: &a,
                b: &b,
                scale: f64::from(f32::MAX),
            }],
        )])
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("exceeds finite F32"),
        "{error:#}"
    );
    assert_eq!(
        governor.used(Tier::Host),
        before,
        "partial packing must release actual U/V backing and funding"
    );
    assert_eq!(manager.process_used(Tier::Host), process_before);
    assert_eq!(
        memory.retained_bytes(),
        0,
        "failed packing never publishes U/V candidates"
    );
    let binding = native
        .bind_parameter_factors(&[(
            target,
            vec![NativeLowRankFactors {
                rank: 1,
                a: &a,
                b: &b,
                scale: -1.,
            }],
        )])
        .unwrap()
        .unwrap();
    assert!(governor.used(Tier::Host) > before);
    drop(binding);
    assert_eq!(governor.used(Tier::Host), before + 17);
    assert_eq!(manager.process_used(Tier::Host), process_before + 17);
    assert_eq!(
        memory.retained_bytes(),
        17,
        "successful U/V/active owners alone are reusable"
    );
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), 17);
    assert_eq!(governor.used(Tier::Host), before);
    assert_eq!(manager.process_used(Tier::Host), process_before);
}

#[test]
fn automatic_parameter_half_base_preserves_small_f32_adapter_factors() {
    use nxrt_metadata::AdapterSourceParameterStorage;
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut native = automatic_parameter_decoder("in_out", dtype, [0.; 4], None);
        let target = native
            .resolve_parameter_target(
                "opaque.saved.matrix",
                &AdapterSourceParameterStorage::InOut,
                2,
                2,
            )
            .unwrap();
        assert_eq!(native.parameter_inputs[0].factor_dtype(), DataType::Float32);
        let media = native.bind_request_inputs(&static_scalar(1.)).unwrap();
        let mut scope = native.enter_request_bindings(media).unwrap();
        let a = [1e-8f32, 1e-8];
        let b = [1e4f32, -1e4];
        let factors = scope
            .bind_parameter_factors(&[(
                target,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &a,
                    b: &b,
                    scale: 1.,
                }],
            )])
            .unwrap()
            .unwrap();
        assert!(
            factors
                .inputs
                .iter()
                .filter(|(name, _)| name != scope.parameter_inputs[0].active())
                .all(|(_, tensor)| tensor.dtype == DataType::Float32)
        );
        let checkpoint = scope.push_parameter_bindings(factors).unwrap();
        scope.prepare_request_conditioning().unwrap();
        let output = scope.decode(&[3], 0).unwrap();
        let row = output.last().unwrap();
        // A would underflow to zero if it were narrowed to an F16 base before
        // the two factor products. The unmerged F32 contribution must survive.
        assert!(row[0] > 0.0005 && row[1] < -0.0005, "{dtype:?}: {row:?}");
        for (&actual, expected) in row.iter().zip([0.0012f32, -0.0012]) {
            assert!((actual - expected).abs() < 0.00001, "{dtype:?}: {row:?}");
        }
        scope.pop_parameter_bindings(checkpoint);
    }
}

#[test]
fn automatic_parameter_catalogue_resolves_saved_peft_provenance_and_refuses_changed_header_before_retry()
-> anyhow::Result<()> {
    use crate::pipeline::{
        AdapterActivation, AdapterSelection, NativeAdapterPlan, NativeAdapterRuntime,
    };
    use nxrt_memory_governor::{LeaseLedger, MemoryAuthority, MemoryLedger};
    use serde_json::json;
    let root = tempfile::tempdir()?;
    let header = serde_json::to_vec(&json!({
        "base_model.model.模块.投影.lora_A.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]},
        "base_model.model.模块.投影.lora_B.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[8,16]}
    }))?;
    let container = |header: &[u8]| {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        for v in [3f32, 4., 5., 11.] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    };
    let original = container(&header);
    std::fs::write(root.path().join("adapter.safetensors"), &original)?;
    std::fs::write(
        root.path().join("adapter_config.json"),
        serde_json::to_vec(
            &json!({"peft_type":"LORA","r":1,"lora_alpha":1.0,"target_modules":["投影"]}),
        )?,
    )?;
    let service = Arc::new(serde_json::from_value(json!({
        "targets":{"kind":"discover","component":"model","source_identity":{"kind":"original_parameter_names","metadata_property":"export.original.parameter"},"source_storage":{"kind":"metadata_property","metadata_property":"explicit.source.axes"}},
        "selection":{"kind":"request","max_adapters":2},"application_capability":"onnx-genai.adapters@1",
        "artifacts":{"saved":{"index":0,"identity":"saved","version":"1","rank":1,"alpha":1.0,"dtype":"float32","weights":[{"location":"adapter.safetensors","config_location":"adapter_config.json","loader_capability":"onnx-genai.adapters.hf-peft@1","scale_encoding":"alpha_over_rank","format":"hf_peft"}]}}
    }))?);
    let authority = std::rc::Rc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        nxrt_memory_api::DeviceKey::HOST,
        0,
        1024 * 1024,
        0,
    )));
    let plan = NativeAdapterPlan::inspect(root.path(), service, authority.as_ref(), None)?;
    assert_eq!(plan.sources().len(), 1);
    assert!(
        matches!(&plan.sources()[0], nxrt_ir::parameter_overlay::ParameterSource::OriginalName { name, .. } if name == "模块.投影.weight")
    );
    let mut native =
        automatic_parameter_decoder("in_out", DataType::Float32, [2., 7., 13., 17.], None);
    let catalogue = plan.resolve(&native, authority.as_ref())?;
    let monitor = std::rc::Rc::clone(&authority);
    let mut runtime = NativeAdapterRuntime::new(catalogue, authority);
    let selection = AdapterSelection::default().with_row([AdapterActivation::new("saved", -0.5)]);
    let mut changed = header.clone();
    changed.push(b' ');
    std::fs::write(root.path().join("adapter.safetensors"), container(&changed))?;
    let error = match runtime.bind(Some(&selection), &native) {
        Ok(_) => panic!("changed discovery header was accepted"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("header changed after graph discovery"),
        "{error:#}"
    );
    assert!(native.request_bindings.is_none());
    std::fs::write(root.path().join("adapter.safetensors"), original)?;
    let media = native.bind_request_inputs(&static_scalar(1.))?;
    let mut media = native.enter_request_bindings(media)?;
    let frame = runtime
        .bind(Some(&selection), &media)?
        .expect("nonzero saved factors");
    let checkpoint = media.push_parameter_bindings(frame)?;
    media.prepare_request_conditioning()?;
    assert_eq!(media.decode(&[3], 0)?.last().unwrap(), &[2., -78.]);
    media.pop_parameter_bindings(checkpoint);
    media.prepare_request_conditioning()?;
    assert_eq!(media.decode(&[3], 0)?.last().unwrap(), &[112., 164.]);
    let error = match runtime.bind(
        Some(&AdapterSelection::default().with_row([]).with_row([])),
        &media,
    ) {
        Ok(_) => panic!("unproved row-batched factors were accepted"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("exactly one physical request row")
    );
    // The consumer owns its admitted packed factors independently of the
    // source catalogue/cache. Releasing that cache cannot dangle a live frame.
    let frame = runtime
        .bind(Some(&selection), &media)?
        .expect("selected source factors");
    let checkpoint = media.push_parameter_bindings(frame)?;
    media.prepare_request_conditioning()?;
    drop(runtime);
    assert_eq!(media.decode(&[3], 0)?.last().unwrap(), &[2., -78.]);
    media.pop_parameter_bindings(checkpoint);
    drop(media);
    assert_eq!(
        monitor.used(nxrt_memory_api::Tier::Host),
        0,
        "last source/cache/frame reader must release all actual catalogue/factor credit"
    );
    Ok(())
}

#[test]
fn automatic_parameter_double_base_preserves_large_and_small_scaled_products() -> anyhow::Result<()>
{
    use nxrt_metadata::AdapterSourceParameterStorage;
    for axes in ["in_out", "out_in"] {
        for (a_value, b_value, scale) in
            [(1e-20f32, 1e20f32, 1e20f64), (1e30f32, 1e-30f32, 1e-20f64)]
        {
            let mut native = automatic_parameter_decoder(axes, DataType::Float64, [0.; 4], None);
            let media = native.bind_request_inputs(&static_scalar(1.))?;
            let mut native = native.enter_request_bindings(media)?;
            let target = native.resolve_parameter_target(
                "opaque.saved.matrix",
                &AdapterSourceParameterStorage::MetadataProperty {
                    metadata_property: "explicit.source.axes".into(),
                },
                2,
                2,
            )?;
            let a = [a_value, a_value];
            let b = [b_value, -b_value];
            let frame = native
                .bind_parameter_factors(&[(
                    target,
                    vec![NativeLowRankFactors {
                        rank: 1,
                        a: &a,
                        b: &b,
                        scale,
                    }],
                )])?
                .unwrap();
            let checkpoint = native.push_parameter_bindings(frame)?;
            native.prepare_request_conditioning()?;
            let output = native.decode(&[3], 0)?;
            let actual = output.last().unwrap();
            let expected = (12.0 * f64::from(a_value) * f64::from(b_value) * scale) as f32;
            for (actual, expected) in actual.iter().zip([expected, -expected]) {
                assert!(
                    (actual - expected).abs() <= expected.abs() * 1e-6,
                    "axes={axes}: {actual} != {expected}"
                );
            }
            native.pop_parameter_bindings(checkpoint);
        }
    }
    Ok(())
}

#[test]
fn automatic_parameter_f32_refuses_scaled_underflow_before_publishing_and_retries()
-> anyhow::Result<()> {
    use nxrt_metadata::AdapterSourceParameterStorage;
    let native = automatic_parameter_decoder("in_out", DataType::Float32, [0.; 4], None);
    let target = native.resolve_parameter_target(
        "opaque.saved.matrix",
        &AdapterSourceParameterStorage::InOut,
        2,
        2,
    )?;
    let a = [1e30f32, 1e30];
    let b = [1e-30f32, -1e-30];
    let error = match native.bind_parameter_factors(&[(
        target.clone(),
        vec![NativeLowRankFactors {
            rank: 1,
            a: &a,
            b: &b,
            scale: 1e-20,
        }],
    )]) {
        Ok(_) => panic!("F32 scaled underflow was silently accepted"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("underflows F32"), "{error:#}");
    assert!(native.request_bindings.is_none());
    assert!(
        native
            .bind_parameter_factors(&[(
                target,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &a,
                    b: &b,
                    scale: 1.0
                }]
            )])?
            .is_some()
    );
    Ok(())
}

#[test]
fn automatic_parameter_index_resolves_two_real_sources_and_executes_both_deltas() {
    use nxrt_ir::parameter_overlay::ParameterSource;
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, MemoryLedger};
    use nxrt_metadata::{AdapterSourceParameterIdentity, AdapterSourceParameterStorage};
    let mut native = automatic_two_parameter_decoder(
        "second.source.weight",
        "in_out",
        DataType::Float32,
        [2., 7., 13., 17.],
        None,
    );
    let authority = MemoryLedger::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1024, 0));
    let policy = AdapterSourceParameterIdentity::OriginalParameterNames {
        metadata_property: "export.original.parameter".into(),
    };
    let resolver = native.parameter_resolver(&policy, &authority).unwrap();
    let source = |name: &str| ParameterSource::OriginalName {
        property: "export.original.parameter".into(),
        name: name.into(),
    };
    let (name, first) = resolver
        .resolve(
            &source("模块.投影.weight"),
            &AdapterSourceParameterStorage::InOut,
            2,
            2,
        )
        .unwrap();
    assert_eq!(name, "opaque.saved.matrix");
    let (name, second) = resolver
        .resolve(
            &source("second.source.weight"),
            &AdapterSourceParameterStorage::InOut,
            2,
            2,
        )
        .unwrap();
    assert_eq!(name, "second.opaque.matrix");
    assert!(
        format!(
            "{:#}",
            resolver
                .resolve(
                    &source("missing.weight"),
                    &AdapterSourceParameterStorage::InOut,
                    2,
                    2
                )
                .err()
                .unwrap()
        )
        .contains("absent")
    );
    assert!(
        format!(
            "{:#}",
            resolver
                .resolve(
                    &ParameterSource::InitializerName("opaque.saved.matrix".into()),
                    &AdapterSourceParameterStorage::InOut,
                    2,
                    2
                )
                .err()
                .unwrap()
        )
        .contains("identity policy")
    );
    drop(resolver);
    let factors = native
        .bind_parameter_factors(&[
            (
                first,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &[1., 0.],
                    b: &[1., 0.],
                    scale: 1.,
                }],
            ),
            (
                second,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &[0., 1.],
                    b: &[0., 1.],
                    scale: 1.,
                }],
            ),
        ])
        .unwrap()
        .unwrap();
    let media = native.bind_request_inputs(&static_scalar(1.)).unwrap();
    let mut scope = native.enter_request_bindings(media).unwrap();
    let checkpoint = scope.push_parameter_bindings(factors).unwrap();
    scope.prepare_request_conditioning().unwrap();
    assert_eq!(
        scope.decode(&[3], 0).unwrap().last().unwrap(),
        &[116., 328.]
    );
    scope.pop_parameter_bindings(checkpoint);
    scope.prepare_request_conditioning().unwrap();
    assert_eq!(
        scope.decode(&[3], 0).unwrap().last().unwrap(),
        &[112., 164.]
    );
}
