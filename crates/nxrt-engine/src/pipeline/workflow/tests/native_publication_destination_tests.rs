use super::*;
#[test]
fn native_publication_destination_accepts_only_the_same_worker_or_its_authored_variant()
-> anyhow::Result<()> {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let config = crate::EngineConfig {
        native_device: Some(crate::NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    let engine = crate::Engine::from_dir(&path, config.clone())?;
    let foreign = crate::Engine::from_dir(&path, config)?;
    let same = NativePublicationDestination::prepare(&engine.workflow, &engine.workflow)?;
    assert!(Rc::ptr_eq(
        &same.queue,
        &engine.workflow.worker.last_output_publications
    ));
    let variant = engine
        .workflow
        .iteration_runtime(nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock)?;
    let authorized = NativePublicationDestination::prepare(&variant, &engine.workflow)?;
    assert!(Rc::ptr_eq(
        &authorized.queue,
        &engine.workflow.worker.last_output_publications
    ));
    assert!(!Rc::ptr_eq(
        &authorized.queue,
        &variant.worker.last_output_publications
    ));
    let error = NativePublicationDestination::prepare(&variant, &foreign.workflow)
        .err()
        .expect("identical metadata on another worker does not establish publication authority");
    assert!(format!("{error:#}").contains("did not author this workflow variant"));
    assert!(
        foreign
            .workflow
            .worker
            .last_output_publications
            .borrow()
            .is_empty()
    );
    Ok(())
}
