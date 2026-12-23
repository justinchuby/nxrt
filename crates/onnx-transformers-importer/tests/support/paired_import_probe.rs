//! Independent process arms for the scalar-checked paired Llama fixture.
//! Time only local source admission through bound graphs. No session or token loop.
use super::*;
use std::time::Instant;

fn measure(name: &str, files: usize, load: impl Fn(Arc<Admission>) -> (Graph, Arc<WeightStore>)) {
    let mut times = Vec::new();
    let mut baseline = None;
    for _ in 0..31 {
        let admission = Arc::new(Admission::default());
        let start = Instant::now();
        let (graph, owner) = load(admission.clone());
        times.push(start.elapsed().as_nanos());
        let stats = (
            graph.num_nodes(),
            graph.initializers().len(),
            owner.mapped_external_bytes(),
        );
        assert_eq!(*baseline.get_or_insert(stats), stats);
        assert!(stats.0 > 0 && stats.1 > 0 && stats.2 > 0);
        assert_eq!(admission.calls.load(Ordering::SeqCst), files);
        drop((graph, owner));
        assert_eq!(admission.live.load(Ordering::SeqCst), 0);
    }
    let first = times.remove(0);
    times.sort_unstable();
    let (nodes, initializers, mapped) = baseline.unwrap();
    println!(
        "source={name} nodes={nodes} initializers={initializers} mapped_bytes={mapped} first_ns={first} warm_n=30 p50_ns={} p95_ns={}",
        times[14], times[28]
    );
}

#[test]
#[ignore = "release import measurement, run separately under the host lock"]
fn safetensors() {
    let root = tempfile::tempdir().unwrap();
    write_checkpoint(
        root.path(),
        &config(),
        &hf_tensors(&fixture(), true, "F32"),
        true,
    );
    measure("safetensors", 2, |admission| {
        let imported = import(root.path(), admission);
        (imported.model.graph, imported.weights)
    });
}

#[test]
#[ignore = "release import measurement, run separately under the host lock"]
fn gguf() {
    let root = tempfile::tempdir().unwrap();
    let member = "fixture.gguf";
    fs::write(root.path().join(member), oracle::gguf(&fixture())).unwrap();
    measure("gguf", 1, |admission| {
        let source = OpenedWeightSource::open_confined(root.path(), member, member)
            .unwrap()
            .admit_and_map(admission.clone(), || Ok(()))
            .unwrap();
        let group = AdmittedGgufGroup::from_sources(
            std::slice::from_ref(&source),
            1,
            source.bytes().len(),
            || Ok(()),
        )
        .unwrap();
        let model = onnx_gguf_importer::build(&group, paired_gguf_options()).unwrap();
        nxrt_loader::bind_graph_keyed_weights(
            model.graph,
            &[KeyedWeightFile::gguf_source(source)],
            Some(admission),
            &Default::default(),
        )
        .unwrap()
    });
}
