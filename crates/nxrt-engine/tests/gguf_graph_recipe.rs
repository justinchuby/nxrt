//! Execute the authored GGUF topology against an independent scalar decoder.
//! Direct recipe sessions are separate from the Engine/HTTP front-door acceptance.
use nxrt_ir::DataType;
use nxrt_loader::KeyedWeightFile;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::collections::BTreeMap;

#[path = "../../../tests/fixtures/gguf_graph_recipe/mod.rs"]
mod graph_recipe;

mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_recipe_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/gguf_decoder_q4_source.rs"
    ));
}
use oracle::Fixture;

fn execute(
    session: &mut InferenceSession,
    ids: &[i64],
    offset: usize,
    cache: &BTreeMap<String, Tensor>,
    dims: &[usize],
    cache_dtype: DataType,
) -> BTreeMap<String, Tensor> {
    let tokens = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
    let positions = Tensor::from_i64(
        &[1, ids.len()],
        &(offset..offset + ids.len())
            .map(|i| i as i64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut owned = BTreeMap::new();
    for (i, &d) in dims.iter().enumerate() {
        for kind in ["key", "value"] {
            let name = format!("past_key_values.{i}.{kind}");
            if offset == 0 {
                owned.insert(name, Tensor::zeros(cache_dtype, vec![1, 1, 0, d]).unwrap());
            }
        }
    }
    let mut inputs = vec![("input_ids", &tokens), ("position_ids", &positions)];
    for (name, tensor) in &owned {
        inputs.push((name.as_str(), tensor));
    }
    let names = cache
        .keys()
        .map(|name| name.replacen("present.", "past_key_values.", 1))
        .collect::<Vec<_>>();
    for ((_, tensor), name) in cache.iter().zip(&names) {
        inputs.push((name.as_str(), tensor));
    }
    let names = session
        .outputs()
        .iter()
        .map(|o| o.name.clone())
        .collect::<Vec<_>>();
    names
        .into_iter()
        .zip(session.run(&inputs).unwrap())
        .collect()
}
fn values(tensor: &Tensor) -> Vec<f32> {
    match tensor.dtype {
        DataType::Float32 => tensor.to_vec_f32(),
        DataType::Float16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        DataType::BFloat16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        dtype => panic!("unsupported output dtype: {dtype:?}"),
    }
}
fn near(actual: &[f32], expected: &[f32], name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - e).abs() <= 0.0001 * (1.0 + e.abs()),
            "{name}[{i}]: actual={a}, scalar={e}"
        );
    }
}
fn assert_fixture(fixture: Fixture, factors: bool, cache_dtype: DataType) {
    let (gguf, model) = fixture.model(factors);
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("weights.gguf");
    std::fs::write(&path, gguf).unwrap();
    let (mut graph, store) = nxrt_loader::load_model_bytes_with_keyed_weights(
        &model,
        root.path(),
        &[KeyedWeightFile::gguf(path)],
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let names = (0..fixture.head_dims.len())
        .flat_map(|i| {
            ["key", "value"].map(move |part| {
                (
                    format!("past_key_values.{i}.{part}"),
                    format!("present.{i}.{part}"),
                )
            })
        })
        .collect::<Vec<_>>();
    nxrt_session::kv_storage::specialize(
        &mut graph,
        names
            .iter()
            .map(|(past, present)| nxrt_session::kv_storage::CachePort {
                input: Some(past),
                output: Some(present),
                storage: nxrt_session::kv_storage::CacheStorage::Scalar(cache_dtype),
            }),
    )
    .unwrap();
    let mut session = InferenceSession::builder()
        .model_graph(graph, store)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let expected = fixture.reference(
        &[1, 3, 2],
        if factors { 2.0 } else { 1.0 },
        cache_dtype.to_onnx(),
    );
    let full = execute(
        &mut session,
        &[1, 3, 2],
        0,
        &BTreeMap::new(),
        &fixture.head_dims,
        cache_dtype,
    );
    for (name, values) in &expected {
        assert_eq!(
            full[name].dtype,
            if name.starts_with("present.") {
                cache_dtype
            } else {
                DataType::Float32
            },
            "{name} must preserve its declared storage type"
        );
        near(&self::values(&full[name]), values, name);
    }
    let prefix = execute(
        &mut session,
        &[1, 3],
        0,
        &BTreeMap::new(),
        &fixture.head_dims,
        cache_dtype,
    );
    let cache = prefix
        .into_iter()
        .filter(|(name, _)| name.starts_with("present."))
        .collect();
    let next = execute(
        &mut session,
        &[2],
        2,
        &cache,
        &fixture.head_dims,
        cache_dtype,
    );
    for (name, tensor) in &next {
        let all = values(&full[name]);
        let tail = values(tensor);
        near(&tail, &all[all.len() - tail.len()..], name);
    }
}

#[test]
fn native_gguf_recipe_matches_scalar_decoder_and_incremental_kv_for_three_head_sizes() {
    for (dims, factors, cache_dtype) in [
        (vec![2, 4, 6], false, DataType::Float32),
        (vec![2, 2, 2], true, DataType::Float32),
        (vec![2, 4, 6], false, DataType::Float16),
        (vec![2, 4, 6], false, DataType::BFloat16),
    ] {
        assert_fixture(Fixture::new(24, dims), factors, cache_dtype);
    }
}

#[test]
fn native_gguf_packed_q4_0_recipe_matches_authored_levels_and_incremental_kv() {
    for cache_dtype in [DataType::Float32, DataType::Float16] {
        let mut fixture = Fixture::new(32, vec![2, 4, 8]);
        fixture.pack_q4_0_weights();
        assert_fixture(fixture, false, cache_dtype);
    }
}
