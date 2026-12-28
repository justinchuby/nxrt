//! Author native KV once. Derive the tensor reference on explicit export.
use nxrt_ir::{
    DataType, Graph,
    state::{KvAttentionOptions, KvVisibility},
};
use nxrt_loader::{Model, encode_model};
use nxrt_metadata::StateAliasing;
use nxrt_mobius::{
    builder::{GraphBuilder, KvAttentionInputs, Limits},
    state::{IndexedKvRead, KvSpec},
};
use std::{error::Error, num::NonZeroUsize, path::PathBuf};

fn model(with_local_reader: bool) -> Result<Graph, Box<dyn Error>> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 32,
        max_inline_bytes: 1024,
    });
    let t = g.symbol("step")?;
    let batch = if with_local_reader { 2 } else { 1 };
    let parent = g.kv_state_input("history")?;
    let mut input = |name, width: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![batch.into(), 1.into(), t, width.into()],
        )
    };
    let q = input("query", 2)?;
    let k = input("key", 2)?;
    let v = input("value", 3)?;
    let next = parent.append(&mut g.ops(), &k, &v)?;
    let y = next.attention(&mut g.ops(), &q, None)?;
    g.output("context", &y)?;
    if with_local_reader {
        let valid = g.input("valid", DataType::Int64, vec![batch.into()])?;
        let local = next.attention_with_options(
            &mut g.ops(),
            &q,
            KvAttentionOptions {
                visibility: KvVisibility {
                    causal: true,
                    left: Some(1),
                    right: None,
                },
                ..Default::default()
            },
            KvAttentionInputs {
                mask: None,
                valid_lengths: Some(&valid),
            },
        )?;
        g.output("local_context", &local)?;
    }
    g.kv_state_output("next", &next)?;
    Ok(g.finish()?)
}

fn tensor_export(native: Graph) -> Result<Graph, Box<dyn Error>> {
    use nxrt_ir::state::{NativeKvInput, lower_kv};
    let input = native.inputs()[0];
    let output = *native.outputs().last().ok_or("missing successor")?;
    let mut export = lower_kv(
        native,
        &[NativeKvInput {
            input,
            capacity: 64.try_into()?,
        }],
    )?;
    // Match the independent standard Attention control's external names.
    for (port, prefix) in [(input, "past_key_values"), (output, "present")] {
        for (id, role) in export.ports[&port].into_iter().zip(["key", "value"]) {
            export
                .graph
                .value_mut(id)
                .set_name(Some(format!("{prefix}.0.{role}")));
        }
    }
    Ok(export.graph)
}

#[derive(Clone, Copy)]
enum Address {
    Linear,
    Circular,
    Positions,
}

fn indexed(address: Address) -> Result<Graph, Box<dyn Error>> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 1024,
    });
    let spec = KvSpec {
        batch: 2.into(),
        heads: NonZeroUsize::MIN,
        key_width: NonZeroUsize::new(2).unwrap(),
        value_width: NonZeroUsize::new(3).unwrap(),
        capacity: NonZeroUsize::new(5).unwrap(),
    };
    let circular = matches!(address, Address::Circular);
    let storage = if circular {
        spec.circular_slots()
    } else {
        spec.into()
    };
    let cache = g.indexed_kv_input("bank", 0, storage, StateAliasing::Forbidden)?;
    let t = g.symbol("step")?;
    let q = g.input(
        "query",
        DataType::Float32,
        vec![2.into(), 1.into(), 2.into(), 2.into()],
    )?;
    let k = g.input(
        "key",
        DataType::Float32,
        vec![2.into(), 1.into(), t, 2.into()],
    )?;
    let v = g.input(
        "value",
        DataType::Float32,
        vec![2.into(), 1.into(), t, 3.into()],
    )?;
    let next = match address {
        Address::Positions => {
            let slots = g.input("positions", DataType::Int64, vec![2.into(), t])?;
            g.ops()
                .kv_indexed_update_positions(&cache, &k, &v, &slots)?
        }
        _ => {
            let start = g.input("start", DataType::Int64, vec![2.into()])?;
            g.ops().kv_indexed_update(&cache, &k, &v, &start)?
        }
    };
    let valid = g.input("valid", DataType::Int64, vec![2.into()])?;
    let mask = g.kv_visibility_input("mask", &q, &cache)?;
    let bias = g.input(
        "bias",
        DataType::Float32,
        vec![1.into(), 1.into(), 1.into(), 5.into()],
    )?;
    let oldest = circular
        .then(|| g.input("oldest", DataType::Int64, vec![2.into()]))
        .transpose()?;
    let read = |options| match oldest.as_ref() {
        Some(oldest) => IndexedKvRead::Circular {
            oldest,
            valid_lengths: &valid,
            options,
        },
        None => IndexedKvRead::Prefix {
            valid_lengths: &valid,
            options,
        },
    };
    let local = KvAttentionOptions {
        visibility: KvVisibility {
            causal: true,
            left: Some(1),
            right: None,
        },
        scale: Some(0.25),
        softcap: Some(2.0),
    };
    let y = g
        .ops()
        .kv_indexed_attention(&q, &next, read(Default::default()), Some(&mask))?;
    let z = g
        .ops()
        .kv_indexed_attention(&q, &next, read(local), Some(&bias))?;
    g.output("context", &y)?;
    g.output("local_context", &z)?;
    g.kv_output(&cache, &next)?;
    Ok(g.finish_component()?.into_parts().0)
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("provide an output directory")?,
    );
    std::fs::create_dir_all(&dir)?;
    let write = |name: &str, g: &Graph| -> Result<(), Box<dyn Error>> {
        std::fs::write(dir.join(name), encode_model(&Model::new(g))?)?;
        Ok(())
    };
    let native = model(false)?;
    write("native.onnx", &native)?;
    write("portable.onnx", &tensor_export(native)?)?;
    let readers = model(true)?;
    write("readers_native.onnx", &readers)?;
    write("readers.onnx", &tensor_export(readers)?)?;
    for (mode, address) in [
        ("linear", Address::Linear),
        ("circular", Address::Circular),
        ("positions", Address::Positions),
    ] {
        write(&format!("{mode}.onnx"), &indexed(address)?)?;
    }
    Ok(())
}
