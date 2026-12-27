//! Replay the same model via explicit tensor feedback and opaque calls.
//! The scalar oracles in the family fixtures check the arithmetic separately.
use super::*;
use nxrt_ir::state::{NativeKvInput, NativeStateGraph, uses_state_domain};
use nxrt_mobius::state::{RecurrentCell, RecurrentLayout, RngDistribution, RngState, WindowTail};
use nxrt_session::{
    SessionError,
    state::{BundleOwner, StateOwner},
};
use std::collections::HashMap;

type Feeds = Vec<(&'static str, Tensor)>;

struct Carry {
    prior: &'static str,
    next: &'static str,
    fields: Feeds,
}

fn compare(bytes: &[u8], carries: Vec<Carry>, steps: [Feeds; 2]) -> anyhow::Result<()> {
    let (g, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(bytes, ".", &Default::default())?;
    assert!(g.model_metadata_props.is_empty());
    assert!(uses_state_domain(&g));
    let schema = nxrt_ir::state::native_schema(&g).map_err(anyhow::Error::msg)?;
    let mut owners = vec![];
    let mut histories = vec![];
    let mut bindings = vec![];
    for c in &carries {
        let id = g
            .inputs()
            .iter()
            .copied()
            .find(|&id| g.value(id).name.as_deref() == Some(c.prior))
            .unwrap();
        let owner = if schema.bundle_spec(id).is_some() {
            StateOwner::Bundle(BundleOwner::new())
        } else {
            let capacity = 8.try_into()?;
            histories.push(NativeKvInput {
                input: id,
                capacity,
            });
            let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
                2,
                KvDType::F32,
                vec![nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3)],
                16,
            ))?;
            StateOwner::Kv(KvOwner::with_store(capacity, Arc::new(store)))
        };
        owners.push((c.prior, owner));
        bindings.push(binding(c.prior, c.prior, Some(c.next)));
    }
    // An EP can run all the numerical ops but cannot certify retry safety.
    let err = InvocationSession::new(
        g.clone(),
        weights.clone(),
        negotiation::no_inventory()?,
        &owners,
    )
    .err()
    .expect("accepted provider with unknown semantic state");
    assert!(
        matches!(err, SessionError::NodeExecutionStateInventory { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("cannot inventory"), "{err}");

    let native = InvocationSession::new(g.clone(), weights.clone(), cpu()?, &owners)?;
    assert_eq!(native.row_provider().is_some(), !histories.is_empty());
    let (outputs, expected) = reference_steps(&g, weights, &histories, &carries, &steps)?;
    let mut seeds = vec![];
    for (c, (_, owner)) in carries.into_iter().zip(&owners) {
        let seed = if matches!(owner, StateOwner::Bundle(_)) {
            native.initial_fields(c.prior, c.fields)?
        } else {
            let [(_, k), (_, v)] = c.fields.try_into().expect("KV pair");
            native.initial(c.prior, [k, v])?
        };
        seeds.push((c.prior, seed));
    }
    let mut runner = native.bind_slots(&bindings)?;
    let head = StateSlots::start(&seeds)?;
    let base = head.pin()?;
    for reset in [false, true] {
        if reset {
            head.reserve(&head.version()?)?.restore(&base)?;
        }
        for (step, reference) in steps.iter().zip(&expected) {
            let feeds = step.iter().map(|(k, t)| (*k, t)).collect::<Vec<_>>();
            let version = head.version()?;
            let ticket = head.reserve(&version)?;
            let cancel = ticket.cancellation();
            let pending = runner.stage(ticket, &feeds)?;
            assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
            assert!(pending.publish().is_err());
            assert_eq!(head.version()?, version);
            let result = runner.run(head.reserve(&version)?, &feeds)?;
            if version == *base.version() {
                // Advance a sibling from the first cut using a different
                // continuation. The parent must still match the second step.
                let fork = result.state.fork();
                let before = head.version()?;
                let branch = fork.version()?;
                runner.run(fork.reserve(&branch)?, &feeds)?;
                assert_ne!(fork.version()?, branch);
                assert_eq!(head.version()?, before);
            }
            verify(result, &outputs, &bindings, &owners, reference)?;
        }
    }
    Ok(())
}

type PortMap = HashMap<String, Vec<String>>;
type Results = HashMap<String, Tensor>;

fn reference_steps(
    g: &Graph,
    weights: Arc<nxrt_loader::WeightStore>,
    histories: &[NativeKvInput],
    carries: &[Carry],
    steps: &[Feeds],
) -> anyhow::Result<(PortMap, Vec<Results>)> {
    let projected = NativeStateGraph::new(g.clone(), histories)
        .and_then(NativeStateGraph::lower)
        .map_err(anyhow::Error::msg)?;
    let plain = projected.graph;
    assert!(!uses_state_domain(&plain));
    // Preserve the caller's explicit routing. Do not derive the reference
    // feedback from the session's actual successor selection.
    let names = |ids: &[nxrt_ir::ValueId]| {
        ids.iter()
            .map(|&id| {
                let name = g.value(id).name.clone().unwrap();
                let fields = projected
                    .kv_ports
                    .get(&id)
                    .map(|x| x.as_slice())
                    .or_else(|| projected.bundle_ports.get(&id).map(Vec::as_slice))
                    .unwrap_or_else(|| std::slice::from_ref(&id));
                let names = fields
                    .iter()
                    .map(|&v| plain.value(v).name.clone().unwrap())
                    .collect::<Vec<_>>();
                (name, names)
            })
            .collect::<HashMap<_, _>>()
    };
    let inputs = names(g.inputs());
    let outputs = names(g.outputs());
    let mut control = InferenceSession::builder()
        .execution_providers(cpu()?)
        .model_graph(plain, weights)
        .build()?;
    let mut fields = HashMap::new();
    for c in carries {
        let copies = c
            .fields
            .iter()
            .map(|(_, t)| Tensor::from_raw(t.dtype, t.shape.clone(), t.as_bytes()))
            .collect::<Result<Vec<_>, _>>()?;
        fields.insert(c.prior, copies);
    }
    let mut expected = vec![];
    for step in steps {
        let mut feeds = step.iter().map(|(k, t)| (*k, t)).collect::<Vec<_>>();
        for (slot, ts) in &fields {
            assert_eq!(inputs[*slot].len(), ts.len());
            feeds.extend(inputs[*slot].iter().map(String::as_str).zip(ts));
        }
        let result = control.run(&feeds)?;
        assert_eq!(result.len(), control.outputs().len());
        let tensors = control
            .outputs()
            .iter()
            .map(|o| o.name.clone())
            .zip(result)
            .collect::<HashMap<_, _>>();
        for c in carries {
            fields.insert(
                c.prior,
                outputs[c.next]
                    .iter()
                    .map(|name| {
                        let t = &tensors[name];
                        Tensor::from_raw(t.dtype, t.shape.clone(), t.as_bytes())
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        expected.push(tensors);
    }
    Ok((outputs, expected))
}

fn verify(
    result: nxrt_session::state::SlotResults,
    outputs: &PortMap,
    bindings: &[SlotBinding<'_>],
    owners: &[(&str, StateOwner)],
    reference: &Results,
) -> anyhow::Result<()> {
    let mut actual = HashMap::new();
    for (name, tensor) in result.outputs {
        actual.insert(outputs[&name][0].clone(), tensor.into_tensor().unwrap());
    }
    for (b, (_, owner)) in bindings.iter().zip(owners) {
        let value = result.state.get().get(b.slot)?;
        let fields = if matches!(owner, StateOwner::Bundle(_)) {
            value
                .export_fields()?
                .into_iter()
                .map(|(_, t)| t)
                .collect::<Vec<_>>()
        } else {
            value.export()?.into()
        };
        let ports = &outputs[b.successor.unwrap()];
        assert_eq!(fields.len(), ports.len());
        assert_eq!(
            value.export_bytes()?,
            fields.iter().map(|t| t.as_bytes().len()).sum::<usize>()
        );
        actual.extend(ports.iter().cloned().zip(fields));
    }
    assert_eq!(actual.len(), reference.len());
    for (name, t) in reference {
        let observed = &actual[name];
        assert_eq!(observed.dtype, t.dtype, "{name}");
        assert_eq!(observed.shape, t.shape, "{name}");
        if name == "y" && owners.iter().any(|(_, o)| matches!(o, StateOwner::Kv(_))) {
            // A direct row kernel can reduce the context in a different order.
            for (a, b) in observed.to_vec_f32().into_iter().zip(t.to_vec_f32()) {
                assert!((a - b).abs() < 2e-5, "context {a} vs {b}");
            }
        } else {
            assert_eq!(observed.as_bytes(), t.as_bytes(), "{name}");
        }
    }
    Ok(())
}

#[test]
fn causal_conv_and_gated_delta() -> anyhow::Result<()> {
    let step = |x: &[f32]| -> anyhow::Result<_> {
        Ok(vec![
            ("x", Tensor::from_f32(&[1, 1, x.len()], x)?),
            ("q", Tensor::from_f32(&[1, x.len(), 1], &vec![1.; x.len()])?),
        ])
    };
    compare(
        &sequence::model(true, true, true)?,
        vec![
            Carry {
                prior: "samples",
                next: "suffix",
                fields: vec![("history", Tensor::from_f32(&[1, 1, 2], &[1., -1.])?)],
            },
            Carry {
                prior: "carry",
                next: "updated",
                fields: vec![("matrix", Tensor::from_f32(&[1, 1, 1, 1], &[0.25])?)],
            },
        ],
        [step(&[1., 2.])?, step(&[-3.])?],
    )
}

#[test]
fn forward_rnn_gru_and_lstm() -> anyhow::Result<()> {
    for cell in [RecurrentCell::Rnn, RecurrentCell::Gru, RecurrentCell::Lstm] {
        let field = |x| Tensor::from_f32(&[1, 1, 1], &[x]);
        let mut fields = vec![("h", field(0.25)?)];
        if cell == RecurrentCell::Lstm {
            fields.push(("c", field(-0.5)?));
        }
        let step = |x| -> anyhow::Result<_> {
            Ok(vec![
                ("x", field(x)?),
                (
                    "lens",
                    Tensor::from_raw(DataType::Int32, vec![1], &1i32.to_le_bytes())?,
                ),
            ])
        };
        compare(
            &hidden::model(cell, RecurrentLayout::BatchMajor)?,
            vec![Carry {
                prior: "prior",
                next: "next",
                fields,
            }],
            [step(0.5)?, step(-1.)?],
        )?;
    }
    Ok(())
}

#[test]
fn overlapping_windows() -> anyhow::Result<()> {
    let end = |v| Tensor::from_raw(DataType::Bool, vec![], &[u8::from(v)]);
    let step = |data: &[f32], eos| -> anyhow::Result<_> {
        Ok(vec![
            ("samples", Tensor::from_f32(&[data.len()], data)?),
            ("end", end(eos)?),
        ])
    };
    compare(
        &framing::model(4, 2, WindowTail::ZeroPad)?,
        vec![Carry {
            prior: "state",
            next: "next",
            fields: vec![
                ("overlap", Tensor::zeros(DataType::Float32, vec![3])?),
                ("cursor", Tensor::from_i64(&[], &[0])?),
                ("origin", Tensor::from_i64(&[], &[0])?),
                ("ended", end(false)?),
            ],
        }],
        [step(&[1., 2., 3.], false)?, step(&[4., 5.], true)?],
    )
}

#[test]
fn stochastic_denoising_steps() -> anyhow::Result<()> {
    use nxrt_mobius::state::{BundleField, BundleSpec};
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 1024,
        max_inline_bytes: 4096,
    });
    let stream = g.rng_input("prior")?;
    let latent = g.bundle_input(
        "current",
        BundleSpec {
            schema: "test.latent.v1".into(),
            fields: vec![BundleField {
                name: "latent".into(),
                dtype: DataType::Float32,
                shape: vec![5.into()],
            }],
        },
    )?;
    let sigma = g.input("sigma", DataType::Float32, vec![])?;
    let mut op = g.ops();
    let fields = latent.read(&mut op)?;
    let x = &fields[0];
    // A five-element step consumes a partial final Philox block. Roll
    // it back with the latent and resume at a different noise level.
    let (draw, next) = op.rng_draw_like(&stream, x, RngDistribution::Normal)?;
    let delta = op.sub(&draw, x)?;
    let update = op.mul(&sigma, &delta)?;
    let sample = op.add(x, &update)?;
    let advanced = latent.replace(&mut op, &[("latent", &sample)])?;
    g.bundle_output("updated", &advanced)?;
    g.output("noise", &draw)?;
    g.rng_output("next", &next)?;
    let step = |s| -> anyhow::Result<_> { Ok(vec![("sigma", Tensor::from_f32(&[], &[s])?)]) };
    compare(
        &nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?,
        vec![
            Carry {
                prior: "prior",
                next: "next",
                fields: vec![(RngState::FIELD, Tensor::zeros(DataType::Uint32, vec![6])?)],
            },
            Carry {
                prior: "current",
                next: "updated",
                fields: vec![("latent", Tensor::from_f32(&[5], &[0., 1., 2., 3., 4.])?)],
            },
        ],
        [step(0.5)?, step(0.25)?],
    )
}

#[test]
fn paged_attention() -> anyhow::Result<()> {
    let step = |n| -> anyhow::Result<_> {
        let data = |d| {
            Tensor::from_f32(
                &[1, 2, n, d],
                &(0..2 * n * d).map(|i| i as f32).collect::<Vec<_>>(),
            )
        };
        Ok(vec![
            ("q", Tensor::zeros(DataType::Float32, vec![1, 2, n, 2])?),
            ("k", data(2)?),
            ("v", data(3)?),
        ])
    };
    compare(
        &nxrt_loader::encode_model(&nxrt_loader::Model::new(&dynamic()?))?,
        vec![Carry {
            prior: "kv_tensor_0",
            next: "next",
            fields: vec![
                ("k", Tensor::zeros(DataType::Float32, vec![1, 2, 0, 2])?),
                ("v", Tensor::zeros(DataType::Float32, vec![1, 2, 0, 3])?),
            ],
        }],
        [step(2)?, step(1)?],
    )
}
