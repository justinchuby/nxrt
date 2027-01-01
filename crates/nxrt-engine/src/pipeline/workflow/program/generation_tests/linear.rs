//! Stateless transition models. Verify a draft token and compute its bonus
//! together. Only the acceptance component can advance the public stream.
use super::*;

const LINEAR: &str = include_str!("../../../../../../../specs/inference/examples/speculative.yaml");

fn transition(draft: Option<i64>) -> Result<InferenceSession> {
    let mut g = builder();
    let x = g.input("token", DataType::Int64, vec![])?;
    let offset = g.ops().constant(&TensorData::from_raw(
        DataType::Int64,
        vec![],
        draft.unwrap_or(1).to_le_bytes().to_vec(),
    ))?;
    let first = g.ops().add(&x, &offset)?;
    if draft.is_some() {
        g.output("candidate", &first)?;
    } else {
        let y = g.input("candidate", DataType::Int64, vec![])?;
        let bonus = g.ops().add(&y, &offset)?;
        g.output("choice", &first)?;
        g.output("bonus", &bonus)?;
    }
    Ok(InferenceSession::from_graph(g.finish()?)?)
}

fn policy() -> Result<InferenceSession> {
    let mut g = builder();
    let draft = g.input("candidate", DataType::Int64, vec![])?;
    let first = g.input("choice", DataType::Int64, vec![])?;
    let second = g.input("bonus", DataType::Int64, vec![])?;
    let budget = g.input("remaining", DataType::Int64, vec![])?;
    let mut scalar = |x: i64| {
        g.ops().constant(&TensorData::from_raw(
            DataType::Int64,
            vec![],
            x.to_le_bytes().to_vec(),
        ))
    };
    let zero = scalar(0)?;
    let one = scalar(1)?;
    let pad = scalar(-1)?;
    let same = g
        .ops()
        .onnx("Equal", &[(&draft).into(), (&first).into()], &[])?;
    let room = g
        .ops()
        .onnx("Less", &[(&one).into(), (&budget).into()], &[])?;
    let take = g
        .ops()
        .onnx("And", &[(&same).into(), (&room).into()], &[])?;
    let pending = g.ops().onnx(
        "Where",
        &[(&take).into(), (&second).into(), (&first).into()],
        &[],
    )?;
    let tail = g.ops().onnx(
        "Where",
        &[(&take).into(), (&second).into(), (&pad).into()],
        &[],
    )?;
    let extra = g.ops().cast(&take, DataType::Int64)?;
    let used = g.ops().add(&one, &extra)?;
    let left = g.ops().sub(&budget, &used)?;
    let more = g
        .ops()
        .onnx("Less", &[(&zero).into(), (&left).into()], &[])?;
    let a = g.ops().reshape_to(&first, &[1])?;
    let b = g.ops().reshape_to(&tail, &[1])?;
    let block = g.ops().onnx(
        "Concat",
        &[(&a).into(), (&b).into()],
        &[("axis", Attribute::Int(0))],
    )?;
    g.output("pending", &pending)?;
    g.output("left", &left)?;
    g.output("more", &more)?;
    g.output("tokens", &block)?;
    Ok(InferenceSession::from_graph(g.finish()?)?)
}

#[test]
fn bonus_requires_acceptance_and_remaining_capacity() -> Result<()> {
    for offset in [1, 2] {
        let accept = policy()?;
        let allocator = accept.host_tensor_allocator()?;
        let mut rt = ProgramRuntime::bind(
            parse(LINEAR, Limits::default())?,
            Names::from([
                ("graphs/draft.onnx".into(), transition(Some(offset))?),
                ("graphs/target.onnx".into(), transition(None)?),
                ("graphs/policy.onnx".into(), accept),
            ]),
            allocator,
        )?;
        for strategy in [Strategy::Reference, Strategy::Reuse, Strategy::Specialize] {
            rt.set_strategy(strategy);
            let [Instruction::Loop { body, .. }] =
                rt.package().program("generate")?.body.as_slice()
            else {
                unreachable!()
            };
            assert_eq!(
                specialize::EventLoop::select(body, strategy).is_some(),
                strategy == Strategy::Specialize
            );
            for limit in 0..=5 {
                let result = rt.project(
                    "generate_ids",
                    Names::from([
                        ("start".into(), Tensor::from_i64(&[], &[7])?),
                        ("limit".into(), Tensor::from_i64(&[], &[limit])?),
                    ]),
                    BUDGET,
                    &|| false,
                )?;
                let blocks: Vec<_> = result.events.iter().map(|(_, t)| t.to_vec_i64()).collect();
                let tokens: Vec<_> = (8..8 + limit).collect();
                let expected: Vec<_> = tokens
                    .chunks(if offset == 1 { 2 } else { 1 })
                    .map(|x| vec![x[0], x.get(1).copied().unwrap_or(-1)])
                    .collect();
                assert_eq!(blocks, expected);
            }
        }
    }
    Ok(())
}
