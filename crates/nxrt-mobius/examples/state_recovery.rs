//! Standard ONNX 29 verification, per-row acceptance and continuation.
//! The graphs are pure. The caller chooses which pair of carries to keep.
use nxrt_ir::{Attribute, DataType, Graph, TensorData, static_shape};
use nxrt_loader::{Model, encode_model};
use nxrt_mobius::{
    builder::{GraphBuilder, Input, Limits},
    nn::ShortConvActivation,
    state::{
        ConvHistorySpec, LinearAttentionInputs, LinearAttentionOptions, LinearAttentionUpdate,
        RecurrentStateSpec,
    },
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::{
    error::Error,
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn builder() -> GraphBuilder {
    GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 1024,
    })
}

// Two value heads share one key/query head. The convolution feeds the
// recurrence, so a correct matrix and the wrong raw suffix still diverge.
fn transition(trajectory: bool) -> Result<Graph> {
    let mut g = builder();
    let t = if trajectory { 4 } else { 1 };
    let raw = g.input("raw", DataType::Float32, static_shape([2, 2, t]))?;
    let q = g.input("q", DataType::Float32, static_shape([2, t, 2]))?;
    let k = g.input("k", DataType::Float32, static_shape([2, t, 2]))?;
    let decay = g.input("decay", DataType::Float32, static_shape([2, t, 2]))?;
    let two = NonZeroUsize::new(2).unwrap();
    let history = g.conv_history_input(
        "history",
        ConvHistorySpec {
            batch: 2.into(),
            channels: two,
            kernel: NonZeroUsize::new(3).unwrap(),
            dilation: two,
            dtype: DataType::Float32,
        },
    )?;
    let matrix = g.recurrent_state_input(
        "matrix",
        RecurrentStateSpec {
            batch: 2.into(),
            heads: two,
            key_width: two,
            value_width: NonZeroUsize::MIN,
            dtype: DataType::Float32,
        },
    )?;
    let mut op = g.ops();
    let taps = op.constant(&TensorData::from_raw(
        DataType::Float32,
        vec![2, 1, 3],
        [0.25f32, -0.5, 1., -0.5, 0.25, 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    ))?;
    let (filtered, next) =
        op.causal_conv(&raw, &history, &taps, None, ShortConvActivation::None)?;
    let values = op.transpose(&filtered, &[0, 2, 1])?;
    let step = op.linear_attention(
        LinearAttentionInputs {
            query: &q,
            key: &k,
            value: &values,
            update: LinearAttentionUpdate::Gated { log_decay: &decay },
        },
        &matrix,
        LinearAttentionOptions {
            query_heads: NonZeroUsize::MIN,
            key_heads: NonZeroUsize::MIN,
            value_heads: Some(two),
            scale: 1.,
            trajectory,
        },
    )?;
    g.output("readout", &step.output)?;
    g.conv_history_output("next_history", &next)?;
    g.recurrent_state_output("next_matrix", &step.next)?;
    if let Some(trace) = step.trajectory {
        g.output("trace", &trace)?;
    }
    // The selector consumes tensors. Project the authored graph once and
    // name the single-field tensor ports after the corresponding state edges.
    let graph = g.finish()?;
    let ports = graph
        .inputs()
        .iter()
        .chain(graph.outputs())
        .map(|&id| (id, graph.value(id).name.clone()))
        .collect::<Vec<_>>();
    let mut export = nxrt_ir::state::NativeStateGraph::new(graph, &[])?.lower()?;
    for (id, name) in ports {
        if let Some(fields) = export.bundle_ports.get(&id) {
            let &[field] = fields.as_slice() else {
                return Err("selector requires one field per state port".into());
            };
            export.graph.value_mut(field).set_name(name);
        }
    }
    Ok(export.graph)
}

// Accept a different prefix in each row. Guard before index arithmetic:
// negative ONNX indices can be valid, and adding offsets can overflow.
fn selector() -> Result<Graph> {
    let mut g = builder();
    let history = g.input("history", DataType::Float32, static_shape([2, 2, 4]))?;
    let raw = g.input("raw", DataType::Float32, static_shape([2, 2, 4]))?;
    let matrix = g.input("matrix", DataType::Float32, static_shape([2, 2, 2, 1]))?;
    let trace = g.input("trace", DataType::Float32, static_shape([2, 4, 2, 2, 1]))?;
    let counts = g.input("accepted", DataType::Int64, static_shape([2, 1]))?;
    let mut op = g.ops();
    let lo = op.onnx("GreaterOrEqual", &[(&counts).into(), Input::I64(0)], &[])?;
    let hi = op.onnx("LessOrEqual", &[(&counts).into(), Input::I64(4)], &[])?;
    let valid = op.onnx("And", &[(&lo).into(), (&hi).into()], &[])?;
    let cut = op.onnx(
        "Where",
        &[(&valid).into(), (&counts).into(), Input::I64(0)],
        &[],
    )?;
    let initial = op.reshape_to(&matrix, &[2, 1, 2, 2, 1])?;
    let states = op.onnx(
        "Concat",
        &[(&initial).into(), (&trace).into()],
        &[("axis", Attribute::Int(1))],
    )?;
    let batch = [("batch_dims", Attribute::Int(1))];
    let selected = op.onnx("GatherND", &[(&states).into(), (&cut).into()], &batch)?;
    let samples = op.onnx(
        "Concat",
        &[(&history).into(), (&raw).into()],
        &[("axis", Attribute::Int(2))],
    )?;
    let samples = op.transpose(&samples, &[0, 2, 1])?;
    let offsets = op.onnx("Add", &[(&cut).into(), Input::Ints(&[0, 1, 2, 3])], &[])?;
    let offsets = op.reshape_to(&offsets, &[2, 4, 1])?;
    let window = op.onnx("GatherND", &[(&samples).into(), (&offsets).into()], &batch)?;
    let suffix = op.transpose(&window, &[0, 2, 1])?;
    g.output("valid", &valid)?;
    g.output("selected_history", &suffix)?;
    g.output("selected_matrix", &selected)?;
    Ok(g.finish_component()?.into_parts().0)
}

fn save(dir: &Path, name: &str, graph: Graph) -> Result<InferenceSession> {
    let path = dir.join(format!("{name}.onnx"));
    fs::write(&path, encode_model(&Model::new(&graph))?)?;
    Ok(InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .model_bytes(fs::read(path)?)
        .build()?)
}

// Both rows return identical readouts and terminal carries. The first
// writes and then cancels a component orthogonal to every query. Only a
// cut before the cancellation makes it observable to a later query.
fn witness(
    verify: &mut InferenceSession,
    select: &mut InferenceSession,
    step: &mut InferenceSession,
) -> Result<()> {
    let ones = Tensor::from_f32(&[2, 2, 4], &[1.; 16])?;
    let q = Tensor::from_f32(&[2, 4, 2], &[0., 1.].repeat(8))?;
    let mut updates = [0.; 16];
    updates[0] = 1.;
    updates[4] = -1.;
    let k = Tensor::from_f32(&[2, 4, 2], &updates)?;
    let gate = Tensor::zeros(DataType::Float32, vec![2, 4, 2])?;
    let initial = Tensor::zeros(DataType::Float32, vec![2, 2, 2, 1])?;
    let block = verify.run(&[
        ("raw", &ones),
        ("q", &q),
        ("k", &k),
        ("decay", &gate),
        ("history", &ones),
        ("matrix", &initial),
    ])?;
    for value in &block[..3] {
        let bytes = value.as_bytes();
        let (a, b) = bytes.split_at(bytes.len() / 2);
        assert_eq!(a, b);
    }
    let cut = Tensor::from_i64(&[2, 1], &[2, 2])?;
    let selected = select.run(&[
        ("history", &ones),
        ("raw", &ones),
        ("matrix", &initial),
        ("trace", &block[3]),
        ("accepted", &cut),
    ])?;
    assert_eq!(selected[0].as_bytes(), [1, 1]);
    let raw = Tensor::from_f32(&[2, 2, 1], &[1.; 4])?;
    let read = Tensor::from_f32(&[2, 1, 2], &[1., 0., 1., 0.])?;
    let zero = Tensor::zeros(DataType::Float32, vec![2, 1, 2])?;
    let next = step.run(&[
        ("raw", &raw),
        ("q", &read),
        ("k", &zero),
        ("decay", &zero),
        ("history", &selected[1]),
        ("matrix", &selected[2]),
    ])?;
    assert_eq!(next[0].to_vec_f32(), [0.75, 0.75, 0., 0.]);
    Ok(())
}

fn generate(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut verify = save(dir, "verify", transition(true)?)?;
    let mut step = save(dir, "step", transition(false)?)?;
    let mut select = save(dir, "select", selector()?)?;
    witness(&mut verify, &mut select, &mut step)?;
    let data = |dims: &[usize], seed: usize| {
        let values: Vec<_> = (0..dims.iter().product())
            .map(|i| ((i * 7 + seed) % 19) as f32 * 0.25 - 2.)
            .collect();
        Tensor::from_f32(dims, &values)
    };
    let raw = data(&[2, 2, 4], 1)?;
    let q = data(&[2, 4, 2], 2)?;
    let k = data(&[2, 4, 2], 3)?;
    let decay = Tensor::from_f32(&[2, 4, 2], &[-0.25, -0.5].repeat(8))?;
    let history = data(&[2, 2, 4], 4)?;
    let matrix = data(&[2, 2, 2, 1], 5)?;
    let block = verify.run(&[
        ("raw", &raw),
        ("q", &q),
        ("k", &k),
        ("decay", &decay),
        ("history", &history),
        ("matrix", &matrix),
    ])?;
    // Independent fallback when no trajectory is requested. Keep every
    // one-step pair here solely to compare arbitrary per-row selections.
    let mut replay = vec![(history.clone(), matrix.clone())];
    for t in 0..4 {
        let samples = raw.to_vec_f32();
        let samples = Tensor::from_f32(
            &[2, 2, 1],
            &[samples[t], samples[4 + t], samples[8 + t], samples[12 + t]],
        )?;
        let row = |value: &Tensor| {
            let x = value.to_vec_f32();
            let i = 2 * t;
            Tensor::from_f32(&[2, 1, 2], &[x[i], x[i + 1], x[i + 8], x[i + 9]])
        };
        let (past, state) = &replay[t];
        let outputs = step.run(&[
            ("raw", &samples),
            ("q", &row(&q)?),
            ("k", &row(&k)?),
            ("decay", &row(&decay)?),
            ("history", past),
            ("matrix", state),
        ])?;
        replay.push((outputs[1].clone(), outputs[2].clone()));
    }
    let cuts = (0..=4).flat_map(|a| (0..=4).map(move |b| [a, b]));
    for counts in cuts.chain([[-1, 5], [i64::MIN, i64::MAX], [3, -1]]) {
        let accepted = Tensor::from_i64(&[2, 1], &counts)?;
        let selected = select.run(&[
            ("history", &history),
            ("raw", &raw),
            ("matrix", &matrix),
            ("trace", &block[3]),
            ("accepted", &accepted),
        ])?;
        let valid = selected[0].as_bytes();
        assert_eq!(valid, counts.map(|n| u8::from((0..=4).contains(&n))));
        for (row, &count) in counts.iter().enumerate() {
            let index = if valid[row] == 1 { count as usize } else { 0 };
            let (h, m) = &replay[index];
            for (actual, expected) in [(&selected[1], h), (&selected[2], m)] {
                let bytes = expected.as_bytes().len() / 2;
                let range = row * bytes..(row + 1) * bytes;
                assert_eq!(
                    &actual.as_bytes()[range.clone()],
                    &expected.as_bytes()[range],
                    "row {row}, cut {count}"
                );
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("provide an output directory")?,
    );
    generate(&path)
}

#[test]
fn standard_trajectories_match_prefix_replay() -> Result<()> {
    generate(tempfile::tempdir()?.path())
}
