//! Export portable stream transitions for independent backend conformance.
use nxrt_ir::{DataType, Graph, static_shape};
use nxrt_loader::{Model, encode_model};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits},
    state::{
        HiddenStateSpec, RecurrentCell, RecurrentDirection, RecurrentInputs, RecurrentLayout,
        RecurrentOptions, StateNames, WindowSpec, WindowTail,
    },
};
use std::{error::Error, fs, num::NonZeroUsize, path::PathBuf};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn builder() -> GraphBuilder {
    GraphBuilder::new(Limits {
        max_nodes: 256,
        max_inline_bytes: 4096,
    })
}

fn recurrent(cell: RecurrentCell) -> Result<Graph> {
    let mut g = builder();
    let time = g.symbol("time")?;
    let x = g.input("x", DataType::Float32, vec![time, 3.into(), 2.into()])?;
    let lens = g.input("lens", DataType::Int32, static_shape([3]))?;
    let gates = match cell {
        RecurrentCell::Rnn => 1,
        RecurrentCell::Gru => 3,
        RecurrentCell::Lstm => 4,
    };
    let w = g.input("w", DataType::Float32, static_shape([1, gates * 2, 2]))?;
    let r = g.input("r", DataType::Float32, static_shape([1, gates * 2, 2]))?;
    let b = g.input("b", DataType::Float32, static_shape([1, gates * 4]))?;
    let state = g.hidden_state_input(
        "carry",
        HiddenStateSpec {
            cell,
            batch: 3.into(),
            width: NonZeroUsize::new(2).unwrap(),
            dtype: DataType::Float32,
            layout: RecurrentLayout::TimeMajor,
        },
    )?;
    let step = g.ops().recurrent(
        RecurrentInputs {
            sequence: &x,
            input_weights: &w,
            recurrent_weights: &r,
            bias: Some(&b),
            sequence_lens: Some(&lens),
            peepholes: None,
        },
        &state,
        RecurrentOptions {
            direction: RecurrentDirection::Forward,
            sequence_output: cell != RecurrentCell::Gru,
            attributes: &[],
        },
    )?;
    if let Some(sequence) = step.sequence {
        g.output("sequence", &sequence)?;
    }
    g.hidden_state_output("successor", &step.next)?;
    let graph = g.finish()?;
    let input = *graph.inputs().last().unwrap();
    let output = *graph.outputs().last().unwrap();
    let mut export = nxrt_ir::state::NativeStateGraph::new(graph, &[])?.lower()?;
    // Give the projected fields the names used by the ONNX reference cases.
    for (id, prefix) in [(input, ""), (output, "next_")] {
        let spec = export.plan.schema().bundle_spec(id).unwrap();
        for (&port, field) in export.bundle_ports[&id].iter().zip(&spec.fields) {
            export
                .graph
                .value_mut(port)
                .set_name(Some(format!("{prefix}{}", field.name)));
        }
    }
    Ok(export.graph)
}

fn window(tail: WindowTail) -> Result<Graph> {
    let mut g = builder();
    let time = g.symbol("samples")?;
    let audio = g.input("audio", DataType::Float32, vec![time])?;
    let end = g.input("end", DataType::Bool, vec![])?;
    let state = g.window_state_input(
        StateNames {
            group: "framing",
            input: "state",
            output: "next",
        },
        WindowSpec {
            width: NonZeroUsize::new(4).unwrap(),
            hop: NonZeroUsize::new(2).unwrap(),
            tail,
        },
    )?;
    let step = g.ops().window_push(&audio, &state, &end)?;
    g.output("frames", &step.frames)?;
    g.output("origins", &step.origins)?;
    g.output("accepted", &step.accepted)?;
    g.window_state_output(&state, &step.next)?;
    Ok(g.finish_component()?.into_parts().0)
}

fn main() -> Result<()> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("usage: state_stream OUTPUT_DIR")?,
    );
    fs::create_dir_all(&dir)?;
    for (name, graph) in [
        ("rnn", recurrent(RecurrentCell::Rnn)?),
        ("gru", recurrent(RecurrentCell::Gru)?),
        ("lstm", recurrent(RecurrentCell::Lstm)?),
        ("window_drop", window(WindowTail::Drop)?),
        ("window_pad", window(WindowTail::ZeroPad)?),
    ] {
        fs::write(
            dir.join(format!("{name}.onnx")),
            encode_model(&Model::new(&graph))?,
        )?;
    }
    Ok(())
}
