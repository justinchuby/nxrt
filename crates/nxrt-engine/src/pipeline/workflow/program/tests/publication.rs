use super::*;
use std::cell::Cell;
const DOCUMENT: &str = r#"
schema_version: v3
programs:
  duplex:
    publication: provisional_revisions
    inputs:
      x: {dtype: float32, shape: [1, 2, 1]}
    constants:
      empty: {dtype: float32, shape: [1, 2, 0], fill: 0.0}
    outputs:
      a: {dtype: float32, shape: [1, 2, samples], family: revisions, protocol: org.example.chunks@1}
      b: {dtype: float32, shape: [1, 2, samples], family: revisions, protocol: org.example.chunks@1}
    body:
      - emit: {output: a, value: empty}
      - emit: {output: b, value: empty}
      - emit: {output: a, value: x, mode: append, axis: 2}
      - emit: {output: b, value: x, mode: append, axis: 2}
      - emit: {output: a, mode: finalize}
      - emit: {output: b, mode: finalize}
interfaces:
  listen:
    program: duplex
    contract: pkg.nxrt.audio@1
    parameters: {output: a, channels: 2, sample_rate_hz: 48000, delivery: streaming, container: raw, encoding: pcm_s16_le, prevent_clipping: true}
"#;
const ROOM: Budget = Budget {
    events: 6,
    ..BUDGET
};
fn pair(doc: &str) -> Result<ProgramRuntime> {
    ProgramRuntime::bind(
        parse(doc, Limits::default())?,
        Names::new(),
        graph("Add")?.host_tensor_allocator()?,
    )
}
fn inputs() -> Result<Names<Tensor>> {
    Ok(Names::from([(
        "x".into(),
        Tensor::from_f32(&[1, 2, 1], &[1., 0.5])?,
    )]))
}
#[derive(Default)]
struct Sink {
    last: u64,
    pending: Names<usize>,
    baseline: Names<usize>,
    terminals: Vec<(u64, bool)>,
    refuse: bool,
    cancel: std::rc::Rc<Cell<bool>>,
    cancel_last: bool,
}
impl RevisionSink for Sink {
    fn begin(&mut self, id: RevisionId) -> Result<()> {
        ensure!(
            id.transaction > self.last && id.lineage == 7,
            "use a fresh transaction on lineage 7"
        );
        self.last = id.transaction;
        assert!(self.pending.is_empty());
        Ok(())
    }
    fn stage(&mut self, u: Update<'_>) -> Result<()> {
        assert_eq!(u.id, tx(self.last));
        let next = self.pending.entry(u.stream.into()).or_default();
        assert_eq!(*next, u.sequence);
        *next += 1;
        assert_eq!(u.value.is_none(), u.mode == Mode::Finalize);
        if u.mode == Mode::Append {
            assert_eq!(u.axis, Some(2));
        }
        if u.stream == "b" && u.mode == Mode::Finalize {
            ensure!(!self.refuse, "consumer refused final update");
            if self.cancel_last {
                self.cancel.set(true);
            }
        }
        Ok(())
    }
    fn commit(&mut self, id: RevisionId) {
        self.baseline = std::mem::take(&mut self.pending);
        self.terminals.push((id.transaction, true));
    }
    fn abort(&mut self, id: RevisionId) {
        self.pending.clear();
        self.terminals.push((id.transaction, false));
    }
}
fn tx(transaction: u64) -> RevisionId {
    RevisionId {
        transaction,
        lineage: 7,
    }
}

#[test]
fn atomic_streams() -> Result<()> {
    let mut rt = pair(DOCUMENT)?;
    let mut sink = Sink::default();
    let flag = sink.cancel.clone();
    let cancelled = || flag.get();
    assert!(rt.run("duplex", inputs()?, ROOM, &cancelled).is_err());
    let audio = rt.audio("listen")?;
    let out = rt.run_revising("duplex", inputs()?, ROOM, &cancelled, tx(1), &mut sink)?;
    let bytes = audio.encode(2, &out.values["a"].to_vec_f32(), 4)?;
    assert_eq!(
        bytes,
        [30719i16.to_le_bytes(), 15360i16.to_le_bytes()].concat()
    );
    assert_eq!(
        sink.baseline,
        Names::from([("a".into(), 3), ("b".into(), 3)])
    );
    let baseline = sink.baseline.clone();
    for n in 1..=4 {
        sink.refuse = n == 2;
        sink.cancel_last = n == 3;
        flag.set(false);
        let budget = if n == 4 {
            Budget { events: 5, ..ROOM }
        } else {
            ROOM
        };
        assert!(
            rt.run_revising("duplex", inputs()?, budget, &cancelled, tx(n), &mut sink)
                .is_err()
        );
        assert_eq!(sink.baseline, baseline);
        assert!(sink.pending.is_empty());
    }
    rt.run_revising("duplex", inputs()?, ROOM, &cancelled, tx(5), &mut sink)?;
    assert_eq!(
        sink.terminals,
        [(1, true), (2, false), (3, false), (4, false), (5, true)]
    );
    Ok(())
}

#[test]
fn invalid_updates_and_zero_chunks() -> Result<()> {
    let mut sink = Sink::default();
    let final_b = "      - emit: {output: b, mode: finalize}";
    for (n, doc) in [
        DOCUMENT.replace(final_b, ""),
        DOCUMENT.replace(final_b, &format!("{final_b}\n{final_b}")),
        DOCUMENT.replace("output: a, value: empty", "output: a, value: x"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut rt = pair(&doc)?;
        assert!(
            rt.run_revising(
                "duplex",
                inputs()?,
                Budget { events: 10, ..ROOM },
                &|| false,
                tx(n as u64 + 1),
                &mut sink
            )
            .is_err()
        );
    }
    assert_eq!(sink.terminals, [(1, false), (2, false), (3, false)]);
    let zero = DOCUMENT
        .lines()
        .filter(|s| !s.contains("mode: append"))
        .collect::<Vec<_>>()
        .join("\n");
    let mut rt = pair(&zero)?;
    let out = rt.run_revising("duplex", inputs()?, ROOM, &|| false, tx(4), &mut sink)?;
    assert_eq!(&out.values["b"].shape[..], &[1, 2, 0]);
    Ok(())
}
