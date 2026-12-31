//! Optional timing for the numerical replay fixtures. No source executable
//! or device binding survives into the ONNX reload arm.
use super::*;
use std::time::{Duration, Instant};

pub(super) fn runs() -> Option<usize> {
    let n = std::env::var_os("NXRT_DRIFT_REPLAY_RUNS")?;
    let n: usize = n
        .to_str()
        .unwrap()
        .parse()
        .expect("positive replay run count");
    assert!((1..=10000).contains(&n));
    Some(n)
}

pub(super) struct Trial {
    exe: Executable,
    status: GraphIndexStatus,
    data: Vec<Vec<f32>>,
    inputs: Vec<usize>,
    ids: Vec<usize>,
    compile_time: Duration,
    first_run: Duration,
}

impl Trial {
    pub(super) fn compile(
        device: &Device,
        g: &Graph,
        limit: usize,
        feeds: &[&[u8]],
        call: &str,
    ) -> anyhow::Result<Option<Self>> {
        let started = Instant::now();
        let (exe, status, bindings, rows) = compile_graph(&|_| false, device, g, limit, &[], None)?;
        let compile_time = started.elapsed();
        if matches!(call, "AffineProjection" | "AffineEmbedding") {
            return Ok(None);
        }
        assert!(rows.is_empty());
        // Bind each logical slot and byte range afresh. Disabled projections
        // may expose different physical operands. Preserve packed bits.
        if feeds.is_empty() {
            assert!(
                g.inputs()
                    .iter()
                    .all(|&id| g.value(id).dtype() == DataType::Float32)
            );
        } else {
            assert_eq!(feeds.len(), g.inputs().len());
        }
        let mut data = bindings
            .iter()
            .map(|(slot, bytes)| {
                assert_eq!(bytes.start % 4, 0);
                assert_eq!(bytes.end % 4, 0);
                if feeds.is_empty() {
                    (bytes.start / 4..bytes.end / 4)
                        .map(|i| (((i + slot * 3) % 19) as f32 - 9.) / 32.)
                        .collect::<Vec<_>>()
                } else {
                    feeds[*slot][bytes.clone()]
                        .chunks_exact(4)
                        .map(|word| f32::from_ne_bytes(word.try_into().unwrap()))
                        .collect()
                }
            })
            .collect::<Vec<_>>();
        let first = data.len();
        assert_eq!(
            exe.outputs.len(),
            g.outputs().len() + usize::from(status.checked)
        );
        assert!(!exe.outputs.is_empty());
        data.extend(exe.outputs.iter().map(|t| vec![f32::NAN; t.bytes / 4]));
        let inputs = (0..first).collect::<Vec<_>>();
        let ids = (first..data.len()).collect::<Vec<_>>();
        let mut trial = Self {
            exe,
            status,
            data,
            inputs,
            ids,
            compile_time,
            first_run: Duration::ZERO,
        };
        trial.first_run = trial.run()?;
        Ok(Some(trial))
    }

    pub(super) fn results(&self) -> &[Vec<f32>] {
        &self.data[self.inputs.len()..self.data.len() - usize::from(self.status.checked)]
    }

    fn run(&mut self) -> anyhow::Result<Duration> {
        for id in &self.ids {
            self.data[*id].fill(f32::NAN);
        }
        let time = crate::drift::tests::decoder_block::host_run_elapsed(
            &self.exe,
            &mut self.data,
            &self.inputs,
            &self.ids,
        )?;
        if self.status.checked {
            assert!(self.status.tensor_scatter_inputs.is_empty());
            let flag = self.data.last().unwrap();
            assert_eq!(flag.len(), 1);
            self.status.validate(&flag[0].to_ne_bytes(), &[])?;
        }
        Ok(time)
    }
}

pub(super) fn measure(
    g: &Graph,
    call: &str,
    rule: &str,
    baseline: &[Vec<f32>],
    runs: usize,
    active: &mut Trial,
    disabled: Option<&mut Trial>,
) -> anyhow::Result<()> {
    let mut arms = vec![("enabled", active, Vec::with_capacity(runs))];
    if let Some(off) = disabled {
        arms.push(("disabled", off, Vec::with_capacity(runs)));
    } else {
        arms[0].0 = "reload";
    }
    for iteration in 0..runs + 5 {
        for (name, trial, samples) in &mut arms {
            let elapsed = trial.run()?;
            compare(g, call, name, baseline, trial.results());
            if iteration >= 5 {
                samples.push(elapsed.as_nanos());
            }
        }
        arms.reverse();
    }
    for (name, trial, mut samples) in arms {
        samples.sort_unstable();
        let median = (samples[(runs - 1) / 2] + samples[runs / 2]) / 2;
        eprintln!(
            "drift-replay-ns {call} {rule} {name} {runs} {} {} {median} {}",
            trial.compile_time.as_nanos(),
            trial.first_run.as_nanos(),
            samples[(runs * 95).div_ceil(100) - 1]
        );
    }
    Ok(())
}
