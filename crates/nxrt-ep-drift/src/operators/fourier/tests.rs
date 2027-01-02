use super::*;

struct Recorder {
    threads: u32,
    bytes: u32,
    stages: Vec<Option<[u32; 3]>>,
}

impl FourierBuilder for Recorder {
    type Wire = usize;
    fn local_fft_threads(&self, length: i32) -> Result<Option<u32>> {
        Ok(workgroup::threads(length, self.threads, self.bytes))
    }
    fn table(&mut self, _shape: [i32; 4], _data: &[f32]) -> Result<usize> {
        Ok(0)
    }
    fn dispatch(
        &mut self,
        _inputs: &[(&CStr, usize)],
        _count: i32,
        _grid: [i32; 3],
        group: Option<[u32; 3]>,
        _source: &str,
    ) -> Result<usize> {
        self.stages.push(group);
        Ok(self.stages.len())
    }
}

fn record(length: usize, mode: DftMode, threads: u32, bytes: u32) -> Recorder {
    let geometry = Transform {
        outer: 3,
        inner: 2,
        signal_length: length,
        components: 2,
        length,
    }
    .geometry(mode)
    .unwrap();
    let (twiddles, tables) = coefficients(length, geometry[7] as usize, mode);
    let mut recorder = Recorder {
        threads,
        bytes,
        stages: Vec::new(),
    };
    emit(
        &mut recorder,
        0,
        None,
        (geometry, [0; 3]),
        mode,
        &twiddles,
        &tables,
    )
    .unwrap();
    recorder
}

#[test]
fn cooperative_fft_replaces_only_the_butterfly_dispatches() {
    for mode in [DftMode::Forward, DftMode::Inverse] {
        let fast = record(2048, mode, 256, 16384);
        assert_eq!(fast.stages, [None, Some([256, 1, 1]), None]);
        for (threads, bytes) in [(255, 16384), (256, 16383), (0, 0)] {
            let fallback = record(2048, mode, threads, bytes);
            assert_eq!(fallback.stages.len(), 13);
            assert!(fallback.stages.iter().all(Option::is_none));
        }
    }
}

#[test]
fn bluestein_cooperates_on_both_convolution_transforms() {
    let fast = record(257, DftMode::Forward, 256, 8192);
    assert_eq!(
        fast.stages,
        [None, Some([256, 1, 1]), None, Some([256, 1, 1]), None]
    );
    let fallback = record(257, DftMode::Forward, 256, 8191);
    assert_eq!(fallback.stages.len(), 23);
    assert!(fallback.stages.iter().all(Option::is_none));
}
