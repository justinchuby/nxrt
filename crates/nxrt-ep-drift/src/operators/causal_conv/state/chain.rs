//! Compile the whole chain in one builder. Only the last signal and one
//! chronological successor per nonempty history cross the output boundary.
use super::*;
use crate::drift::{
    Device,
    builder::{Scalar, Tensor},
};
use nxrt_ep_api::state_region::{ConvChainDispatch, ConvChainOutput};
use nxrt_ir::state::ConvChainRegion;

fn check(region: &ConvChainRegion, shaders: bool) -> std::result::Result<(), &'static str> {
    if region.stages().len() < 2 {
        return Err("use the standalone shader for a single filter");
    }
    for stage in region.stages() {
        descriptor(stage, shaders)?;
    }
    Ok(())
}

impl StateCompiler<ConvChainRegion> for DriftProvider {
    fn probe(&self, region: &ConvChainRegion) -> StateSupport {
        match check(region, self.backend.builder_api.supports_shader()) {
            Ok(()) => StateSupport::Whole,
            Err(reason) => StateSupport::Decline(reason),
        }
    }

    fn compile(&self, region: &ConvChainRegion) -> Result<Box<dyn StateKernel<ConvChainRegion>>> {
        check(region, self.backend.builder_api.supports_shader()).map_err(error)?;
        let stages = region
            .stages()
            .iter()
            .map(|r| descriptor(r, true).map_err(error))
            .collect::<Result<Vec<_>>>()?;
        let device = Device::open_device(self.backend.primitive_api.clone(), 0)?;
        let mut builder = device.builder()?;
        let flat = |n| Tensor::new([1, 1, 1, n], Scalar::F32);
        let [batch, channels, length, ..] = stages[0];
        let samples = batch * channels * length;
        let mut signal = builder.input(flat(samples)?)?;
        // H=0 has no history port. Omit the cut too if every H is zero.
        let cut = stages
            .iter()
            .any(|s| s[4] != 0)
            .then(|| builder.input(Tensor::new([1, 1, 1, 1], Scalar::I32)?))
            .transpose()?;
        let mut histories = Vec::new();
        for &[_, _, _, taps, history, dilation, bias, _, _, activation] in &stages {
            let weight = builder.input(flat(channels * taps)?)?;
            let bias = (bias != 0)
                .then(|| builder.input(flat(channels)?))
                .transpose()?;
            let words = batch * channels * history;
            let past = (words > 0)
                .then(|| builder.input(flat(words)?))
                .transpose()?;
            let mut inputs = vec![(c"x", &signal), (c"w", &weight)];
            if let Some(b) = &bias {
                inputs.push((c"bias", b));
            }
            let mut outputs = vec![(c"dst", flat(samples)?)];
            let present = if let Some(p) = &past {
                inputs.push((c"past", p));
                inputs.push((c"cut", cut.as_ref().expect("nonempty history has a cut")));
                outputs.push((c"present", flat(words)?));
                shader::HistoryOutput::Prefix
            } else {
                shader::HistoryOutput::None
            };
            let grid = crate::region::builder::word_grid(samples.max(words) as usize);
            let source = shader::convolution(
                [channels, length, taps, history, dilation],
                bias.is_some(),
                past.is_some(),
                activation == 1,
                present,
                false,
                None,
                None,
                grid,
            );
            // SAFETY: the IR proves a common signal shape, GPU geometry bounds
            // all flat ports and the shader checks both independent extents.
            let mut values = unsafe {
                builder.shader(
                    &source,
                    &inputs,
                    &outputs,
                    Some(grid.map(|d| d as u32)),
                    None,
                )
            }?
            .into_iter();
            signal = values.next().expect("shader signal");
            histories.extend(values);
        }
        let outputs = std::iter::once(signal).chain(histories).collect::<Vec<_>>();
        let graph = DeviceGraph {
            handle: builder.compile_host(&outputs)?,
            backend: Arc::clone(&self.backend),
        };
        Ok(Box::new(Chain {
            stages,
            graph,
            has_cut: cut.is_some(),
        }))
    }
}

struct Chain {
    stages: Vec<[i32; 10]>,
    graph: DeviceGraph,
    has_cut: bool,
}

impl StateKernel<ConvChainRegion> for Chain {
    fn run(&self, call: &mut ConvChainDispatch<'_>) -> Result<ConvChainOutput> {
        // Direct trait calls may bypass the session's identity check.
        let stages = call.region().stages();
        if stages.len() != self.stages.len()
            || stages
                .iter()
                .zip(&self.stages)
                .any(|(stage, compiled)| descriptor(stage, true).as_ref() != Ok(compiled))
        {
            return Err(error(
                "chain differs from the compiled filters, bind the original region",
            ));
        }
        let mut signal = vec![0f32; call.input().len()];
        let mut histories = Vec::with_capacity(stages.len());
        let mut inputs = vec![call.input().as_ptr().cast::<c_void>()];
        let mut outputs = vec![signal.as_mut_ptr().cast::<c_void>()];
        let cut = call.accepted() as i32;
        if self.has_cut {
            inputs.push(std::ptr::from_ref(&cut).cast());
        }
        for stage in call.operands() {
            inputs.push(stage.weights.as_ptr().cast());
            if let Some(bias) = stage.bias {
                inputs.push(bias.as_ptr().cast());
            }
            let mut next = vec![0f32; stage.history.len()];
            if !next.is_empty() {
                inputs.push(stage.history.as_ptr().cast());
                outputs.push(next.as_mut_ptr().cast());
            }
            histories.push(next);
        }
        let mut message = [0; 1024];
        // SAFETY: binding checked B,C,L,K,H, bias and cut for the complete
        // ordered sequence. The matching descriptors fix those exact ports.
        // Empty histories are omitted on both sides. All source borrows, the
        // cut and distinct writable buffers live until synchronous return.
        let status = unsafe { self.graph.handle.run(&inputs, &outputs, &mut message) };
        if status != 0 {
            return Err(diagnostic("run causal convolution chain", &message));
        }
        Ok(ConvChainOutput { signal, histories })
    }
}
