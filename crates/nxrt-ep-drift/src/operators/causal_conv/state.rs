//! Synchronous typed convolution. For one filter the store can derive any
//! successor from its input. A chain emits histories at the requested cut
//! because intermediate signals stay inside the executable.
use super::{DeviceGraph, OP, Spec, diagnostic, error, shader, shader_descriptor};
use crate::DriftProvider;
use nxrt_ep_api::{
    Result,
    state_region::{ConvDispatch, StateCompiler, StateKernel, StateSupport},
};
use nxrt_ir::state::ConvRegion;
use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

fn descriptor(
    r: &ConvRegion,
    shader_available: bool,
) -> std::result::Result<[i32; 10], &'static str> {
    if !shader_available {
        return Err("ML Drift backend lacks shader support, use a shader-capable backend");
    }
    let Some(length @ 1..) = r.length() else {
        return Err(
            "ML Drift needs a fixed positive chunk length, specialize the chunk or use tensor execution",
        );
    };
    let dims = Spec::gpu_geometry(
        r.batch(), r.channels(), length, r.kernel(), r.history(), r.dilation(),
    ).map_err(|_| {
        "ML Drift convolution exceeds signed GPU index capacity, reduce the chunk or filter size"
    })?;
    Ok(shader_descriptor(
        dims,
        r.has_bias(),
        true,
        0,
        r.silu(),
        true,
    ))
}

impl StateCompiler<ConvRegion> for DriftProvider {
    fn probe(&self, r: &ConvRegion) -> StateSupport {
        match descriptor(r, self.backend.builder_api.supports_shader()) {
            Ok(_) => StateSupport::Whole,
            Err(reason) => StateSupport::Decline(reason),
        }
    }

    fn compile(&self, r: &ConvRegion) -> Result<Box<dyn StateKernel<ConvRegion>>> {
        let api = &self.backend.builder_api;
        let descriptor = descriptor(r, api.supports_shader()).map_err(error)?;
        Ok(Box::new(Filter {
            descriptor,
            graph: DeviceGraph {
                handle: shader::compile(api, descriptor)?,
                backend: Arc::clone(&self.backend),
            },
            scratch: Mutex::default(),
        }))
    }
}

struct Filter {
    descriptor: [i32; 10],
    graph: DeviceGraph,
    // Only wrapped histories need staging. No write cursor or published state.
    scratch: Mutex<Vec<f32>>,
}

fn pack_history(call: &ConvDispatch<'_>, scratch: &mut Vec<f32>) -> Result<()> {
    let r = call.region();
    let count = r.batch() * r.channels() * r.history();
    scratch.clear();
    scratch.try_reserve_exact(count).map_err(|e| {
        error(format_args!(
            "cannot stage {count} FP32 history samples ({e}), reduce batch or filter size"
        ))
    })?;
    for row in call.rows() {
        for span in row.past {
            scratch.extend_from_slice(span);
        }
    }
    Ok(())
}

impl StateKernel<ConvRegion> for Filter {
    fn run(&self, call: &mut ConvDispatch<'_>) -> Result<Vec<f32>> {
        // StateKernel is callable directly, outside StateProgram's identity check.
        if descriptor(call.region(), true).map_err(error)? != self.descriptor {
            return Err(error(
                "chunk differs from the compiled filter, bind its original region",
            ));
        }
        let chunk = call.chunk();
        let mut scratch = None;
        let history = match call.contiguous_history() {
            Some(past) => past,
            None => {
                let guard = self
                    .scratch
                    .lock()
                    .map_err(|_| error("history lock was poisoned, recompile the filter"))?;
                let buffer = scratch.insert(guard);
                pack_history(call, buffer)?;
                buffer.as_slice()
            }
        };
        // Keep size checks and port binding together at the FFI boundary.
        if history.len()
            != call.region().batch() * call.region().channels() * call.region().history()
        {
            return Err(error("incomplete history staging, discard this candidate"));
        }
        let mut inputs = [std::ptr::null::<c_void>(); 4];
        let mut ports = 0;
        for data in [
            Some(chunk.input),
            Some(chunk.weights),
            chunk.bias,
            (!history.is_empty()).then_some(history),
        ]
        .into_iter()
        .flatten()
        {
            inputs[ports] = data.as_ptr().cast();
            ports += 1;
        }
        let mut output = vec![0f32; chunk.input.len()];
        let mut message = [0; 1024];
        // SAFETY: binding validates all dense FP32 lengths and optional ports.
        // The matching descriptor fixes those same port sizes and order. The
        // exclusive output and all borrows (including scratch) outlive the run.
        let status = unsafe {
            self.graph.handle.run(
                &inputs[..ports],
                &[output.as_mut_ptr().cast()],
                &mut message,
            )
        };
        if let Some(mut scratch) = scratch {
            scratch.clear();
        }
        if status != 0 {
            return Err(diagnostic(OP, &message));
        }
        Ok(output)
    }
}

mod chain;

#[cfg(test)]
mod tests;
