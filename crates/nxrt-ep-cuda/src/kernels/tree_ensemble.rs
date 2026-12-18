//! Device-resident FP32 traversal for ONNX ML TreeEnsemble-5.

use std::sync::Arc;

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ep_ops::tree_ensemble::{Branch, Compare, Forest};
use nxrt_ir::{DataType, DeviceId, Node, Shape};
use nxrt_memory_api::MemoryRole;

use crate::error::driver_err;
use crate::runtime::{CudaRuntime, NativeDeviceAllocation, cuptr};

const SOURCE: &str = r#"
extern "C" __global__ void tree_ensemble(
    const float* input, float* output, const unsigned int* program,
    unsigned long long lanes, unsigned long long features, unsigned long long targets) {
  const unsigned int roots = program[0], aggregate = program[1];
  const unsigned int* root_ids = program + 5;
  const unsigned int* splits = program + program[2];
  const unsigned int* leaves = program + program[3];
  const unsigned int* members = program + program[4];
  for (auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < lanes; i += (unsigned long long)gridDim.x * blockDim.x) {
    const auto row = i / targets;
    const auto target = i % targets;
    const float* sample = features == 0 ? input : input + row * features;
    float result = aggregate == 2 ? 3.402823466e+38F
                 : aggregate == 3 ? -3.402823466e+38F : 0.0F;
    for (unsigned int t = 0; t < roots; ++t) {
      unsigned int id = root_ids[t];
      unsigned int leaf;
      while (true) {
        const unsigned int* split = splits + 8ull * id;
        const unsigned int flags = split[3];
        if (flags == 3u && split[4] == split[5]) { leaf = split[4]; break; }
        const float x = sample[split[0]];
        const float threshold = __uint_as_float(split[6]);
        bool take;
        if ((__float_as_uint(x) & 0x7fffffffu) > 0x7f800000u) {
          take = split[2] != 0;
        } else {
          switch (split[1]) {
            case 0: take = x <= threshold; break;
            case 1: take = x < threshold; break;
            case 2: take = x >= threshold; break;
            case 3: take = x > threshold; break;
            case 4: take = x == threshold; break;
            case 5: take = x != threshold; break;
            default:
              take = false;
              for (unsigned int j = 0; j < split[7]; ++j) {
                if (x == __uint_as_float(members[split[6] + j])) { take = true; break; }
              }
              break;
          }
        }
        id = split[take ? 4 : 5];
        if (flags & (take ? 1u : 2u)) { leaf = id; break; }
      }
      if (leaves[2ull * leaf] == target) {
        const float weight = __uint_as_float(leaves[2ull * leaf + 1]);
        if (aggregate == 0) result = (float)((double)result + (double)weight / (double)roots);
        else if (aggregate == 1) result += weight;
        else if (aggregate == 2 && weight < result) result = weight;
        else if (aggregate == 3 && weight > result) result = weight;
      }
    }
    output[i] = result;
  }
}
"#;

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("CUDA TreeEnsemble: {detail}"))
}

fn word(value: usize) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| invalid("tree index or table offset is too large; split the ensemble"))
}

fn parse(node: &Node) -> Result<Forest> {
    let forest = Forest::parse(node)?;
    if forest.dtype() != DataType::Float32 {
        return Err(invalid(
            "device traversal currently requires Float32 tree weights and feature tensors",
        ));
    }
    if forest
        .splits()
        .iter()
        .any(|split| u32::try_from(split.feature).is_err())
    {
        return Err(invalid(
            "split feature IDs must fit the CUDA program's 32-bit indices",
        ));
    }
    Ok(forest)
}

fn required_features(forest: &Forest) -> usize {
    forest
        .postorder()
        .filter_map(|(_, split)| {
            if matches!((split.yes, split.no), (Branch::Leaf(a), Branch::Leaf(b)) if a == b) {
                None
            } else {
                Some(split.feature.saturating_add(1))
            }
        })
        .max()
        .unwrap_or(0)
}

fn encode(forest: &Forest) -> Result<Vec<u8>> {
    let mut program = vec![
        word(forest.roots().len())?,
        forest.aggregate_function() as u32,
        0,
        0,
        0,
    ];
    for &root in forest.roots() {
        program.push(word(root)?);
    }
    program[2] = word(program.len())?;
    let branch = |branch| -> Result<(u32, bool)> {
        match branch {
            Branch::Interior(index) => Ok((word(index)?, false)),
            Branch::Leaf(index) => Ok((word(index)?, true)),
        }
    };
    let mut membership = Vec::new();
    for split in forest.splits() {
        let (yes, yes_leaf) = branch(split.yes)?;
        let (no, no_leaf) = branch(split.no)?;
        let (mode, threshold, count) = match &split.compare {
            Compare::Threshold(mode, threshold) => {
                (u32::from(*mode), (*threshold as f32).to_bits(), 0)
            }
            Compare::Membership(values) => {
                let offset = word(membership.len())?;
                membership.extend(values.iter().map(|&v| (v as f32).to_bits()));
                (6, offset, word(values.len())?)
            }
        };
        program.extend([
            word(split.feature)?,
            mode,
            u32::from(split.missing),
            u32::from(yes_leaf) | (u32::from(no_leaf) << 1),
            yes,
            no,
            threshold,
            count,
        ]);
    }
    program[3] = word(program.len())?;
    for &(target, weight) in forest.leaves() {
        program.extend([word(target)?, (weight as f32).to_bits()]);
    }
    program[4] = word(program.len())?;
    let _ = word(program.len().saturating_add(membership.len()))?;
    program.extend(membership);
    Ok(program.into_iter().flat_map(u32::to_le_bytes).collect())
}

pub struct TreeEnsembleFactory(pub Arc<CudaRuntime>);

impl KernelFactory for TreeEnsembleFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        let forest = match parse(node) {
            Ok(forest) => forest,
            Err(error) => return Some(error.to_string()),
        };
        if dtypes != [DataType::Float32] {
            return Some("CUDA TreeEnsemble requires one Float32 input".into());
        }
        if let [shape] = shapes
            && !shape.is_empty()
            && (shape.len() != 2
                || shape[1]
                    .as_static()
                    .is_some_and(|width| width < required_features(&forest)))
        {
            return Some("CUDA TreeEnsemble requires rank-two [batch, features] and all referenced feature columns".into());
        }
        None
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let forest = parse(node)?;
        let bytes = encode(&forest)?;
        let table = NativeDeviceAllocation::allocate(
            &self.0,
            bytes.len(),
            MemoryRole::Workspace { step_scoped: false },
        )?;
        // SAFETY: the retained device storage covers the immutable table and
        // the host bytes live through the synchronous transfer.
        unsafe { self.0.htod(&bytes, table.ptr()) }?;
        Ok(Box::new(Traversal {
            runtime: self.0.clone(),
            table,
            targets: forest.targets(),
            required_features: required_features(&forest),
        }))
    }
}

struct Traversal {
    runtime: Arc<CudaRuntime>,
    table: NativeDeviceAllocation,
    targets: usize,
    required_features: usize,
}

impl Kernel for Traversal {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        nxrt_ep_api::CaptureSupport::unsupported(
            "CUDA TreeEnsemble uses synchronized device traversal",
        )
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([x], [y]) = (inputs, outputs) else {
            return Err(invalid("bind one input and one output"));
        };
        let &[batch, features] = x.shape else {
            return Err(invalid("input must be rank two [batch, features]"));
        };
        let device = DeviceId::cuda(self.runtime.ordinal());
        if features < self.required_features
            || y.shape != [batch, self.targets]
            || x.dtype != DataType::Float32
            || y.dtype != DataType::Float32
            || x.device != device
            || y.device != device
            || x.is_absent()
            || y.is_absent()
            || !x.is_contiguous()
            || !y.is_contiguous()
        {
            return Err(invalid(format_args!(
                "bind contiguous Float32 [batch, features] and [batch, {}] on {device:?} with at least {} features",
                self.targets, self.required_features
            )));
        }
        x.validate()?;
        let lanes = y.validate()? as u64;
        if lanes == 0 {
            return Ok(());
        }
        let src = x.data_ptr::<f32>();
        let dst = y.data_ptr_mut::<f32>();
        let overlap = !x.shape.contains(&0)
            && if src.addr() <= dst.addr() {
                dst.addr() - src.addr() < x.byte_size()
            } else {
                src.addr() - dst.addr() < y.byte_size()
            };
        if overlap || !src.is_aligned() || !dst.is_aligned() {
            return Err(invalid(
                "input and output must use disjoint, Float32-aligned storage",
            ));
        }
        if self.runtime.is_capturing()? {
            return Err(invalid(
                "device traversal currently requires eager execution",
            ));
        }
        let src = cuptr(src.cast());
        let dst = cuptr(dst.cast_const().cast());
        let table = self.table.ptr();
        let features = features as u64;
        let targets = self.targets as u64;
        let function = self
            .runtime
            .nvrtc_function("ml_tree_ensemble", SOURCE, "tree_ensemble")?;
        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&function);
        launch
            .arg(&src)
            .arg(&dst)
            .arg(&table)
            .arg(&lanes)
            .arg(&features)
            .arg(&targets);
        // SAFETY: the buffers are aligned, disjoint, validated and retained
        // through synchronization; parsing checked all tree/leaf references.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (lanes.div_ceil(128).min(65_535) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch CUDA TreeEnsemble", error))?;
        self.runtime.synchronize()
    }
}
