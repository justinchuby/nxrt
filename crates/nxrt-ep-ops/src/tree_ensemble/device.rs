//! Shared tree program and binding contract for device traversals.

use nxrt_ep_api::{Result, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, Node, Shape};

use super::{Branch, Compare, Forest, PostTransform, invalid};

pub const TRAVERSAL: &str = include_str!("traversal.h");

macro_rules! traversal_source {
    ($($prefix:expr),+ $(,)?) => {
        concat!(
            $($prefix,)+
            include_str!("cuda_hip_start.h"),
            "\n",
            include_str!("../score_transform/probit.h"),
            "\n",
            include_str!("traversal.h"),
            "\n  return result;\n}\n",
            include_str!("../score_transform/softmax.h"),
            "\n",
            include_str!("cuda_hip_dispatch.h"),
        )
    };
}

pub const CUDA_HIP_FLOAT_SOURCE: &str = traversal_source!("");
pub const CUDA_HIP_DOUBLE_SOURCE: &str = traversal_source!("#define NXRT_TREE_DOUBLE\n");
pub const CUDA_HIP_HALF_SOURCE: &str = traversal_source!(
    "#define NXRT_TREE_HALF\n",
    include_str!("../pack_f64_device.h"),
);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Precision {
    Half,
    Float,
    Double,
}

pub struct DeviceForest {
    forest: Forest,
    geometry: Geometry,
}

#[derive(Clone, Copy)]
pub struct Geometry {
    precision: Precision,
    targets: usize,
    required_features: usize,
    post_transform: PostTransform,
}

impl DeviceForest {
    pub fn parse(node: &Node) -> Result<Self> {
        let forest = Forest::parse(node)?;
        let precision = match forest.dtype() {
            DataType::Float16 => Precision::Half,
            DataType::Float32 => Precision::Float,
            DataType::Float64 => Precision::Double,
            _ => {
                return Err(invalid(
                    "GPU traversal requires Float16, Float32, or Float64 tree weights and features",
                ));
            }
        };
        if forest
            .splits
            .iter()
            .any(|split| u32::try_from(split.feature).is_err())
        {
            return Err(invalid(
                "split feature IDs must fit the GPU program's 32-bit indices",
            ));
        }
        let required_features = forest
            .postorder()
            .filter_map(|(_, split)| {
                if matches!((split.yes, split.no), (Branch::Leaf(a), Branch::Leaf(b)) if a == b) {
                    None
                } else {
                    Some(split.feature.saturating_add(1))
                }
            })
            .max()
            .unwrap_or(0);
        let geometry = Geometry {
            precision,
            targets: forest.targets,
            required_features,
            post_transform: forest.post_transform,
        };
        Ok(Self { forest, geometry })
    }

    pub fn geometry(&self) -> Geometry {
        self.geometry
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        Ok(self
            .encode_words()?
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect())
    }

    pub fn try_prescale_exact_average(&mut self) -> Result<()> {
        self.forest.try_prescale_exact_average()
    }

    pub fn post_transform(&self) -> PostTransform {
        self.forest.post_transform()
    }

    pub fn encode_words(&self) -> Result<Vec<u32>> {
        self.encode_program(None)
    }

    /// Keep Float32 predicates but encode averaged leaf votes as binary64 pairs.
    pub fn encode_wide_average_words(&self) -> Result<Vec<u32>> {
        if self.geometry.precision != Precision::Float
            || self.forest.aggregation() != super::Aggregation::Average
        {
            return Err(invalid(
                "wide average vote encoding requires a Float32 AVERAGE forest",
            ));
        }
        self.encode_program(Some(self.forest.roots.len() as f64))
    }

    fn encode_program(&self, average_divisor: Option<f64>) -> Result<Vec<u32>> {
        fn word(value: usize) -> Result<u32> {
            u32::try_from(value).map_err(|_| {
                invalid(
                    "tree index or table offset is too large for GPU traversal; split the ensemble",
                )
            })
        }
        let forest = &self.forest;
        let double = self.geometry.precision == Precision::Double;
        let bits = |value: f64| {
            if double {
                value.to_bits()
            } else {
                u64::from((value as f32).to_bits())
            }
        };
        let push_real = |words: &mut Vec<u32>, value| {
            let value = bits(value);
            words.push(value as u32);
            if double {
                words.push((value >> 32) as u32);
            }
        };
        let score_mode = forest.aggregate as u32
            | match forest.post_transform {
                PostTransform::None => 0,
                PostTransform::Softmax => 1 << 3,
                PostTransform::Logistic => 1 << 2,
                PostTransform::Probit => 1 << 4,
                PostTransform::SoftmaxZero => 1 << 5,
            };
        let mut program = vec![word(forest.roots.len())?, score_mode, 0, 0, 0];
        for &root in &forest.roots {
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
        for split in &forest.splits {
            let (yes, yes_leaf) = branch(split.yes)?;
            let (no, no_leaf) = branch(split.no)?;
            let (mode, threshold, count) = match &split.compare {
                Compare::Threshold(mode, threshold) => (u32::from(*mode), bits(*threshold), 0),
                Compare::Membership(values) => {
                    let offset = u64::from(word(membership.len())?);
                    for &value in values {
                        push_real(&mut membership, value);
                    }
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
                threshold as u32,
                count,
            ]);
            if double {
                program.push((threshold >> 32) as u32);
            }
        }
        program[3] = word(program.len())?;
        for &(target, weight) in &forest.leaves {
            program.push(word(target)?);
            if let Some(divisor) = average_divisor {
                let bits = (weight / divisor).to_bits();
                program.extend([bits as u32, (bits >> 32) as u32]);
            } else {
                push_real(&mut program, weight);
            }
        }
        program[4] = word(program.len())?;
        word(program.len().saturating_add(membership.len()))?;
        program.extend(membership);
        Ok(program)
    }
}

impl Geometry {
    pub fn dtype(self) -> DataType {
        match self.precision {
            Precision::Half => DataType::Float16,
            Precision::Float => DataType::Float32,
            Precision::Double => DataType::Float64,
        }
    }

    pub fn cuda_hip_source(self) -> &'static str {
        match self.precision {
            Precision::Half => CUDA_HIP_HALF_SOURCE,
            Precision::Float => CUDA_HIP_FLOAT_SOURCE,
            Precision::Double => CUDA_HIP_DOUBLE_SOURCE,
        }
    }

    pub fn targets(self) -> usize {
        self.targets
    }

    /// CUDA/HIP assign one thread per score, except when normalizing a whole row.
    pub fn traversal_work_items(self, lanes: u64) -> u64 {
        match self.post_transform {
            PostTransform::None | PostTransform::Logistic | PostTransform::Probit => lanes,
            PostTransform::Softmax | PostTransform::SoftmaxZero => lanes / self.targets as u64,
        }
    }

    pub fn admit(self, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
        if dtypes != [self.dtype()] {
            return Err(invalid(format_args!(
                "GPU traversal requires one {:?} input matching the weights",
                self.dtype()
            )));
        }
        if let [shape] = shapes
            && !shape.is_empty()
            && (shape.len() != 2
                || shape[1]
                    .as_static()
                    .is_some_and(|width| width < self.required_features))
        {
            return Err(invalid(format_args!(
                "GPU traversal requires rank-two [batch, features] and at least {} feature columns",
                self.required_features
            )));
        }
        Ok(())
    }

    /// Return the lane count, feature width, and target width for the device
    /// entry point only when the views satisfy its dense, disjoint ABI.
    pub fn validate_io(
        self,
        x: &TensorView<'_>,
        y: &mut TensorMut<'_>,
        device: DeviceId,
    ) -> Result<[u64; 3]> {
        let &[batch, features] = x.shape else {
            return Err(invalid("input must be rank two [batch, features]"));
        };
        if features < self.required_features
            || y.shape != [batch, self.targets]
            || x.dtype != self.dtype()
            || y.dtype != self.dtype()
            || x.device != device
            || y.device != device
            || x.is_absent()
            || y.is_absent()
            || !x.is_contiguous()
            || !y.is_contiguous()
        {
            return Err(invalid(format_args!(
                "bind contiguous {:?} [batch, features] and [batch, {}] on {device:?} with at least {} features",
                self.dtype(),
                self.targets,
                self.required_features
            )));
        }
        x.validate()?;
        let lanes = y.validate()?;
        if lanes != 0 {
            let src = x.data_ptr::<u8>();
            let dst = y.data_ptr_mut::<u8>();
            let overlap = features != 0
                && if src.addr() <= dst.addr() {
                    dst.addr() - src.addr() < x.byte_size()
                } else {
                    src.addr() - dst.addr() < y.byte_size()
                };
            let alignment = self.dtype().byte_size();
            if overlap
                || (features != 0 && !src.addr().is_multiple_of(alignment))
                || !dst.addr().is_multiple_of(alignment)
            {
                return Err(invalid(
                    "input and output must use disjoint storage aligned to the element width",
                ));
            }
        }
        Ok([lanes as u64, features as u64, self.targets as u64])
    }
}
