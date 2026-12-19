//! Portable Host traversal for ONNX ML TreeEnsemble-5.

use nxrt_ep_api::tensor::host::{checked_dense_byte_len, to_dense_bytes, write_dense_bytes};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, Node};

pub mod device;

pub const DTYPES: &[DataType] = &[DataType::Float16, DataType::Float32, DataType::Float64];

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("TreeEnsemble: {detail}"))
}

fn ints<'a>(node: &'a Node, name: &str) -> Result<&'a [i64]> {
    node.attr(name)
        .and_then(Attribute::as_ints)
        .ok_or_else(|| invalid(format_args!("supply {name} as an integer list")))
}

fn tensor<'a>(node: &'a Node, name: &str) -> Result<&'a nxrt_ir::TensorData> {
    let Some(Attribute::Tensor(t)) = node.attr(name) else {
        return Err(invalid(format_args!(
            "supply {name} as a one-dimensional tensor"
        )));
    };
    if t.dims.len() != 1 || nxrt_ir::checked_expected_bytes(t.dtype, &t.dims) != Some(t.data.len())
    {
        return Err(invalid(format_args!(
            "{name} must be a dense rank-one tensor with matching storage"
        )));
    }
    Ok(t)
}

fn fp_values(dtype: DataType, bytes: &[u8]) -> impl Iterator<Item = f64> + '_ {
    bytes
        .chunks_exact(dtype.byte_size())
        .map(move |data| match dtype {
            DataType::Float16 => {
                half::f16::from_le_bytes(data.try_into().expect("two bytes")).to_f64()
            }
            DataType::Float32 => {
                f64::from(f32::from_le_bytes(data.try_into().expect("four bytes")))
            }
            DataType::Float64 => f64::from_le_bytes(data.try_into().expect("eight bytes")),
            _ => unreachable!("only floating-point inputs reach tree traversal"),
        })
}

fn floats(node: &Node, name: &str, dtype: DataType) -> Result<Vec<f64>> {
    let t = tensor(node, name)?;
    if t.dtype != dtype {
        return Err(invalid(format_args!(
            "{name} must match the ensemble precision {dtype:?}"
        )));
    }
    Ok(fp_values(dtype, t.data.as_slice()).collect())
}

fn index(raw: i64, len: usize, name: &str) -> Result<usize> {
    usize::try_from(raw)
        .ok()
        .filter(|&i| i < len)
        .ok_or_else(|| invalid(format_args!("{name} index {raw} is outside 0..{len}")))
}

fn flag(value: i64, name: &str) -> Result<bool> {
    match value {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(invalid(format_args!("{name} must be 0 or 1, got {value}"))),
    }
}

#[derive(Clone, Copy)]
pub enum Branch {
    Interior(usize),
    Leaf(usize),
}

pub enum Compare {
    Threshold(u8, f64),
    Membership(Vec<f64>),
}

pub struct Split {
    pub feature: usize,
    pub compare: Compare,
    pub missing: bool,
    pub yes: Branch,
    pub no: Branch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostTransform {
    None,
    Softmax,
    Logistic,
    SoftmaxZero,
    Probit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Aggregation {
    Average = 0,
    Sum = 1,
    Min = 2,
    Max = 3,
}

/// A checked TreeEnsemble-5 program shared by native host execution and EP
/// lowering. Indices in all child and root references are validated.
pub struct Forest {
    dtype: DataType,
    roots: Vec<usize>,
    splits: Vec<Split>,
    leaves: Vec<(usize, f64)>,
    targets: usize,
    aggregate: Aggregation,
    post_transform: PostTransform,
    postorder: Vec<usize>,
}

impl Forest {
    pub fn parse(node: &Node) -> Result<Self> {
        if !matches!(node.inputs(), [Some(_)]) || !matches!(node.outputs(), [Some(_)]) {
            return Err(invalid("bind exactly one input and output tensor"));
        }
        let attr = |name, default| {
            node.attr(name).map_or(Ok(default), |a| {
                a.as_int()
                    .ok_or_else(|| invalid(format_args!("{name} must be an integer")))
            })
        };
        let aggregate = match attr("aggregate_function", 1)? {
            0 => Aggregation::Average,
            1 => Aggregation::Sum,
            2 => Aggregation::Min,
            3 => Aggregation::Max,
            _ => {
                return Err(invalid(
                    "aggregate_function must be 0 (AVERAGE), 1 (SUM), 2 (MIN), or 3 (MAX)",
                ));
            }
        };
        let post_transform = match attr("post_transform", 0)? {
            0 => PostTransform::None,
            1 => PostTransform::Softmax,
            2 => PostTransform::Logistic,
            3 => PostTransform::SoftmaxZero,
            4 => PostTransform::Probit,
            other => {
                return Err(invalid(format_args!(
                    "post_transform={other} is not implemented for tree traversal; use NONE (0) with an explicit score transform or select another EP"
                )));
            }
        };
        let targets = usize::try_from(attr("n_targets", 0)?)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("declare a positive n_targets"))?;
        let modes = tensor(node, "nodes_modes")?;
        let count = modes.dims[0];
        if modes.dtype != DataType::Uint8 || count == 0 {
            return Err(invalid("nodes_modes must be a nonempty UINT8 vector"));
        }
        let dtype = tensor(node, "nodes_splits")?.dtype;
        if !DTYPES.contains(&dtype) {
            return Err(invalid("nodes_splits must be Float16, Float32 or Float64"));
        }
        let thresholds = floats(node, "nodes_splits", dtype)?;
        let weights = floats(node, "leaf_weights", dtype)?;
        let leaf_ids = ints(node, "leaf_targetids")?;
        if leaf_ids.len() != weights.len() || leaf_ids.is_empty() {
            return Err(invalid(
                "leaf_targetids and leaf_weights must have the same nonzero length",
            ));
        }
        let leaves = leaf_ids
            .iter()
            .copied()
            .zip(weights)
            .map(|(target, weight)| Ok((index(target, targets, "leaf_targetids")?, weight)))
            .collect::<Result<Vec<_>>>()?;
        let feature = ints(node, "nodes_featureids")?;
        let yes_ids = ints(node, "nodes_truenodeids")?;
        let no_ids = ints(node, "nodes_falsenodeids")?;
        let yes_leaf = ints(node, "nodes_trueleafs")?;
        let no_leaf = ints(node, "nodes_falseleafs")?;
        let missing = node
            .attr("nodes_missing_value_tracks_true")
            .map(|_| ints(node, "nodes_missing_value_tracks_true"))
            .transpose()?;
        if [
            thresholds.len(),
            feature.len(),
            yes_ids.len(),
            no_ids.len(),
            yes_leaf.len(),
            no_leaf.len(),
            missing.map_or(count, <[i64]>::len),
        ]
        .into_iter()
        .any(|len| len != count)
        {
            return Err(invalid("all nodes_* vectors must have the same length"));
        }
        let members = node
            .attr("membership_values")
            .map(|_| floats(node, "membership_values", dtype))
            .transpose()?
            .unwrap_or_default();
        let mut sets = members.split_inclusive(|v| v.is_nan());
        let mut splits = Vec::with_capacity(count);
        for (i, &mode) in modes.data.as_slice().iter().enumerate() {
            let compare = match mode {
                0..=5 => Compare::Threshold(mode, thresholds[i]),
                6 => match sets.next().and_then(|set| set.split_last()) {
                    Some((end, set)) if end.is_nan() => Compare::Membership(set.to_vec()),
                    _ => {
                        return Err(invalid(
                            "each BRANCH_MEMBER requires a NaN-terminated membership set",
                        ));
                    }
                },
                _ => {
                    return Err(invalid(format_args!(
                        "unknown split mode {mode} at node {i}"
                    )));
                }
            };
            let branch = |id, leaf| -> Result<Branch> {
                if flag(leaf, "node leaf flag")? {
                    Ok(Branch::Leaf(index(id, leaves.len(), "child leaf")?))
                } else {
                    Ok(Branch::Interior(index(id, count, "child node")?))
                }
            };
            splits.push(Split {
                feature: usize::try_from(feature[i])
                    .map_err(|_| invalid("feature ids must fit usize"))?,
                compare,
                missing: flag(missing.map_or(0, |flags| flags[i]), "missing-value flag")?,
                yes: branch(yes_ids[i], yes_leaf[i])?,
                no: branch(no_ids[i], no_leaf[i])?,
            });
        }
        if sets.next().is_some() {
            return Err(invalid(
                "membership_values contains more sets than BRANCH_MEMBER nodes",
            ));
        }
        let roots = ints(node, "tree_roots")?
            .iter()
            .map(|&id| index(id, count, "tree_roots"))
            .collect::<Result<Vec<_>>>()?;
        if roots.is_empty() {
            return Err(invalid("tree_roots must not be empty"));
        }
        let mut marks = vec![0; splits.len()];
        let mut postorder = Vec::new();
        for &root in &roots {
            let mut work = vec![(root, false)];
            while let Some((id, exit)) = work.pop() {
                if exit {
                    marks[id] = 2;
                    postorder.push(id);
                } else if marks[id] == 1 {
                    return Err(invalid(format_args!(
                        "cycle detected at interior node {id}"
                    )));
                } else if marks[id] == 0 {
                    marks[id] = 1;
                    work.push((id, true));
                    for child in [splits[id].yes, splits[id].no] {
                        if let Branch::Interior(next) = child {
                            work.push((next, false));
                        }
                    }
                }
            }
        }
        Ok(Self {
            dtype,
            roots,
            splits,
            leaves,
            targets,
            aggregate,
            post_transform,
            postorder,
        })
    }

    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    pub fn leaves(&self) -> &[(usize, f64)] {
        &self.leaves
    }

    pub fn targets(&self) -> usize {
        self.targets
    }

    pub fn aggregation(&self) -> Aggregation {
        self.aggregate
    }

    /// Replace AVERAGE with SUM when every reachable scaled vote is exactly
    /// representable in the tree dtype. This preserves the per-root rounding
    /// of `score + weight / tree_count` without a wider intermediate on device.
    pub fn prescale_exact_average(mut self) -> Result<Self> {
        self.try_prescale_exact_average()?;
        Ok(self)
    }

    /// Try the narrow accumulation plan without changing the original forest on failure.
    pub fn try_prescale_exact_average(&mut self) -> Result<()> {
        if self.aggregate != Aggregation::Average {
            return Ok(());
        }
        let mut reachable = vec![false; self.leaves.len()];
        for (_, split) in self.postorder() {
            for branch in [split.yes, split.no] {
                if let Branch::Leaf(index) = branch {
                    reachable[index] = true;
                }
            }
        }
        let divisor = self.roots.len() as f64;
        for (index, ((_, weight), &reachable)) in self.leaves.iter().zip(&reachable).enumerate() {
            if !reachable {
                continue;
            }
            let scaled = *weight / divisor;
            if scaled.is_nan()
                || Self::round_score(self.dtype, scaled).to_bits() != scaled.to_bits()
            {
                return Err(invalid(format_args!(
                    "AVERAGE leaf {index} weight {weight} divided by {} trees is not exactly representable in {:?}; select a provider with wider AVERAGE arithmetic",
                    self.roots.len(),
                    self.dtype
                )));
            }
        }
        for ((_, weight), reachable) in self.leaves.iter_mut().zip(reachable) {
            if reachable {
                *weight /= divisor;
            }
        }
        self.aggregate = Aggregation::Sum;
        Ok(())
    }

    pub fn post_transform(&self) -> PostTransform {
        self.post_transform
    }

    fn round_score(dtype: DataType, value: f64) -> f64 {
        match dtype {
            DataType::Float16 => half::f16::from_f64(value).to_f64(),
            DataType::Float32 => f64::from(value as f32),
            _ => value,
        }
    }

    /// Visit each reachable interior split once, after its interior children.
    pub fn postorder(&self) -> impl Iterator<Item = (usize, &Split)> {
        self.postorder.iter().map(|&id| (id, &self.splits[id]))
    }

    fn leaf(&self, root: usize, sample: &[f64]) -> Result<(usize, f64)> {
        let mut id = root;
        loop {
            let split = &self.splits[id];
            if let (Branch::Leaf(a), Branch::Leaf(b)) = (split.yes, split.no)
                && a == b
            {
                return Ok(self.leaves[a]);
            }
            let &feature = sample.get(split.feature).ok_or_else(|| {
                invalid(format_args!(
                    "node {id} requests feature {} but input has {} features",
                    split.feature,
                    sample.len()
                ))
            })?;
            let condition = if feature.is_nan() {
                split.missing
            } else {
                match &split.compare {
                    Compare::Threshold(0, v) => feature <= *v,
                    Compare::Threshold(1, v) => feature < *v,
                    Compare::Threshold(2, v) => feature >= *v,
                    Compare::Threshold(3, v) => feature > *v,
                    Compare::Threshold(4, v) => feature == *v,
                    Compare::Threshold(5, v) => feature != *v,
                    Compare::Membership(values) => values.contains(&feature),
                    _ => unreachable!("validated split mode"),
                }
            };
            match if condition { split.yes } else { split.no } {
                Branch::Interior(next) => id = next,
                Branch::Leaf(leaf) => return Ok(self.leaves[leaf]),
            }
        }
    }
}

pub struct TreeEnsembleFactory;

impl KernelFactory for TreeEnsembleFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        shapes: &[nxrt_ir::Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        let forest = match Forest::parse(node) {
            Ok(forest) => forest,
            Err(error) => return Some(error.to_string()),
        };
        if dtypes
            .first()
            .is_some_and(|&dtype| dtype != DataType::Undefined && dtype != forest.dtype)
        {
            return Some(format!(
                "TreeEnsemble: input must match {:?} ensemble precision",
                forest.dtype
            ));
        }
        shapes
            .first()
            .filter(|s| !s.is_empty() && s.len() != 2)
            .map(|_| "TreeEnsemble: bind a rank-two [batch, features] tensor".into())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Forest::parse(node)?))
    }
}

impl Kernel for Forest {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(invalid("bind one input and one output"));
        };
        let &[batch, features] = input.shape else {
            return Err(invalid("input must be rank two [batch, features]"));
        };
        if input.dtype != self.dtype
            || output.dtype != self.dtype
            || output.shape != [batch, self.targets]
        {
            return Err(invalid(
                "input and output precision must match ensemble tensors, and output shape must match [batch, n_targets]",
            ));
        }

        let bytes = to_dense_bytes(input)?;
        let dense = fp_values(self.dtype, &bytes).collect::<Vec<_>>();
        let (_, byte_len) = checked_dense_byte_len(output.shape, self.dtype.byte_size())?;
        let mut results = Vec::with_capacity(byte_len);
        let finite_max = match self.dtype {
            DataType::Float16 => half::f16::MAX.to_f64(),
            DataType::Float32 => f64::from(f32::MAX),
            _ => f64::MAX,
        };
        let initial = match self.aggregate {
            Aggregation::Min => finite_max,
            Aggregation::Max => -finite_max,
            _ => 0.0,
        };
        let round = |value| Self::round_score(self.dtype, value);
        if batch == 0 {
            return write_dense_bytes(output, &[]);
        }
        let mut scores = vec![initial; self.targets];
        for row in 0..batch {
            scores.fill(initial);
            let sample = &dense[row * features..(row + 1) * features];
            for &root in &self.roots {
                let (target, weight) = self.leaf(root, sample)?;
                let score = &mut scores[target];
                *score = match self.aggregate {
                    Aggregation::Average => round(*score + weight / self.roots.len() as f64),
                    Aggregation::Sum => round(*score + weight),
                    Aggregation::Min => {
                        if weight < *score {
                            weight
                        } else {
                            *score
                        }
                    }
                    Aggregation::Max => {
                        if weight > *score {
                            weight
                        } else {
                            *score
                        }
                    }
                };
            }
            match self.post_transform {
                PostTransform::None => {}
                PostTransform::Logistic => {
                    for score in &mut scores {
                        *score = crate::score_transform::logistic(*score);
                    }
                }
                PostTransform::Softmax => crate::score_transform::softmax(&mut scores, None),
                PostTransform::SoftmaxZero => {
                    let cutoff = crate::score_transform::SOFTMAX_ZERO_EPSILON;
                    let cutoff = if self.dtype == DataType::Float64 {
                        cutoff
                    } else {
                        f64::from(cutoff as f32)
                    };
                    crate::score_transform::softmax(&mut scores, Some(cutoff));
                }
                PostTransform::Probit => {
                    for score in &mut scores {
                        *score = crate::score_transform::probit(*score);
                    }
                }
            }
            for &value in &scores {
                match self.dtype {
                    DataType::Float16 => results.extend(half::f16::from_f64(value).to_le_bytes()),
                    DataType::Float32 => results.extend((value as f32).to_le_bytes()),
                    _ => results.extend(value.to_le_bytes()),
                }
            }
        }
        write_dense_bytes(output, &results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Owned;
    use nxrt_ir::{NodeId, TensorData, ValueId};

    fn fixture() -> Node {
        let mut node = Node::new(
            NodeId(0),
            "TreeEnsemble",
            vec![Some(ValueId(0))],
            vec![ValueId(1)],
        );
        node.set_domain("ai.onnx.ml");
        node.attributes
            .insert("n_targets".into(), Attribute::Int(2));
        for (name, data) in [
            ("tree_roots", vec![0]),
            ("nodes_featureids", vec![0]),
            ("nodes_truenodeids", vec![0]),
            ("nodes_falsenodeids", vec![1]),
            ("nodes_trueleafs", vec![1]),
            ("nodes_falseleafs", vec![1]),
            ("leaf_targetids", vec![0, 1]),
        ] {
            node.attributes.insert(name.into(), Attribute::Ints(data));
        }
        node.attributes.insert(
            "nodes_modes".into(),
            Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![1], vec![6])),
        );
        for (name, data) in [
            ("nodes_splits", vec![f32::NAN]),
            ("membership_values", vec![0.0, 4.0, f32::NAN]),
            ("leaf_weights", vec![5.0, -3.0]),
        ] {
            node.attributes.insert(
                name.into(),
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float32,
                    vec![data.len()],
                    data.into_iter().flat_map(f32::to_le_bytes).collect(),
                )),
            );
        }
        node
    }

    #[test]
    fn average_prescaling_preserves_scores_and_only_checks_reachable_votes() {
        let mut node = fixture();
        node.attributes
            .insert("aggregate_function".into(), Attribute::Int(0));
        node.attributes
            .insert("tree_roots".into(), Attribute::Ints(vec![0, 0]));
        node.attributes
            .insert("leaf_targetids".into(), Attribute::Ints(vec![0, 1, 1]));
        node.attributes.insert(
            "leaf_weights".into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float32,
                vec![3],
                [5.0, -3.0, f32::from_bits(1)]
                    .map(f32::to_le_bytes)
                    .concat(),
            )),
        );
        let baseline = Forest::parse(&node).unwrap();
        let folded = Forest::parse(&node)
            .unwrap()
            .prescale_exact_average()
            .unwrap();
        assert_eq!(folded.aggregation(), Aggregation::Sum);
        let input = Owned::f32(&[3, 1], &[-0.0, f32::NAN, 4.0]);
        let mut output = Owned::f32(&[3, 2], &[f32::NAN; 6]);
        let mut expected = Owned::f32(&[3, 2], &[f32::NAN; 6]);
        baseline
            .execute(&[input.view()], &mut [expected.view_mut()])
            .unwrap();
        folded
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_f32(), expected.to_f32());

        node.attributes
            .insert("nodes_falsenodeids".into(), Attribute::Ints(vec![2]));
        let mut original = Forest::parse(&node).unwrap();
        let error = original.try_prescale_exact_average().unwrap_err();
        assert!(
            error.to_string().contains("leaf 2")
                && error.to_string().contains("not exactly representable"),
            "{error}"
        );
        assert_eq!(original.aggregation(), Aggregation::Average);
        assert_eq!(original.leaves()[0].1, 5.0);
        assert_eq!(original.leaves()[2].1, f64::from(f32::from_bits(1)));
    }

    #[test]
    fn membership_routes_zero_and_initializes_each_target() {
        let node = fixture();
        let kernel = TreeEnsembleFactory.create(&node, &[]).unwrap();
        let input = Owned::f32(&[3, 1], &[-0.0, f32::NAN, 4.0]);
        let mut result = Owned::f32(&[3, 2], &[f32::NAN; 6]);
        kernel
            .execute(&[input.view()], &mut [result.view_mut()])
            .unwrap();
        assert_eq!(result.to_f32(), [5.0, 0.0, 0.0, -3.0, 5.0, 0.0]);
    }

    #[test]
    fn logistic_transforms_sparse_scores_and_retains_the_finite_negative_tail() {
        let mut node = fixture();
        node.attributes
            .insert("post_transform".into(), Attribute::Int(2));
        node.attributes.insert(
            "leaf_weights".into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [-100.0f32, f32::INFINITY]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )),
        );
        let kernel = TreeEnsembleFactory.create(&node, &[]).unwrap();
        let input = Owned::f32(&[2, 1], &[0.0, f32::NAN]);
        let mut output = Owned::f32(&[2, 2], &[f32::NAN; 4]);
        kernel
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_f32(), [(-100.0f64).exp() as f32, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn probit_treats_zero_votes_as_zero_probability() {
        let mut node = fixture();
        node.attributes
            .insert("post_transform".into(), Attribute::Int(4));
        node.attributes.insert(
            "leaf_weights".into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [0.25f32, 1.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )),
        );
        let kernel = TreeEnsembleFactory.create(&node, &[]).unwrap();
        let input = Owned::f32(&[2, 1], &[0.0, f32::NAN]);
        let mut output = Owned::f32(&[2, 2], &[f32::NAN; 4]);
        kernel
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        let scores = output.to_f32();
        assert!((scores[0] + 0.674_574_2).abs() <= 1e-6);
        assert_eq!(
            &scores[1..],
            &[f32::NEG_INFINITY, f32::NEG_INFINITY, f32::INFINITY]
        );
    }

    #[test]
    fn double_device_program_preserves_low_words() {
        let next = f64::from_bits(1.0f64.to_bits() + 1);
        let mut node = fixture();
        for (name, data) in [
            ("nodes_splits", &[f64::NAN][..]),
            ("membership_values", &[1.0, next, f64::NAN][..]),
            ("leaf_weights", &[16_777_217.0, next][..]),
        ] {
            node.attributes.insert(
                name.into(),
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float64,
                    vec![data.len()],
                    data.iter().flat_map(|x| x.to_le_bytes()).collect(),
                )),
            );
        }
        let program = device::DeviceForest::parse(&node).unwrap();
        assert_eq!(program.geometry().dtype(), DataType::Float64);
        let words = program.encode_words().unwrap();
        let value = |start: usize| {
            f64::from_bits(u64::from(words[start]) | (u64::from(words[start + 1]) << 32))
        };
        let leaves = words[3] as usize;
        let members = words[4] as usize;
        assert_eq!([value(leaves + 1), value(leaves + 4)], [16_777_217.0, next]);
        assert_eq!([value(members), value(members + 2)], [1.0, next]);
    }

    #[test]
    fn device_binding_rejects_partially_overlapping_storage() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::DeviceId;

        let geometry = device::DeviceForest::parse(&fixture()).unwrap().geometry();
        let device = DeviceId::cpu();
        let mut storage = [0.0f32; 6];
        let base = storage.as_mut_ptr();
        let mut output = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Float32,
            &[2, 2],
            &[2, 1],
            device,
        );
        let input_at = |offset| {
            TensorView::new(
                DevicePtr(base.wrapping_add(offset).cast()),
                DataType::Float32,
                &[2, 1],
                &[1, 1],
                device,
            )
        };
        assert!(
            geometry
                .validate_io(&input_at(3), &mut output, device)
                .unwrap_err()
                .to_string()
                .contains("disjoint")
        );
        assert_eq!(
            geometry
                .validate_io(&input_at(4), &mut output, device)
                .unwrap(),
            [4, 1, 2]
        );
    }

    #[test]
    fn softmax_normalizes_each_row_after_traversal() {
        let mut node = fixture();
        node.attributes.insert(
            "leaf_weights".into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [1000.0f32, -1000.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )),
        );
        let input = Owned::f32(&[2, 1], &[0.0, f32::NAN]);
        for (transform, expected) in [(1, [1.0, 0.0, 1.0, 0.0]), (3, [1.0, 0.0, 0.0, 1.0])] {
            node.attributes
                .insert("post_transform".into(), Attribute::Int(transform));
            let kernel = TreeEnsembleFactory.create(&node, &[]).unwrap();
            let mut output = Owned::f32(&[2, 2], &[f32::NAN; 4]);
            kernel
                .execute(&[input.view()], &mut [output.view_mut()])
                .unwrap();
            assert_eq!(output.to_f32(), expected, "post_transform={transform}");
        }
    }

    #[test]
    fn cyclic_forest_is_refused_before_execution() {
        let mut node = fixture();
        node.attributes
            .insert("nodes_trueleafs".into(), Attribute::Ints(vec![0]));
        assert!(
            TreeEnsembleFactory
                .unsupported_reason(&node, 5, &[], &[])
                .unwrap()
                .contains("cycle detected")
        );
    }
}
