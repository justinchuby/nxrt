//! Lower a static FP16 TreeEnsemble-5 to native MIL comparison and selection.

use ane::{Graph as Builder, Tensor};
use nxrt_ep_api::EpError;
use nxrt_ep_ops::tree_ensemble::{Aggregation, Branch, Compare, Forest, PostTransform};
use nxrt_ir::ml_probit::{self, Binary, Unary};
use nxrt_ir::{DataType, Node};
use std::collections::HashMap;

use crate::{Result, error};

pub(crate) fn needs_nan_restore(node: &Node) -> bool {
    node.domain() == "ai.onnx.ml"
        && node.op_type == "TreeEnsemble"
        && node.attr("post_transform").and_then(|a| a.as_int()) == Some(3)
}

pub(super) fn lower(b: &Builder, node: &Node, version: u64, args: &[Tensor]) -> Result<Tensor> {
    let [x] = args else {
        return Err(error("TreeEnsemble needs one feature tensor"));
    };
    let [batch, features] = x.shape() else {
        return Err(error(
            "TreeEnsemble requires a static [batch, features] input",
        ));
    };
    if version != 5 {
        return Err(error("TreeEnsemble requires ai.onnx.ml opset 5"));
    }
    let forest = Forest::parse(node)
        .and_then(Forest::prescale_exact_average)
        .map_err(error)?;
    if forest.dtype() != DataType::Float16 {
        return Err(error(
            "TreeEnsemble on ANE requires FP16 split and leaf tensors",
        ));
    }
    let finite_max = half::f16::MAX.to_f32();
    let initial = match forest.aggregation() {
        Aggregation::Sum => 0.0,
        Aggregation::Min => finite_max,
        Aggregation::Max => -finite_max,
        Aggregation::Average => unreachable!("checked AVERAGE was prescaled to SUM"),
    };
    let targets = forest.targets();
    // MIL materializes comparisons before the selects. Bound the total
    // straight-line expansion, including comparisons for membership sets.
    const MAX_PREDICATES: usize = 256;
    const MAX_SCORE_CELLS: usize = 1 << 20;
    let cost = forest
        .postorder()
        .try_fold(forest.roots().len(), |total, (_, split)| {
            let predicates = match &split.compare {
                Compare::Threshold(..) => 1,
                Compare::Membership(values) => values.len(),
            };
            total.checked_add(predicates.checked_add(1)?)
        });
    if cost.is_none_or(|cost| cost > MAX_PREDICATES) {
        return Err(error(format!(
            "TreeEnsemble on ANE exceeds the {MAX_PREDICATES}-predicate MIL budget; use a traversal-based EP"
        )));
    }
    if cost
        .and_then(|n| n.checked_mul(*batch))
        .and_then(|n| n.checked_mul(targets))
        .is_none_or(|cells| cells > MAX_SCORE_CELLS)
    {
        return Err(error(format!(
            "TreeEnsemble batch, targets and selections exceed the {MAX_SCORE_CELLS}-cell MIL budget; use a smaller batch or a traversal-based EP"
        )));
    }
    // A constant ensemble offset can be folded into each possible leaf
    // when at most one tree varies. Fold in root order with IEEE rounding:
    // ANE addition can round halfway FP16 sums away from zero.
    let constants: HashMap<_, _> = forest
        .postorder()
        .filter_map(|(id, s)| match (s.yes, s.no) {
            (Branch::Leaf(a), Branch::Leaf(b)) if a == b => Some((id, a)),
            _ => None,
        })
        .collect();
    let mut varying = forest.roots().iter().filter(|r| !constants.contains_key(r));
    let selected = varying.next().copied();
    let fold = forest.aggregation() == Aggregation::Sum
        && forest.roots().len() > 1
        && varying.next().is_none();
    let mut columns = HashMap::new();
    let mut leaves = HashMap::new();
    let mut results = HashMap::new();
    let scalar = |value: f64| b.constant(&[value as f32], [1, 1]).map_err(error);
    for (id, split) in forest.postorder() {
        let mut tensor_for = |branch| match branch {
            Branch::Interior(index) => results.get(&index).copied().ok_or_else(|| {
                error(format!(
                    "TreeEnsemble interior node {index} is not available in postorder"
                ))
            }),
            Branch::Leaf(index) => match leaves.entry(index) {
                std::collections::hash_map::Entry::Occupied(value) => Ok(*value.get()),
                std::collections::hash_map::Entry::Vacant(slot) => {
                    let (target, weight) = forest.leaves()[index];
                    let mut row = vec![initial; targets];
                    if fold {
                        for root in forest.roots() {
                            let leaf = constants.get(root).copied().unwrap_or(index);
                            let (slot, w) = forest.leaves()[leaf];
                            row[slot] = half::f16::from_f32(row[slot] + w as f32).to_f32();
                        }
                    } else {
                        row[target] = weight as f32;
                    }
                    Ok(*slot.insert(b.constant(&row, [1, targets]).map_err(error)?))
                }
            },
        };
        let yes = tensor_for(split.yes)?;
        let no = tensor_for(split.no)?;
        if matches!((split.yes, split.no), (Branch::Leaf(a), Branch::Leaf(b)) if a == b) {
            results.insert(id, yes);
            continue;
        }
        if split.feature >= *features {
            return Err(error(format!(
                "TreeEnsemble node {id} needs feature {} but input width is {features}",
                split.feature
            )));
        }
        let column = match columns.entry(split.feature) {
            std::collections::hash_map::Entry::Occupied(value) => *value.get(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                *slot.insert(b.slice(x, [0, split.feature], [*batch, 1]).map_err(error)?)
            }
        };
        let value = match &split.compare {
            Compare::Threshold(mode, value) => {
                let threshold = scalar(*value)?;
                let mask = match mode {
                    0 => b.less_than_or_equal_to(&column, &threshold),
                    1 => b.less_than(&column, &threshold),
                    2 => b.greater_than_or_equal_to(&column, &threshold),
                    3 => b.greater_than(&column, &threshold),
                    4 => b.equal(&column, &threshold),
                    5 => b.not_equal(&column, &threshold),
                    _ => {
                        return Err(error(
                            "TreeEnsemble split mode is not a threshold comparator",
                        ));
                    }
                }
                .map_err(error)?;
                b.select(&mask, &yes, &no).map_err(error)?
            }
            Compare::Membership(values) => {
                let mut selected = no;
                for member in values {
                    let mask = b.equal(&column, &scalar(*member)?).map_err(error)?;
                    selected = b.select(&mask, &yes, &selected).map_err(error)?;
                }
                selected
            }
        };
        let ordered = b
            .less_than_or_equal_to(&column, &scalar(f64::INFINITY)?)
            .map_err(error)?;
        let missing = if split.missing { yes } else { no };
        results.insert(id, b.select(&ordered, &value, &missing).map_err(error)?);
    }
    let mut score = b
        .constant(&vec![initial; targets], [1, targets])
        .map_err(error)?;
    // Root order is observable for FP16 SUM. Ordered comparisons preserve
    // the previous score on ties and ignore NaN weights for MIN/MAX.
    let roots = if fold {
        std::slice::from_ref(selected.as_ref().unwrap_or(&forest.roots()[0]))
    } else {
        forest.roots()
    };
    for root in roots {
        let value = results
            .get(root)
            .ok_or_else(|| error("TreeEnsemble root was not lowered"))?;
        score = match forest.aggregation() {
            Aggregation::Sum => b.addition(&score, value),
            Aggregation::Min => b
                .less_than(value, &score)
                .and_then(|better| b.select(&better, value, &score)),
            Aggregation::Max => b
                .greater_than(value, &score)
                .and_then(|better| b.select(&better, value, &score)),
            Aggregation::Average => unreachable!("checked AVERAGE was prescaled to SUM"),
        }
        .map_err(error)?;
    }
    if score.shape() == [1, targets] && *batch != 1 {
        score = b.tile(&score, &[*batch, 1]).map_err(error)?;
    }
    match forest.post_transform() {
        PostTransform::None => Ok(score),
        PostTransform::Softmax => b.soft_max(&score, 1).map_err(error),
        PostTransform::SoftmaxZero if targets == 1 => {
            let cutoff = nxrt_ep_ops::score_transform::softmax_zero_f16_cutoff().to_f64();
            let positive = b.greater_than(&score, &scalar(cutoff)?).map_err(error)?;
            let negative = b.less_than(&score, &scalar(-cutoff)?).map_err(error)?;
            let below_inf = b
                .less_than(&score, &scalar(f64::INFINITY)?)
                .map_err(error)?;
            let above_neg_inf = b
                .greater_than(&score, &scalar(f64::NEG_INFINITY)?)
                .map_err(error)?;
            let positive = b.logical_and(&positive, &below_inf).map_err(error)?;
            let negative = b.logical_and(&negative, &above_neg_inf).map_err(error)?;
            let one = scalar(1.0)?;
            // Encode undefined probabilities as -1 until surface readback.
            let otherwise = b.select(&negative, &one, &scalar(-1.)?).map_err(error)?;
            b.select(&positive, &one, &otherwise).map_err(error)
        }
        PostTransform::SoftmaxZero => {
            let cutoff = nxrt_ep_ops::score_transform::softmax_zero_f16_cutoff().to_f64();
            let cutoff = scalar(cutoff)?;
            let negative_infinity = scalar(f64::NEG_INFINITY)?;
            let undefined = scalar(-1.)?;

            let zero = scalar(0.0)?;
            (|| {
                let masked = b.less_than_or_equal_to(&b.absolute(&score)?, &cutoff)?;
                let logits = b.select(&masked, &negative_infinity, &score)?;
                let maximum = b.reduction_maximum(&logits, &[-1])?;
                let terms = b.exponent(&b.subtraction(&logits, &maximum)?)?;
                let terms = b.select(&masked, &zero, &terms)?;
                let total = b.reduction_sum(&terms, &[-1])?;
                // ANE can saturate NaNs. Probabilities never equal -1.
                let normalized = b.division(&terms, &total)?;
                b.select(&b.equal(&total, &zero)?, &undefined, &normalized)
            })()
            .map_err(error)
        }
        PostTransform::Logistic => b.sigmoid(&score).map_err(error),
        PostTransform::Probit => ml_probit::lower(&mut ProbitMil(b), &score),
    }
}

struct ProbitMil<'a>(&'a Builder);

impl ml_probit::Builder for ProbitMil<'_> {
    type Value = Tensor;
    type Error = EpError;

    fn constant(&mut self, value: f32) -> Result<Tensor> {
        self.0.constant(&[value], [1, 1]).map_err(error)
    }

    fn unary(&mut self, op: Unary, input: &Tensor) -> Result<Tensor> {
        match op {
            Unary::Log => self.0.logarithm(input, 0.0),
            Unary::Sqrt => self.0.square_root(input),
        }
        .map_err(error)
    }

    fn binary(&mut self, op: Binary, left: &Tensor, right: &Tensor) -> Result<Tensor> {
        match op {
            Binary::Add => self.0.addition(left, right),
            Binary::Sub => self.0.subtraction(left, right),
            Binary::Mul => self.0.multiplication(left, right),
            Binary::Div => self.0.division(left, right),
            Binary::Less => self.0.less_than(left, right),
            Binary::Equal => self.0.equal(left, right),
        }
        .map_err(error)
    }

    fn select(&mut self, condition: &Tensor, yes: &Tensor, no: &Tensor) -> Result<Tensor> {
        self.0.select(condition, yes, no).map_err(error)
    }
}
