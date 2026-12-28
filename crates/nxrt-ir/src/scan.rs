//! Positional contract for ONNX Scan with independent axes and directions.
use crate::{Attribute, Node};

/// Axis in the full tensor, including the iteration dimension. Direction
/// controls slice order on inputs and destination order on stacked results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanAxis {
    Forward(i64),
    Reverse(i64),
}

impl ScanAxis {
    pub fn axis(self) -> i64 {
        match self {
            Self::Forward(axis) | Self::Reverse(axis) => axis,
        }
    }

    pub fn reversed(self) -> bool {
        matches!(self, Self::Reverse(_))
    }

    pub fn resolve(self, rank: usize) -> Option<usize> {
        let rank = i64::try_from(rank).ok()?;
        let axis = self.axis();
        let axis = if axis < 0 { axis + rank } else { axis };
        (0..rank).contains(&axis).then_some(axis as usize)
    }
}

/// Initial states precede the sliced inputs. The same number of final
/// states precede the stacked outputs. A map has no state and a fold has
/// no stacked outputs.
pub struct ScanSpec {
    pub carries: usize,
    pub inputs: Vec<ScanAxis>,
    pub outputs: Vec<ScanAxis>,
}

impl ScanSpec {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        let raw = node
            .attr("num_scan_inputs")
            .and_then(Attribute::as_int)
            .ok_or("required attribute 'num_scan_inputs' is missing or not an INT")?;
        let n = usize::try_from(raw)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("'num_scan_inputs' must be a positive INT, got {raw}"))?;
        let carries = node.inputs().len().checked_sub(n).ok_or_else(|| {
            format!(
                "node has {} input(s) but num_scan_inputs={n}",
                node.inputs().len()
            )
        })?;
        let m = node.outputs().len().checked_sub(carries).ok_or_else(|| {
            format!(
                "declares {} output(s) but has {carries} state variable(s)",
                node.outputs().len()
            )
        })?;
        Ok(Self {
            carries,
            inputs: axes(node, "scan_input_axes", "scan_input_directions", n)?,
            outputs: axes(node, "scan_output_axes", "scan_output_directions", m)?,
        })
    }
}

fn axes(
    node: &Node,
    axis_key: &str,
    direction_key: &str,
    count: usize,
) -> Result<Vec<ScanAxis>, String> {
    let list = |name: &str| {
        let Some(attr) = node.attr(name) else {
            return Ok(None);
        };
        let values = attr
            .as_ints()
            .ok_or_else(|| format!("attribute '{name}' must be an INTS list"))?;
        if values.len() != count {
            return Err(format!(
                "attribute '{name}' has {} value(s), expected {count}",
                values.len()
            ));
        }
        Ok(Some(values))
    };
    let axes = list(axis_key)?;
    let directions = list(direction_key)?;
    (0..count)
        .map(|i| {
            let axis = axes.map_or(0, |a| a[i]);
            match directions.map_or(0, |d| d[i]) {
                0 => Ok(ScanAxis::Forward(axis)),
                1 => Ok(ScanAxis::Reverse(axis)),
                value => Err(format!(
                    "{direction_key}[{i}] must be 0 (forward) or 1 (reverse), got {value}"
                )),
            }
        })
        .collect()
}
