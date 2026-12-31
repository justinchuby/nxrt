//! Fixed signatures are the complete executable contract. Decode again
//! on the selected revision so replay and initial compilation use the same
//! admission checks. Dispatch never consults a discovery payload.
use super::*;
use crate::fused_matmul::{DenseProduct, TransposedProduct};
use nxrt_ep_api::registry::select_typed_node;
pub(super) enum Kernel {
    Product(TransposedProduct),
    Snake(snake::Snake),
}
pub(super) fn select(graph: &Graph, n: &Node) -> Option<Kernel> {
    if n.domain() != crate::drift::DRIFT_DOMAIN {
        return None;
    }
    match n.op_type.as_str() {
        crate::fused_matmul::OP => {
            select_typed_node(&[DenseProduct], graph, n, graph).map(|k| Kernel::Product(k.op))
        }
        "Snake" => {
            select_typed_node(&[snake::Broadcast], graph, n, graph).map(|k| Kernel::Snake(k.op))
        }
        _ => None,
    }
}
