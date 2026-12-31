//! Every selected operation is represented by a fixed ONNX signature.
//! The uninhabited domain marker makes body calls impossible in this EP.
use super::*;
use nxrt_ir::operator::BodyKind;
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum Kind {}
impl BodyKind for Kind {
    const DOMAIN: &'static str = crate::drift::DRIFT_DOMAIN;
    const VERSION: i64 = 1;
    fn name(self) -> &'static str {
        match self {}
    }
    fn parse(_: &str) -> Option<Self> {
        None
    }
}
pub(in super::super) struct Revision<'g>(selection::RewrittenCalls<'g>);
impl<'g> Revision<'g> {
    pub(in super::super) fn borrowed(selection: &selection::Selection<'g>) -> Result<Self> {
        selection
            .rewrite_calls::<Kind>([])
            .map(Self)
            .map_err(|error| invalid(format!("Invalid lowered program: {error}")))
    }
    pub(in super::super) fn graph(&self) -> &Graph {
        self.0.graph()
    }
    pub(super) fn selected(&self, anchor: NodeId) -> bool {
        self.0.call(anchor).is_some()
    }
    pub(super) fn upgrade(
        &mut self,
        selection: &selection::Selection<'_>,
        anchor: NodeId,
        node: Node,
    ) -> Result<()> {
        let id = self
            .0
            .extend_fixed::<Kind>(selection, anchor, node, fixed::encoded_parameter)
            .map_err(|e| invalid(e.to_string()))?;
        let g = self.graph();
        fixed::select(g, g.node(id))
            .ok_or_else(|| unsupported(g.node(id), "unsupported binding-dependent signature"))?;
        Ok(())
    }
    pub(super) fn finish(self) -> Result<std::borrow::Cow<'g, Graph>> {
        self.0
            .finish()
            .map_err(|e| invalid(format!("Invalid Drift region ports after binding: {e}")))
    }
}

/// Replace winners together so bridge values survive between adjacent
/// regions. The original revision owns the patterns and physical proofs.
/// Only this derived graph may issue a private call.
pub(in super::super) fn materialize<'g>(
    selection: &selection::Selection<'g>,
    steps: &mut [plan::Step],
    mut fixed: HashMap<NodeId, Node>,
) -> Result<Revision<'g>> {
    let revision = selection
        .rewrite_linked::<Kind, _>(
            [],
            |_| {
                steps
                    .iter()
                    .filter_map(|step| {
                        let Operation::Fixed(id) = step.op else {
                            return None;
                        };
                        Some((id, fixed.remove(&id)?))
                    })
                    .collect::<Vec<_>>()
            },
            fixed::encoded_parameter,
            |producer, consumer, _| {
                matches!(producer.op_type.as_str(), "SharedDown" | "RoutedExpert")
                    && producer.inputs().len() >= 8
                    && consumer.op_type == "Writeback"
            },
        )
        .map_err(|e| {
            invalid(format!(
                "Cannot rewrite Drift calls. Check the selected boundaries: {e}"
            ))
        })?;
    for step in steps {
        if let Operation::Fixed(id) = &mut step.op
            && let Some(call) = revision.call(step.anchor)
        {
            *id = call;
        }
    }
    Ok(Revision(revision))
}
