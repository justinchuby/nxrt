//! Representation selection over a borrowed graph revision. A rewrite must
//! end the borrow. No facts are cached by arena number across revisions.
use nxrt_ir::{Graph, LayoutConstraint, TensorLayout, ValueId, as_static_shape};
use std::collections::HashMap;

pub struct LayoutAnalysis<'g> {
    graph: &'g Graph,
    alternatives: HashMap<ValueId, Vec<TensorLayout>>,
}

impl<'g> LayoutAnalysis<'g> {
    pub fn new(graph: &'g Graph) -> Self {
        Self {
            graph,
            alternatives: HashMap::new(),
        }
    }

    /// An alternative is a layout an EP can produce. Offering it does not
    /// materialize a buffer or grant write access.
    pub fn offer(&mut self, id: ValueId, layout: TensorLayout) -> bool {
        let Some(value) = self.graph.try_value(id) else {
            return false;
        };
        let Some(shape) = value.tensor_shape() else {
            return false;
        };
        if layout == value.layout
            || layout
                .strides
                .as_ref()
                .is_some_and(|strides| shape.len() != strides.len())
        {
            return false;
        }
        let choices = self.alternatives.entry(id).or_default();
        if choices.contains(&layout) {
            return false;
        }
        choices.push(layout);
        true
    }

    pub fn select(&self, id: ValueId, needs: &[LayoutConstraint]) -> Option<&TensorLayout> {
        let value = self.graph.try_value(id)?;
        let shape = value.tensor_shape()?;
        std::iter::once(&value.layout)
            .chain(self.alternatives.get(&id).into_iter().flatten())
            .find(|layout| {
                layout
                    .strides
                    .as_ref()
                    .is_none_or(|s| s.len() == shape.len())
                    && needs.iter().all(|c| c.accepts(layout, shape))
            })
    }

    /// Infer a possible zero-copy view. Do not assume the provider can
    /// actually bind that view or change the declared destination layout.
    pub fn transpose_view(
        &self,
        input: ValueId,
        perm: &[usize],
        needs: &[LayoutConstraint],
    ) -> Option<TensorLayout> {
        let value = self.graph.try_value(input)?;
        let shape = as_static_shape(value.tensor_shape()?)?;
        if perm.len() != shape.len()
            || perm
                .iter()
                .enumerate()
                .any(|(i, &axis)| axis >= shape.len() || perm[..i].contains(&axis))
        {
            return None;
        }
        let transposed = perm
            .iter()
            .map(|&axis| value.shape()[axis])
            .collect::<Vec<_>>();
        std::iter::once(&value.layout)
            .chain(self.alternatives.get(&input).into_iter().flatten())
            .filter(|layout| {
                layout
                    .strides
                    .as_ref()
                    .is_none_or(|s| s.len() == shape.len())
            })
            .filter_map(|layout| layout.transpose(&shape, perm).ok())
            .find(|layout| needs.iter().all(|c| c.accepts(layout, &transposed)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alternatives_expire_before_mutation() {
        let mut g = Graph::new();
        let x = g.create_value(nxrt_ir::DataType::Float32, nxrt_ir::static_shape([2, 3]));
        g.value_mut(x).set_layout(TensorLayout::strided(vec![1]));
        let mut malformed = LayoutAnalysis::new(&g);
        assert!(malformed.select(x, &[]).is_none());
        assert!(!malformed.offer(x, TensorLayout::strided(vec![2])));
        assert!(malformed.offer(x, TensorLayout::contiguous()));
        assert_eq!(malformed.select(x, &[]), Some(&TensorLayout::contiguous()));
        g.value_mut(x).set_layout(TensorLayout::contiguous());
        let contiguous = &[LayoutConstraint::Contiguous];
        let mut a = LayoutAnalysis::new(&g);
        assert!(a.transpose_view(x, &[1, 0], contiguous).is_none());
        assert!(a.transpose_view(x, &[0, 0], &[]).is_none());
        assert!(a.offer(x, TensorLayout::strided(vec![1, 2])));
        assert!(a.transpose_view(x, &[1, 0], contiguous).is_some());
        g.value_mut(x).set_layout(TensorLayout::strided(vec![7, 2]));
        let updated = LayoutAnalysis::new(&g);
        assert!(updated.select(x, contiguous).is_none());
        assert!(updated.transpose_view(x, &[1, 0], contiguous).is_none());
    }
}
