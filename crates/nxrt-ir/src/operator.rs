//! Typed views over ordinary ONNX nodes. The implementation owns its schema.
//! Keep the borrowed graph in the view's lifetime, including for graph attributes.
use crate::{Attribute, Graph, Node, NodeId, ValueId};

pub trait Operator<'g>: Sized {
    fn decode(graph: &'g Graph, node: &'g Node) -> Option<Self>;
}

/// A schema for a family of calls with explicit, positional body parameters.
/// Each provider defines its own vocabulary and revision.
pub trait BodyKind: Copy + Eq {
    const DOMAIN: &'static str;
    const VERSION: i64;
    fn name(self) -> &'static str;
    fn parse(name: &str) -> Option<Self>;
}

pub struct BodyCall<'g, K> {
    pub kind: K,
    pub node: &'g Node,
    pub body: &'g Graph,
}

impl<'g, K: BodyKind> Operator<'g> for BodyCall<'g, K> {
    fn decode(graph: &'g Graph, node: &'g Node) -> Option<Self> {
        if node.domain() != K::DOMAIN
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || node.version.is_some_and(|v| v != K::VERSION)
            || graph.effective_opset(node)? != u64::try_from(K::VERSION).ok()?
            || !std::ptr::eq(graph.try_node(node.id())?, node)
        {
            return None;
        }
        let kind = K::parse(&node.op_type)?;
        // Follow the ONNX encoder. The indexed body is authoritative after a
        // rewrite, and the inline attribute is its load-time fallback.
        let key = "body".into();
        if graph
            .subgraphs()
            .keys()
            .any(|(owner, attr)| *owner == node.id() && *attr != key)
        {
            return None;
        }
        let indexed = graph.subgraph(node.id(), &key);
        let body = match (indexed, node.attr("body"), node.attributes.len()) {
            (Some(g), None, 0) | (Some(g), Some(Attribute::Graph(_)), 1) => g,
            (None, Some(Attribute::Graph(g)), 1) => g.as_ref(),
            _ => return None,
        };
        if !compatible(graph, node.inputs(), body, body.inputs())
            || !compatible(graph, node.outputs(), body, body.outputs())
        {
            return None;
        }
        Some(Self { kind, node, body })
    }
}

fn compatible(
    outer: &Graph,
    ports: &[Option<ValueId>],
    inner: &Graph,
    formals: &[ValueId],
) -> bool {
    ports.len() == formals.len()
        && ports.iter().zip(formals).all(|(&slot, &id)| {
            let (Some(a), Some(b)) = (slot.and_then(|v| outer.try_value(v)), inner.try_value(id))
            else {
                return false;
            };
            a.dtype() == b.dtype() && match (a.tensor_shape(), b.tensor_shape()) {
            (Some(x), Some(y)) => x.len() == y.len()
                && x.iter().zip(y).all(
                    |(d, e)| !matches!((d,e),(crate::Dim::Static(i),crate::Dim::Static(j)) if i!=j),
                ),
            _ => true,
        }
        })
}

pub fn body_node<K: BodyKind>(
    kind: K,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    body: Graph,
) -> Node {
    let mut node = Node::new(
        NodeId(0),
        kind.name(),
        inputs.into_iter().map(Some).collect(),
        outputs,
    );
    node.set_domain(K::DOMAIN);
    node.version = Some(K::VERSION);
    node.attributes
        .insert("body".into(), Attribute::Graph(Box::new(body)));
    node
}

/// Positional decoder for an ONNX input or output list. Keep the original
/// slots until the schema has identified the end of each variable group.
/// Repeated values occupy separate slots. A failed group read consumes none.
pub struct Ports<'a> {
    remaining: &'a [Option<ValueId>],
}

impl<'a> Ports<'a> {
    pub fn new(slots: &'a [Option<ValueId>]) -> Self {
        Self { remaining: slots }
    }

    /// Take a counted prefix, preserving absent optional slots within it.
    pub fn slots(&mut self, count: usize) -> Option<&'a [Option<ValueId>]> {
        let (head, rest) = self.remaining.split_at_checked(count)?;
        self.remaining = rest;
        Some(head)
    }

    /// Take an entire dense group. Reject holes even when later ports exist.
    pub fn required<const N: usize>(&mut self) -> Option<[ValueId; N]> {
        let (head, rest) = self.remaining.split_first_chunk::<N>()?;
        let mut values = [ValueId(0); N];
        for (dest, &slot) in values.iter_mut().zip(head) {
            *dest = slot?;
        }
        self.remaining = rest;
        Some(values)
    }

    /// An omitted trailing optional port and an explicit empty port agree.
    pub fn optional(&mut self) -> Option<ValueId> {
        let (&slot, rest) = self.remaining.split_first()?;
        self.remaining = rest;
        slot
    }

    /// Extra slots, including explicit holes, are outside the signature.
    pub fn finish(self) -> Option<()> {
        self.remaining.is_empty().then_some(())
    }
}

/// Fixed signatures use typed fields for required and trailing optional ports.
/// An absent trailing slot and a missing tail decode identically. Reject
/// ambiguous extra operands and unknown attributes before dispatch.
/// Prefix a declaration with `owned` for list attributes. Such operators
/// are Clone only. The default form retains Copy for small descriptors.
#[macro_export]
macro_rules! define_operator {
    (@schema [$($copy:ident)?] $vis:vis $name:ident, $domain:expr, $op:expr, $version:literal,
     inputs [$($i:ident),*], optional [$($opt:ident),*],
     outputs [$($o:ident),+], optional [$($out:ident),*],
     attributes [$($field:ident : $ty:ty = $key:literal => $default:expr),* $(,)?] $(,)?) => {
        #[derive(Clone,$($copy,)? Debug,PartialEq)]
        $vis struct $name {
            $(pub $i:$crate::ValueId,)* $(pub $opt:Option<$crate::ValueId>,)*
            $(pub $o:$crate::ValueId,)+ $(pub $out:Option<$crate::ValueId>,)*
            $(pub $field:$ty,)*
        }
        impl $name {
            $vis fn into_node(self)->$crate::Node {
                let mut n=$crate::Node::new_with_output_slots($crate::NodeId(0),$op,
                    vec![$(Some(self.$i),)* $(self.$opt,)*],
                    vec![$(Some(self.$o),)+ $(self.$out,)*]);
                n.set_domain($domain);
                n.version=Some($version);
                $(n.attributes.insert($key.into(),<$ty as $crate::operator::AttributeValue>::encode(self.$field));)*
                n
            }
            $vis fn parse(n:&$crate::Node,revision:u64)->Option<Self>{
                let keys:&[&str]=&[$($key),*];
                if n.domain()!=$crate::normalize_domain($domain) || n.op_type!=$op || revision!=$version
                    || n.version.is_some_and(|v|v!=$version) || !n.overload.is_empty() || n.has_runtime_artifact()
                    || n.attributes.keys().any(|k|!keys.contains(&k.as_str())) {return None;}
                let mut inputs=$crate::operator::Ports::new(n.inputs());
                let mut outputs=$crate::operator::Ports::new(n.outputs());
                let result=Self{
                    $($i:inputs.required::<1>()?[0],)* $($opt:inputs.optional(),)*
                    $($o:outputs.required::<1>()?[0],)+ $($out:outputs.optional(),)*
                    $($field: match n.attr($key) {Some(value)=><$ty as $crate::operator::AttributeValue>::decode(value)?, None=>$default},)*
                };
                inputs.finish()?; outputs.finish()?; Some(result)
            }
        }
        impl<'g> $crate::operator::Operator<'g> for $name {
            fn decode(graph:&'g $crate::Graph,node:&'g $crate::Node)->Option<Self>{
                Self::parse(node,graph.effective_opset(node)?)
            }
        }
    };
    (owned $($decl:tt)*) => { $crate::define_operator!(@schema [] $($decl)*); };
    ($vis:vis $name:ident, $($decl:tt)*) => { $crate::define_operator!(@schema [Copy] $vis $name, $($decl)*); };
}

/// Convert a typed field to one ONNX attribute without numeric coercions.
pub trait AttributeValue: Sized {
    fn decode(value: &Attribute) -> Option<Self>;
    fn encode(self) -> Attribute;
}
// Preserve the original public spelling for existing scalar schemas.
pub use AttributeValue as Scalar;

impl AttributeValue for Vec<i64> {
    fn decode(value: &Attribute) -> Option<Self> {
        value.as_ints().map(<[i64]>::to_vec)
    }
    fn encode(self) -> Attribute {
        Attribute::Ints(self)
    }
}

impl AttributeValue for Vec<f32> {
    fn decode(value: &Attribute) -> Option<Self> {
        if let Attribute::Floats(v) = value {
            Some(v.clone())
        } else {
            None
        }
    }
    fn encode(self) -> Attribute {
        Attribute::Floats(self)
    }
}

impl AttributeValue for i64 {
    fn decode(value: &Attribute) -> Option<Self> {
        value.as_int()
    }
    fn encode(self) -> Attribute {
        Attribute::Int(self)
    }
}
impl AttributeValue for f32 {
    fn decode(value: &Attribute) -> Option<Self> {
        if let Attribute::Float(v) = value {
            Some(*v)
        } else {
            None
        }
    }
    fn encode(self) -> Attribute {
        Attribute::Float(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counted_slots_and_atomic_groups() {
        let a = ValueId(1);
        let b = ValueId(2);
        let slots = [Some(a), None, Some(b), Some(b), Some(a), None];
        let mut ports = Ports::new(&slots);
        assert_eq!(ports.slots(usize::MAX), None);
        assert_eq!(ports.required::<3>(), None);
        assert_eq!(ports.slots(2), Some(&slots[..2]));
        assert_eq!(ports.required::<3>(), Some([b, b, a]));
        assert_eq!(ports.required::<2>(), None);
        assert_eq!(ports.finish(), None);
        let mut ports = Ports::new(&slots[5..]);
        assert_eq!(ports.optional(), None);
        assert_eq!(ports.optional(), None);
        assert_eq!(ports.finish(), Some(()));
    }

    crate::define_operator!(owned Lists,"test.private","Lists",1,
        inputs [x],optional [],outputs [y],optional [],
        attributes [axes:Vec<i64>="axes"=>return None,scales:Vec<f32>="scales"=>vec![]]);
    #[test]
    fn list_attributes_keep_type_order_and_ownership() {
        let op = Lists {
            x: ValueId(1),
            y: ValueId(2),
            axes: vec![-1, i64::MAX, 0],
            scales: vec![0.5, 2.],
        };
        let mut node = op.clone().into_node();
        let decoded = Lists::parse(&node, 1).unwrap();
        node.attributes.remove("scales");
        assert!(Lists::parse(&node, 1).unwrap().scales.is_empty());
        node.attributes
            .insert("axes".into(), Attribute::Floats(vec![1.]));
        assert!(Lists::parse(&node, 1).is_none());
        node.attributes.remove("axes");
        assert!(Lists::parse(&node, 1).is_none());
        drop(node);
        assert_eq!(decoded, op);
    }
    crate::define_operator!(Projection,"test.private","Projection",1,
        inputs [x,w], optional [bias,residual], outputs [y], optional [sum],
        attributes [alpha:f32="alpha"=>1.0]);
    #[test]
    fn slots_and_defaults() {
        let mut n = Node::new(
            NodeId(7),
            "Projection",
            vec![Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(4)],
        )
        .with_domain("test.private");
        let op = Projection::parse(&n, 1).unwrap();
        assert_eq!(op.alpha, 1.0);
        assert!(Projection::parse(&n, 2).is_none());
        n.push_input(None);
        assert_eq!(Projection::parse(&n, 1), Some(op));
        n.push_input(Some(ValueId(3)));
        let extended = Projection {
            residual: Some(ValueId(3)),
            ..op
        };
        assert_eq!(Projection::parse(&n, 1), Some(extended));
        assert_eq!(Projection::parse(&extended.into_node(), 1), Some(extended));
        n.attributes.insert("alpha".into(), Attribute::Int(1));
        assert!(Projection::parse(&n, 1).is_none());
    }
}
