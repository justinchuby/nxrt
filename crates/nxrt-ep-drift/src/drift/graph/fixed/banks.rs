//! Affine tables, compact RHS scores and top-k routing. The omitted
//! constants have been checked by the source matcher and become attributes.
use super::*;

nxrt_ir::define_operator!(pub(in crate::drift::graph) Product,crate::drift::DRIFT_DOMAIN,"AffineProjection",1,
 inputs [activation,words,scales,offsets],optional [],outputs [output],optional [],
 attributes [bits:i64="bits"=>return None,group_width:i64="group_width"=>return None]);
nxrt_ir::define_operator!(pub(in crate::drift::graph) Embedding,crate::drift::DRIFT_DOMAIN,"AffineEmbedding",1,
 inputs [indices,words,scales,offsets],optional [],outputs [output],optional [],
 attributes [bits:i64="bits"=>return None,group_width:i64="group_width"=>return None]);
nxrt_ir::define_operator!(pub(in crate::drift::graph) Scores,crate::drift::DRIFT_DOMAIN,"PackedRhsScores",1,
 inputs [left,right],optional [mask],outputs [output],optional [],
 attributes [relu:i64="relu"=>0,sum_heads:i64="sum_heads"=>0,scale:f32="scale"=>1.]);
nxrt_ir::define_operator!(pub(in crate::drift::graph) PaddedTopK,crate::drift::DRIFT_DOMAIN,"PaddedTopK",1,
 inputs [scores],optional [],outputs [values,indices],optional [],
 attributes [width:i64="width"=>return None,fill_bits:i64="fill_bits"=>return None,largest:i64="largest"=>return None,k:i64="k"=>return None]);
nxrt_ir::define_operator!(pub(in crate::drift::graph) Router,crate::drift::DRIFT_DOMAIN,"NormalizedRouter",1,
 inputs [scores],optional [],outputs [weights,indices],optional [],
 attributes [floor:f32="floor"=>return None]);

#[derive(Clone, Copy)]
pub(in crate::drift::graph) struct Table {
    pub input: ValueId,
    pub words: ValueId,
    pub scales: ValueId,
    pub offsets: ValueId,
    pub output: ValueId,
    pub bits: usize,
    pub group_width: usize,
    pub groups: usize,
    pub rows: usize,
}

fn ports(g: &Graph, vs: impl IntoIterator<Item = ValueId>) -> Option<()> {
    let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
    for v in vs {
        layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
        tensor(g, v).ok()?;
        let n = nxrt_ir::checked_numel(&logical_shape(g, v).ok()?)?;
        if n == 0 || n > i32::MAX as usize {
            return None;
        }
    }
    Some(())
}
impl Product {
    fn table(self, g: &Graph, lookup: bool) -> Option<Table> {
        let Self {
            activation: input,
            words,
            scales,
            offsets,
            output,
            bits,
            group_width,
        } = self;
        let bits = usize::try_from(bits).ok()?;
        let group_width = usize::try_from(group_width).ok()?;
        if !cfg!(target_endian = "little")
            || !matches!(bits, 2 | 4 | 8)
            || group_width == 0
            || !group_width.is_multiple_of(32 / bits)
        {
            return None;
        }
        ports(g, [input, words, scales, offsets, output])?;
        let dtype = g.value(output).dtype();
        crate::elementwise::narrow_format(dtype)?;
        let [rows, groups, stride] = *logical_shape(g, words).ok()?.as_slice() else {
            return None;
        };
        if stride != group_width / (32 / bits) || g.value(words).dtype() != DataType::Uint32 {
            return None;
        }
        for v in [scales, offsets] {
            if g.value(v).dtype() != dtype || logical_shape(g, v).ok()? != [rows, groups, 1] {
                return None;
            }
        }
        let width = groups.checked_mul(group_width)?;
        if rows.checked_mul(width)? > i32::MAX as usize {
            return None;
        }
        let x = logical_shape(g, input).ok()?;
        let y = logical_shape(g, output).ok()?;
        if lookup {
            let [batch, seq] = *x.as_slice() else {
                return None;
            };
            if g.value(input).dtype() != DataType::Int64 || y != [batch, seq, groups, group_width] {
                return None;
            }
        } else {
            if g.value(input).dtype() != dtype {
                return None;
            }
            let b = [rows, width];
            let geo = nxrt_ir::gemm::GemmGeometry::new(&x, &b, false, true, true).ok()?;
            geo.validate_output(&x, &b, &y).ok()?;
        }
        Some(Table {
            input,
            words,
            scales,
            offsets,
            output,
            bits,
            group_width,
            groups,
            rows,
        })
    }
}
impl Embedding {
    fn table(self, g: &Graph) -> Option<Table> {
        Product {
            activation: self.indices,
            words: self.words,
            scales: self.scales,
            offsets: self.offsets,
            output: self.output,
            bits: self.bits,
            group_width: self.group_width,
        }
        .table(g, true)
    }
}
impl PaddedTopK {
    pub(in crate::drift::graph) fn threads(self, device: &ffi::NxrtDriftDeviceInfo) -> Option<u32> {
        // One key and one index per slot, plus a maximum per subgroup.
        let bytes = 8 * (self.width as u32).next_power_of_two();
        [512, 128].into_iter().find(|&threads| {
            (threads == 128 || self.width >= 1024)
                && crate::drift::builder::supports_x(device, threads)
                && bytes + 4 * (threads / 32) <= device.max_workgroup_bytes
        })
    }

    pub(in crate::drift::graph) fn valid(self, g: &Graph) -> Option<()> {
        ports(g, [self.scores, self.values, self.indices])?;
        let mut shape = logical_shape(g, self.scores).ok()?;
        let [1, _, w, n] = crate::bhwc(&shape)? else {
            return None;
        };
        let k = usize::try_from(self.k).ok()?;
        *shape.last_mut()? = k;
        u32::try_from(self.fill_bits).ok()?;
        (matches!(self.largest, 0 | 1)
            && (512..=2048).contains(&self.width)
            && (64..self.width).contains(&i64::from(n))
            && (64..=self.width).contains(&self.k)
            && w as u32 <= u32::MAX / 512
            && g.value(self.scores).dtype() == DataType::Float32
            && g.value(self.values).dtype() == DataType::Float32
            && g.value(self.indices).dtype() == DataType::Int64
            && logical_shape(g, self.values).ok()? == shape
            && logical_shape(g, self.indices).ok()? == shape)
            .then_some(())
    }
}
impl Router {
    pub(in crate::drift::graph) fn geometry(self, g: &Graph) -> Option<(usize, usize)> {
        ports(g, [self.scores, self.weights, self.indices])?;
        let [rows, channels] = *logical_shape(g, self.scores).ok()?.as_slice() else {
            return None;
        };
        let [r, k] = *logical_shape(g, self.weights).ok()?.as_slice() else {
            return None;
        };
        (r == rows
            && (128..=1024).contains(&channels)
            && channels % 128 == 0
            && (4..=16).contains(&k)
            && k % 4 == 0
            && self.floor.is_finite()
            && self.floor > 0.
            && g.value(self.weights).dtype() == DataType::Float32
            && g.value(self.scores).dtype() == DataType::Float32
            && g.value(self.indices).dtype() == DataType::Int64
            && logical_shape(g, self.indices).ok()? == [rows, k])
        .then_some((channels, k))
    }
}
impl Scores {
    pub(in crate::drift::graph) fn call(self) -> Node {
        let n = self.into_node();
        if self.mask.is_some() {
            n
        } else {
            n.with_inputs(vec![Some(self.left), Some(self.right)])
        }
    }
    fn valid(self, g: &Graph) -> Option<()> {
        ports(
            g,
            [self.left, self.right, self.output]
                .into_iter()
                .chain(self.mask),
        )?;
        let [1, q, h, d] = *logical_shape(g, self.left).ok()?.as_slice() else {
            return None;
        };
        let [1, k, depth] = *logical_shape(g, self.right).ok()?.as_slice() else {
            return None;
        };
        let align = match g.value(self.right).dtype() {
            DataType::Float32 if q <= 16 && self.mask.is_some() => 4,
            DataType::Float16 => 8,
            DataType::Float8E4M3FN => 16,
            _ => return None,
        };
        if d != depth
            || d % align != 0
            || q > 16384
            || g.value(self.left).dtype() != DataType::Float32
            || g.value(self.output).dtype() != DataType::Float32
            || !matches!((self.relu, self.sum_heads), (0 | 1, 0) | (1, 1))
            || !self.scale.is_finite()
            || self.scale <= 0.
        {
            return None;
        }
        let y = logical_shape(g, self.output).ok()?;
        if self.sum_heads == 1 {
            if !(2..=8).contains(&h) || y != [1, q, k] {
                return None;
            }
        } else if y != [1, q, h, k] {
            return None;
        }
        if let Some(mask) = self.mask {
            if self.sum_heads != 1
                || g.value(mask).dtype() != DataType::Bool
                || logical_shape(g, mask).ok()? != y
            {
                return None;
            }
        } else if self.scale != 1. {
            return None;
        }
        Some(())
    }
}
macro_rules! register {
 ($($name:ident,$op:ident,$validate:expr;)+)=>{$(
 pub(super) struct $name;
 impl nxrt_ep_api::registry::KernelSpec for $name{
    type Op<'g>=$op;
    type Context=Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] = &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self,op:&$op,g:&Graph)->bool{($validate)(*op,g)}
 }
 )+};
}
register! {
    Dot,Product,|p:Product,g|p.table(g,false).is_some();
    Lookup,Embedding,|p:Embedding,g|p.table(g).is_some();
    PaddedRank,PaddedTopK,|p:PaddedTopK,g|p.valid(g).is_some();
    Rank,Router,|p:Router,g|p.geometry(g).is_some();
    Packed,Scores,|p:Scores,g|p.valid(g).is_some();
}
pub(super) fn projection(g: &Graph, n: &Node) -> Option<Table> {
    select_typed_node(&[Dot], g, n, g)?.op.table(g, false)
}

pub(super) fn embedding(g: &Graph, n: &Node) -> Option<Table> {
    select_typed_node(&[Lookup], g, n, g)?.op.table(g)
}
