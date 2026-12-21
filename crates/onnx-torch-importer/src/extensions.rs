//! Opt-in lowering of linked, pure tensor operators in a PT2 import.

use std::{
    collections::{BTreeMap, HashMap},
    num::NonZeroU32,
};

use nxrt_ir::{DataType, Dim, Shape, ValueId};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits, Module, OpBuilder, Value},
    nn::Activation,
};

use crate::{
    ImportError, ImportOptions, ImportedProgram, Pt2Archive, Result, import_from_archive,
    ops::{LoweringCtx, is_stripped_node, is_supported_target},
    schema::Argument,
    signature::tensor_meta_to_ir,
};

/// One tensor operand in PT2 schema order.
pub struct TensorOperand<'a> {
    pub name: &'a str,
    pub value: Value,
}

/// Scoped emission for pure, attribute-free tensor decompositions. V1 does
/// not expose arbitrary nodes, constants, subgraphs, writes, or random effects.
pub struct PureTensorOps<'a> {
    ops: OpBuilder<'a>,
    expected: &'a [(DataType, Shape)],
}

impl PureTensorOps<'_> {
    /// Expected output dtypes and shapes in the staged graph's dimension namespace.
    pub fn expected_outputs(&self) -> &[(DataType, Shape)] {
        self.expected
    }

    pub fn silu(&mut self, input: Value) -> nxrt_mobius::Result<Value> {
        Activation::Silu.forward(&mut self.ops, input)
    }

    pub fn mul(&mut self, a: &Value, b: &Value) -> nxrt_mobius::Result<Value> {
        self.ops.mul(a, b)
    }

    pub fn add(&mut self, a: &Value, b: &Value) -> nxrt_mobius::Result<Value> {
        self.ops.add(a, b)
    }
}

type Lower = dyn Fn(&mut PureTensorOps<'_>, &[TensorOperand<'_>]) -> nxrt_mobius::Result<Vec<Value>>
    + Send
    + Sync;

/// Application-local custom decompositions, frozen while an import borrows them.
#[derive(Default)]
pub struct TorchLowerings {
    ops: BTreeMap<String, BTreeMap<NonZeroU32, Box<Lower>>>,
}

impl TorchLowerings {
    /// Register the exact `namespace.op.overload` and source schema revision.
    /// The app attests that the source operator is pure: no mutation, observable
    /// aliasing, RNG, I/O, or other effects. PT2 does not carry that contract.
    pub fn register_pure(
        &mut self,
        target: &str,
        revision: NonZeroU32,
        lower: impl Fn(&mut PureTensorOps<'_>, &[TensorOperand<'_>]) -> nxrt_mobius::Result<Vec<Value>>
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        let mut parts = target.split('.');
        let valid = |part: &str| {
            part.as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
                && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        };
        let registration_error = |detail| ImportError::Lowering {
            target: target.into(),
            node: "registry".into(),
            detail,
        };
        let custom = match (parts.next(), parts.next(), parts.next(), parts.next()) {
            (Some(ns), Some(op), Some(overload), None) => {
                !matches!(ns, "aten" | "prims" | "prim" | "torch" | "higher_order")
                    && valid(ns)
                    && valid(op)
                    && valid(overload)
                    && !op.ends_with('_')
                    && overload != "out"
            }
            _ => false,
        };
        if !custom || is_supported_target(target) || is_stripped_node(target) {
            return Err(registration_error(
                "register a non-built-in namespace.op.overload without in-place or out semantics"
                    .into(),
            ));
        }
        let versions = self.ops.entry(target.into()).or_default();
        let std::collections::btree_map::Entry::Vacant(entry) = versions.entry(revision) else {
            return Err(registration_error(format!(
                "duplicate source revision {revision}; register this lowering once"
            )));
        };
        entry.insert(Box::new(lower));
        Ok(())
    }

    /// Import bytes using the explicitly selected custom schema revision. Built-in
    /// operators retain their normal built-in interpretation.
    pub fn import_bytes(
        &self,
        bytes: &[u8],
        options: &ImportOptions,
        revision: NonZeroU32,
    ) -> Result<ImportedProgram> {
        let mut archive = Pt2Archive::from_bytes(bytes)?;
        import_from_archive(
            &mut archive,
            options,
            nxrt_loader::WeightStore::new(),
            false,
            Some(SelectedLowerings {
                registry: self,
                revision,
            }),
        )
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SelectedLowerings<'a> {
    registry: &'a TorchLowerings,
    revision: NonZeroU32,
}

impl SelectedLowerings<'_> {
    pub(crate) fn contains(self, target: &str) -> bool {
        self.registry.ops.contains_key(target)
    }

    pub(crate) fn lower(self, ctx: &mut LoweringCtx<'_, '_>) -> Option<Result<Vec<ValueId>>> {
        let versions = self.registry.ops.get(&ctx.canonical_target)?;
        Some(match versions.get(&self.revision) {
            Some(lower) => expand(ctx, lower.as_ref()),
            None => Err(ctx.err(format!(
                "custom source revision {} is unavailable; select a registered revision from {:?}",
                self.revision,
                versions.keys().collect::<Vec<_>>()
            ))),
        })
    }
}

fn expand(ctx: &mut LoweringCtx<'_, '_>, lower: &Lower) -> Result<Vec<ValueId>> {
    // Validate the source and build a bounded temporary graph. Nothing is inlined
    // into the PT2 graph until every result agrees with the exported tensor facts.
    let mut stage = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 0,
    });
    let mut symbols = HashMap::new();
    let mut local_shape = |stage: &mut GraphBuilder, shape: &[Dim]| -> nxrt_mobius::Result<Shape> {
        shape
            .iter()
            .map(|dim| match *dim {
                Dim::Static(_) => Ok(*dim),
                Dim::Symbolic(id) => {
                    let local = stage.symbol(&format!("source_{}", id.0))?;
                    symbols.insert(local, *dim);
                    Ok(local)
                }
            })
            .collect()
    };
    let mut input_ids = Vec::new();
    let mut inputs = Vec::new();
    for (index, input) in ctx.node.inputs.iter().enumerate() {
        let Argument::AsTensor(tensor) = &input.arg else {
            return Err(ctx.err(format!(
                "custom lowering input {index} ({:?}) is not a tensor; export without attributes, optional values or container arguments",
                input.name
            )));
        };
        let id = *ctx.env.get(&tensor.name).ok_or_else(|| ctx.err(format!(
            "custom lowering input {index} refers to absent tensor {:?}; export a topologically sorted PT2 graph", tensor.name
        )))?;
        let dtype = ctx.builder.dtype(id);
        let shape = ctx.builder.known_shape(id)
            .filter(|_| dtype != DataType::Undefined && !ctx.builder.is_complex(id) && !ctx.builder.is_sequence(id))
            .ok_or_else(|| ctx.err(format!(
                "custom lowering input {index} requires a ranked non-complex tensor with known dtype"
            )))?;
        let shape = local_shape(&mut stage, shape).map_err(|error| ctx.err(error.to_string()))?;
        let value = stage
            .input(&format!("input_{index}"), dtype, shape)
            .map_err(|error| ctx.err(error.to_string()))?;
        inputs.push(TensorOperand {
            name: &input.name,
            value,
        });
        input_ids.push(id);
    }
    let mut expected = Vec::new();
    for output in &ctx.node.outputs {
        let Argument::AsTensor(tensor) = output else {
            return Err(ctx.err("custom lowering requires plain tensor outputs; export without optional, token, or container results"));
        };
        let meta = ctx.fx_tensor_values.get(&tensor.name).ok_or_else(|| {
            ctx.err(format!(
                "missing TensorMeta for custom output {:?}; export result dtype and shape",
                tensor.name
            ))
        })?;
        let (dtype, shape, complex) = tensor_meta_to_ir(ctx.builder.graph, meta, &tensor.name)?;
        if complex || dtype == DataType::Undefined {
            return Err(ctx.err(format!(
                "custom output {:?} needs a non-complex dtype",
                tensor.name
            )));
        }
        let shape = local_shape(&mut stage, &shape).map_err(|error| ctx.err(error.to_string()))?;
        expected.push((dtype, shape));
    }
    if expected.is_empty() {
        return Err(ctx.err("custom lowering needs at least one tensor output; effect-only operators are unsupported"));
    }

    let values = lower(
        &mut PureTensorOps {
            ops: stage.ops(),
            expected: &expected,
        },
        &inputs,
    )
    .map_err(|source| ImportError::CustomLowering {
        node: ctx.node_label.clone(),
        target: ctx.node.target.clone(),
        source,
    })?;
    if values.len() != expected.len() {
        return Err(ctx.err(format!(
            "custom lowering returned {} tensor results, expected {}; return one value per source output",
            values.len(), expected.len()
        )));
    }
    for (index, value) in values.iter().enumerate() {
        stage
            .output(&format!("result_{index}"), value)
            .map_err(|error| ctx.err(error.to_string()))?;
    }
    let stage = stage.finish().map_err(|error| ctx.err(error.to_string()))?;
    for (index, (&id, (dtype, shape))) in stage.outputs().iter().zip(&expected).enumerate() {
        let actual = stage.value(id);
        if !stage.value_shape_is_known(id)
            || actual.dtype() != *dtype
            || actual.shape() != shape.as_slice()
        {
            return Err(ctx.err(format!(
                "custom output {index} has {:?} {:?}, expected {dtype:?} {shape:?}; preserve the source result dtype and symbolic extents",
                actual.dtype(), actual.shape()
            )));
        }
    }
    let mut map: HashMap<_, _> = stage.inputs().iter().copied().zip(input_ids).collect();
    for node in stage
        .topological_order()
        .map_err(|error| ctx.err(error.to_string()))?
    {
        let node = stage.node(node);
        let inputs = node.inputs().iter().map(|input| {
            input.and_then(|id| map.get(&id).copied()).map(Some).ok_or_else(|| {
                ctx.err("custom lowering emitted an unbound operand; use only the scoped tensor inputs")
            })
        }).collect::<Result<Vec<_>>>()?;
        let [Some(local)] = node.outputs() else {
            return Err(ctx.err(
                "custom lowering emitted a non-tensor node; use the scoped tensor operations",
            ));
        };
        let value = stage.value(*local);
        let shape = value.shape().iter().map(|dim| match dim {
            Dim::Static(_) => Some(*dim),
            Dim::Symbolic(_) => symbols.get(dim).copied(),
        }).collect::<Option<Shape>>().filter(|_| stage.value_shape_is_known(*local))
            .ok_or_else(|| ctx.err(format!(
                "custom lowering could not infer {:?} extents from source inputs; use compatible static or equal symbolic dimensions",
                node.op_type
            )))?;
        let attrs = node
            .attributes
            .iter()
            .map(|(key, attr)| (key.as_str(), attr.clone()))
            .collect();
        let global = ctx
            .builder
            .emit1(&node.op_type, inputs, value.dtype(), attrs);
        ctx.builder.set_value_meta(global, value.dtype(), shape);
        map.insert(*local, global);
    }
    stage
        .outputs()
        .iter()
        .map(|id| {
            map.get(id).copied().ok_or_else(|| {
                ctx.err(
                    "custom lowering returned an unbound result; use a value from the scoped graph",
                )
            })
        })
        .collect()
}
