//! Decode operands inside bounded matrix tiles; never construct an expanded expert bank.

use std::collections::BTreeMap;

use crate::engine::{MlxError, TensorRef, TranslationContext};
use crate::mlx::{Array, metal::Kernel};
use crate::sys::mlx;

pub(crate) const SMALL_GROUP_ROWS: i32 = 4;

enum RoutingValues {
    ValidatedHost(Vec<i64>),
    ProvenDevice,
}

pub(crate) struct Routing {
    pub indices: mlx::mlx_array,
    values: RoutingValues,
    pub selections: i32,
}

pub(crate) fn device_matvec_geometry(m: i32, slots: i32, n: i32, k_contiguous: bool) -> bool {
    m > 0
        && slots > 0
        && n > 0
        && k_contiguous
        && m.checked_mul(slots)
            .and_then(|routes| routes.checked_mul(n))
            .and_then(|total| total.checked_mul(32))
            .is_some()
}

impl Routing {
    /// Caller verified local TopK provenance, live expert extent and vector grid.
    pub(crate) fn proven_device(indices: mlx::mlx_array, selections: i32) -> Self {
        Self {
            indices,
            selections,
            values: RoutingValues::ProvenDevice,
        }
    }
}

pub(crate) fn read_routing(
    ctx: &mut TranslationContext,
    input: &TensorRef,
    groups: i32,
) -> Result<Routing, MlxError> {
    let indices = ctx.resolve(input)?;
    let shape = ctx.shape_of(indices);
    if shape.len() != 2
        || !matches!(
            ctx.dtype_of(indices),
            mlx::mlx_dtype__MLX_INT32 | mlx::mlx_dtype__MLX_INT64
        )
    {
        return Err("GroupedMatMul: supply an int32 or int64 [M,S] group_indices tensor".into());
    }
    let values = ctx.read_ints_eval(input)?;
    if values.len() != (i64::from(shape[0]) * i64::from(shape[1])) as usize {
        return Err(
            "GroupedMatMul: incomplete routing input; supply all [M,S] group_indices".into(),
        );
    }
    if let Some((index, value)) = values
        .iter()
        .enumerate()
        .find(|&(_, &v)| v < 0 || v >= i64::from(groups))
    {
        return Err(format!(
            "GroupedMatMul: group_indices[{index}]={value} is outside [0,{groups}); correct the expert IDs to match the weight bank"
        ));
    }
    Ok(Routing {
        indices: ctx.contiguous(indices)?,
        values: RoutingValues::ValidatedHost(values),
        selections: shape[1],
    })
}

struct Batches {
    routes: mlx::mlx_array,
    experts: mlx::mlx_array,
    starts: mlx::mlx_array,
    count: i32,
    maximum: i32,
}

fn batches(ctx: &mut TranslationContext, routing: &Routing) -> Option<Batches> {
    let RoutingValues::ValidatedHost(values) = &routing.values else {
        return None;
    };
    let mut groups = BTreeMap::<i32, Vec<i32>>::new();
    for (route, &expert) in values.iter().enumerate() {
        groups.entry(expert as i32).or_default().push(route as i32);
    }
    let count = groups.len() as i32;
    let maximum = groups.values().map(Vec::len).max().unwrap_or(0) as i32;
    let mut experts = Vec::with_capacity(groups.len());
    let mut routes = Vec::with_capacity(values.len());
    let mut starts = vec![0];
    for (expert, entries) in groups {
        experts.push(expert);
        routes.extend(entries);
        starts.push(routes.len() as i32);
    }
    let mut array = |values: &[i32]| {
        ctx.keep(Array::from_data(
            values.as_ptr().cast(),
            &[values.len() as i32],
            mlx::mlx_dtype__MLX_INT32,
        ))
    };
    Some(Batches {
        routes: array(&routes),
        experts: array(&experts),
        starts: array(&starts),
        count,
        maximum,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelKind {
    GroupedN,
    Matvec,
    Tiled,
}

// Production path marks are deliberately disabled without tracing. Tests observe the actual
// successful dispatch choice directly, without changing tracing or process-global environment.
#[cfg(test)]
thread_local! {
    static TEST_KERNEL_KIND: std::cell::Cell<Option<KernelKind>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn take_test_kernel_kind() -> Option<KernelKind> {
    TEST_KERNEL_KIND.with(std::cell::Cell::take)
}

pub(crate) struct Matmul<'a> {
    /// x, w, xscale, wscale, xzero, wzero; unused parameters are scalar placeholders.
    pub operands: [mlx::mlx_array; 6],
    pub m: i32,
    pub k: i32,
    pub n: i32,
    pub routing: Option<&'a Routing>,
    /// Load-order hint; the reader still maps every element to its source address.
    pub k_contiguous: bool,
    /// Plain row-major activations and one integer byte per QDQ weight.
    pub direct_int8: bool,
    pub header: &'a str,
    pub shape: &'a [i32],
    pub dtype: mlx::mlx_dtype,
}

impl Matmul<'_> {
    pub fn run(
        &self,
        ctx: &mut TranslationContext,
    ) -> Result<Option<(mlx::mlx_array, KernelKind)>, MlxError> {
        let s = self.routing.map_or(1, |r| r.selections);
        let Some(routes) = self.m.checked_mul(s) else {
            return Ok(None);
        };
        let Some(total) = routes.checked_mul(self.n) else {
            return Ok(None);
        };
        if total == 0 || self.k == 0 {
            return Ok(None);
        }
        let mut templates = vec![
            ("M", self.m),
            ("K", self.k),
            ("N", self.n),
            ("S", s),
            ("GROUPED", i32::from(self.routing.is_some())),
            ("K_CONTIGUOUS", i32::from(self.k_contiguous)),
        ];
        let device_routes = self
            .routing
            .is_some_and(|r| matches!(r.values, RoutingValues::ProvenDevice));
        const KERNELS: &[KernelKind] =
            &[KernelKind::Matvec, KernelKind::GroupedN, KernelKind::Tiled];
        let Some(choice) = nxrt_ep_api::registry::select_kernel(KERNELS, |kind| match kind {
            KernelKind::Matvec => {
                self.k_contiguous
                    && (routes <= SMALL_GROUP_ROWS || device_routes)
                    && total.checked_mul(32).is_some()
            }
            // For small routed products, read the checked IDs directly.
            // Each route rereads K*N weight bytes. Limit that logical work
            // to 32 MiB even for wide banks. On the 256x128 route sweep
            // the tiled reader overtakes this path between 1024 and 2048.
            KernelKind::GroupedN => {
                self.direct_int8
                    && !self.k_contiguous
                    && self.routing.is_some()
                    && !device_routes
                    && routes <= 1024
                    && i64::from(total) * i64::from(self.k) <= 32 * 1024 * 1024
                    && self.k <= 256
                    && self.n >= 32
            }
            KernelKind::Tiled => true,
        }) else {
            return Ok(None);
        };
        let kind = *choice.implementation;
        let [x, w, xscale, wscale, xzero, wzero] = self.operands;
        let mut inputs = Vec::with_capacity(9);
        inputs.extend([("x", x), ("w", w)]);
        if kind != KernelKind::GroupedN {
            inputs.extend([
                ("xscale", xscale),
                ("wscale", wscale),
                ("xzero", xzero),
                ("wzero", wzero),
            ]);
        }
        let (grid, group, name, source) = if kind == KernelKind::Matvec {
            let indices = self
                .routing
                .map_or_else(|| ctx.scalar_i32(0), |r| r.indices);
            inputs.push(("indices", indices));
            let threads = total * 32;
            (
                [threads, 1, 1],
                [threads.min(256), 1, 1],
                c"mlx_weight_matvec",
                include_str!("../../metal/matmul/weight_matvec.metal"),
            )
        } else if kind == KernelKind::GroupedN {
            let routing = self.routing.expect("selected grouped reader");
            inputs.extend([("wscale", wscale), ("wzero", wzero)]);
            inputs.push(("indices", routing.indices));
            (
                [self.n, routes, 1],
                [128.min(self.n), 1, 1],
                c"mlx_qdq_grouped_n",
                include_str!("../../metal/qdq/grouped_n.metal"),
            )
        } else {
            let batches = if let Some(routing) = self.routing {
                let Some(batches) = batches(ctx, routing) else {
                    return Ok(None);
                };
                batches
            } else {
                let zero = ctx.scalar_i32(0);
                Batches {
                    routes: zero,
                    experts: zero,
                    starts: zero,
                    count: 1,
                    maximum: self.m,
                }
            };
            let Some(grid_x) = ((self.n - 1) / 32 + 1).checked_mul(128) else {
                return Ok(None);
            };
            let tile_m = if batches.maximum >= 16 { 32 } else { 8 };
            templates.push(("TILE_M", tile_m));
            inputs.extend([
                ("routes", batches.routes),
                ("experts", batches.experts),
                ("starts", batches.starts),
            ]);
            (
                [grid_x, (batches.maximum - 1) / tile_m + 1, batches.count],
                [128, 1, 1],
                c"mlx_weight_tiled_matmul",
                include_str!("../../metal/matmul/weight_matmul.metal"),
            )
        };
        // BF16's exponent range must not be restricted to FP16.
        let tile_type = if self.dtype == mlx::mlx_dtype__MLX_FLOAT16 {
            "half"
        } else {
            "float"
        };
        let header = format!("using mlx_weight_tile = {tile_type};\n{}", self.header);
        let y = Kernel {
            name,
            source,
            header: &header,
            templates: &templates,
            shape: self.shape,
            dtype: self.dtype,
            grid,
            group,
        }
        .run(ctx, &inputs)?;
        #[cfg(test)]
        TEST_KERNEL_KIND.with(|observed| observed.set(Some(kind)));
        Ok(Some((y, kind)))
    }
}
