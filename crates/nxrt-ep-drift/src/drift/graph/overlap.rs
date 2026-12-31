//! Project long temporal upsampling windows directly into the final waveform.
//! A group holds 64 input positions by 64 (output channel, tap) pairs.
use super::*;

fn supports([ic, iw, oc, ow, kw]: [usize; 5], [sw, pl, pr]: [i32; 3]) -> bool {
    matches!(sw, 2 | 4 | 8)
        && pl == sw / 2
        && pr == pl
        && kw == 2 * sw as usize
        && ic >= 64
        && ic.is_multiple_of(16)
        && iw >= 64
        && iw.is_multiple_of(4)
        && iw.checked_mul(sw as usize) == Some(ow)
        && ow <= i32::MAX as usize - 448
        && oc
            .checked_mul(kw)
            .is_some_and(|n| n > 0 && n.is_multiple_of(64) && n <= i32::MAX as usize)
}

pub(super) fn project(
    builder: &mut Builder,
    input: &Value,
    filter: &Value,
    bias: Option<&Value>,
    dims: [usize; 5],
    geometry: [i32; 3],
) -> Result<Option<Value>> {
    if !supports(dims, geometry)
        || !builder.supports_tensor_ops()?
        || !builder.supports_x_workgroup(128)?
        || builder.max_workgroup_bytes()? < 16384
    {
        return Ok(None);
    }
    let [ic, iw, oc, ow, kw] = dims;
    let [sw, pl, _] = geometry;
    let channels = 64 / kw;
    let weights = builder.reshape(filter, [1, 1, ic as i32, (oc * kw) as i32])?;
    let bias = bias
        .map(|b| builder.reshape(b, [1, 1, 1, oc as i32]))
        .transpose()?;
    let mut ports = vec![(c"src", input), (c"filter", &weights)];
    let init = if let Some(b) = bias.as_ref() {
        ports.push((c"bias", b));
        "args.bias.Read(0,0,c/4,0)[c%4]"
    } else {
        "0.0f"
    };
    // Retire 56 positions. Four spare positions per side keep the two
    // overlapping taps in range while staging complete float4 rows.
    // After the reduction the same storage holds the projection. Each
    // channel writes 56 * stride / 4 vectors, 448 vectors across the group.
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
 int start=ucl::GetGroupId<1>()*56;
 int first=clamp(start-4,0,{iw}-64);
 int base=ucl::GetGroupId<2>()*{channels};
 int lid=ucl::GetLocalId<0>();
 threadgroup float tile[4096];
 using Matrix=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>;
 auto wt=Matrix(tile,dextents<int32_t,2>(16,64));
 auto xt=Matrix(tile+1024,dextents<int32_t,2>(64,16));
 mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64,64,16,false,false,false,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroups<4>> mm;
 auto acc=mm.get_destination_cooperative_tensor<Matrix,Matrix,float>();
 for(int i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
 for(int k=0;k<{ic};k+=16) {{
   for(int i=lid;i<256;i+=128) {{
     int c=i%16;
     int v=i/16;
     float4 w=args.filter.Read(k+c,0,base*{kw}/4+v,0);
     for(int j=0;j<4;++j) tile[(v*4+j)*16+c]=w[j];
     *reinterpret_cast<threadgroup float4*>(tile+1024+c*64+v*4)=args.src.Read(k+c,0,first/4+v,0);
   }}
   ucl::SyncThreads<WorkGroup, Local>();
   mm.run(wt,xt,acc);
   ucl::SyncThreads<WorkGroup, Local>();
 }}
 auto dst=Matrix(tile,dextents<int32_t,2>(64,64));
 acc.store(dst);
 ucl::SyncThreads<WorkGroup, Local>();
 for(int p=ucl::GetLocalId<0>();p<448;p+=128) {{
    int row=p/(14*{sw});
    int c=base+row;
    int ox=start*{sw}+4*(p%(14*{sw}));
    if(ox>={ow}) continue;
    float4 y=float4({init});
    for(int j=0;j<4;++j) {{
       int t=ox+j+{pl};
       int ix=t/{sw};
       int offset=(row*{kw}+t%{sw})*64;
       if(ix<{iw}) y[j]+=tile[offset+ix-first];
       if(ix>0) y[j]+=tile[offset+{sw}*64+ix-1-first];
    }}
    args.output.Write(y,c,0,ox/4,0);
 }}
}}
"#
    );
    let output = Tensor::new([1, 1, oc as i32, ow as i32], Scalar::F32)?;
    // SAFETY: each projection starts on a full 64-column input window.
    // The channel count divides into whole groups, taps span two strides,
    // and the output guard discards unused lanes of the last window.
    let values = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(c"output", output)],
            Some([128, iw.div_ceil(56) as u32, (oc / channels) as u32]),
            Some([128, 1, 1]),
        )
    }?;
    Ok(Some(values[0].clone()))
}

#[test]
fn projection_requires_two_phases_and_complete_vectors() {
    assert!(supports([128, 720000, 128, 1440000, 4], [2, 1, 1]));
    for dims in [
        [65, 64, 16, 128, 4],
        [64, 60, 16, 120, 4],
        [64, 65, 16, 130, 4],
        [64, 64, 17, 128, 4],
        [64, 64, 16, 129, 4],
        [64, 64, 16, 128, 8],
    ] {
        assert!(!supports(dims, [2, 1, 1]));
    }
    assert!(!supports([64, 64, 16, 128, 4], [2, 0, 2]));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_overlap_projection_handles_halos_and_partial_windows() -> anyhow::Result<()> {
    for (stride, n, bias) in [
        (2usize, 62504usize, true),
        (4, 31300, false),
        (8, 15628, true),
    ] {
        let (ic, oc, k) = (64usize, 64usize, 2 * stride);
        let pad = stride / 2;
        assert!(supports(
            [ic, n, oc, n * stride, k],
            [stride as i32, pad as i32, pad as i32]
        ));
        check_projection([oc, n, k], [stride, pad, pad], bias)?;
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn check_projection(
    [oc, n, k]: [usize; 3],
    [stride, left, right]: [usize; 3],
    bias: bool,
) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, static_shape};
    let ic = 64;
    let width = (n - 1) * stride + k - left - right;
    assert!(!transpose_columns_fit(oc * k, n));
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, w, y] = [[1, ic, n], [ic, oc, k], [1, oc, width]]
        .map(|s| g.create_value(DataType::Float32, static_shape(s)));
    let mut inputs = vec![x, w];
    let b = (0..oc)
        .map(|c| if bias { c as f32 } else { 0. })
        .collect::<Vec<_>>();
    if bias {
        inputs.push(g.create_value(DataType::Float32, static_shape([oc])));
    }
    g.set_inputs(inputs.clone());
    g.set_outputs(vec![y]);
    let mut conv = Node::new(
        NodeId(0),
        "ConvTranspose",
        inputs.into_iter().map(Some).collect(),
        vec![y],
    );
    conv.attributes.insert(
        "pads".into(),
        Attribute::Ints(vec![left as i64, right as i64]),
    );
    conv.attributes
        .insert("strides".into(), Attribute::Ints(vec![stride as i64]));
    g.insert_node(conv);
    let mut input = vec![0.; ic * n];
    let weights = (0..ic * oc * k)
        .map(|j| (j % 13) as f32 - 6.)
        .collect::<Vec<_>>();
    let mut expected = b
        .iter()
        .flat_map(|&v| std::iter::repeat_n(v, width))
        .collect::<Vec<_>>();
    for (channel, pos, v) in [(0, 0, 2.), (ic - 1, 55, -3.), (32, 56, 7.), (17, n - 1, 4.)] {
        input[channel * n + pos] = v;
        for c in 0..oc {
            for tap in 0..k {
                let t = stride * pos + tap;
                if (left..left + width).contains(&t) {
                    expected[c * width + t - left] += v * weights[(channel * oc + c) * k + tap];
                }
            }
        }
    }
    let mut data = vec![input.as_slice(), weights.as_slice()];
    if bias {
        data.push(&b);
    }
    let actual = run_static_metal(&g, &data)?;
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(*a, b, "stride {stride} sample {i}");
    }
    Ok(())
}
