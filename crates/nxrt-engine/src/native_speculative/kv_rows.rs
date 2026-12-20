//! Per-head BNSH copies. Derive the byte stride from each individual tensor.
use anyhow::{Result,ensure};
use nxrt_session::Tensor;

pub(super) fn prefix(t:&Tensor,live:usize,active:usize,scratch:&mut Vec<u8>)->Result<Tensor>{
let &[1,heads,cap,width]=t.shape.as_slice() else{anyhow::bail!("Expected a BNSH draft cache, got {:?}",t.shape)};
ensure!(live<=active && active<=cap && cap>0 && width>0,"Invalid draft cache prefix {live}/{active} for {:?}",t.shape);
let row=width*t.dtype.byte_size();
scratch.clear();
scratch.resize(heads*active*row,0);
for h in 0..heads{
let src=h*cap*row;
let dst=h*active*row;
scratch[dst..dst+live*row].copy_from_slice(&t.as_bytes()[src..src+live*row]);
}
Ok(Tensor::from_raw(t.dtype,vec![1,heads,active,width],scratch)?)
}

pub(super) fn write(dst:&mut Tensor,src:&Tensor,pos:usize,count:usize)->Result<()>{
let &[1,heads,cap,width]=dst.shape.as_slice() else{anyhow::bail!("Expected a BNSH draft cache, got {:?}",dst.shape)};
ensure!(cap>0 && count<=cap && src.shape==[1,heads,count,width] && dst.dtype==src.dtype,"Draft update {:?} {:?} incompatible with cache {:?} {:?}. Verify sidecar output bindings",src.shape,src.dtype,dst.shape,dst.dtype);
let row=width*dst.dtype.byte_size();
let start=pos%cap;
let first=count.min(cap-start)*row;
let rest=count*row-first;
let buf=dst.unique_host_bytes_mut()?;
let bytes=src.as_bytes();
for h in 0..heads{
let from=h*count*row;
let base=h*cap*row;
let to=base+start*row;
buf[to..to+first].copy_from_slice(&bytes[from..from+first]);
buf[base..base+rest].copy_from_slice(&bytes[from+first..from+first+rest]);
}
Ok(())
}
