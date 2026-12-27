//! MLX borrows a Rust primitive for shape inference and GPU evaluation. Only
//! immutable, thread-safe payloads can cross the asynchronous stream boundary.
use super::Array;
use crate::sys::mlx::*;
use std::any::Any;
use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::OnceLock;

pub(crate) type Result<T> = std::result::Result<T, String>;
pub(crate) type Spec = (Vec<i32>, mlx_dtype);
pub(crate) trait Primitive: Send + Sync + PartialEq + 'static {
    fn name(&self) -> &'static CStr;
    fn infer(&self, inputs: &[View<'_>]) -> Result<Vec<Spec>>;
    fn encode<'a>(
        &self,
        ctx: &Encoder<'a>,
        inputs: &[View<'a>],
        outputs: &[View<'a>],
    ) -> Result<()>;
}

struct Payload {
    state: Box<dyn Any + Send + Sync>,
    name: &'static CStr,
}
fn check(f: impl FnOnce(*mut NxrtMlxError) -> i32) -> Result<()> {
    let mut e = NxrtMlxError { message: [0; 768] };
    if f(&mut e) == 0 {
        return Ok(());
    }
    // The C++ guard always terminates the error with snprintf.
    Err(unsafe { CStr::from_ptr(e.message.as_ptr()) }
        .to_string_lossy()
        .into_owned())
}
fn callback(p: &Payload, error: *mut NxrtMlxError, f: impl FnOnce() -> Result<()>) -> i32 {
    let msg = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => return 0,
        Ok(Err(e)) => e,
        Err(_) => "Rust callback panicked while processing the MLX graph".into(),
    };
    let text = format!("{}: {msg}", p.name.to_string_lossy());
    let dst = unsafe { &mut (*error).message };
    for (d, b) in dst.iter_mut().zip(text.bytes()) {
        *d = b as _;
    }
    dst[dst.len() - 1] = 0;
    1
}
unsafe extern "C" fn release(state: *mut c_void) {
    // The bridge consumes the sole Box on all construction and destruction paths.
    let _ = catch_unwind(|| drop(unsafe { Box::from_raw(state.cast::<Payload>()) }));
}
unsafe extern "C" fn equal<P: Primitive>(a: *const c_void, b: *const c_void) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        let a=unsafe{&*a.cast::<Payload>()};
        let b=unsafe{&*b.cast::<Payload>()};
        matches!((a.state.downcast_ref::<P>(),b.state.downcast_ref::<P>()),(Some(a),Some(b)) if a==b)
    })).unwrap_or(false)
}
unsafe extern "C" fn infer<P: Primitive>(
    state: *const c_void,
    args: *const mlx_array,
    n: usize,
    sink: *mut c_void,
    error: *mut NxrtMlxError,
) -> i32 {
    let payload = unsafe { &*state.cast::<Payload>() };
    callback(payload, error, || {
        let op = payload
            .state
            .downcast_ref::<P>()
            .ok_or("wrong primitive type")?;
        let views = unsafe { std::slice::from_raw_parts(args.cast::<View>(), n) };
        for (shape, dtype) in op.infer(views)? {
            validate_size(&shape, dtype)?;
            check(|e| unsafe { nxrt_mlx_output(sink, shape.as_ptr(), shape.len(), dtype, e) })?;
        }
        Ok(())
    })
}
unsafe extern "C" fn encode<P: Primitive>(
    state: *const c_void,
    args: *const mlx_array,
    n: usize,
    out: *const mlx_array,
    m: usize,
    ctx: *mut c_void,
    error: *mut NxrtMlxError,
) -> i32 {
    let payload = unsafe { &*state.cast::<Payload>() };
    callback(payload, error, || {
        let op = payload
            .state
            .downcast_ref::<P>()
            .ok_or("wrong primitive type")?;
        let args = unsafe { std::slice::from_raw_parts(args.cast::<View>(), n) };
        let out = unsafe { std::slice::from_raw_parts(out.cast::<View>(), m) };
        op.encode(&Encoder(ctx, PhantomData), args, out)
    })
}

fn validate_size(shape: &[i32], dtype: mlx_dtype) -> Result<()> {
    let size = unsafe { mlx_dtype_size(dtype) };
    shape
        .iter()
        .try_fold(size, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| format!("invalid MLX allocation shape {shape:?} for dtype {dtype}"))?;
    Ok(())
}

/// Inputs are borrowed from the translation arena. MLX retains its own copies.
pub(crate) fn apply<const N: usize, P: Primitive>(
    op: P,
    stream: mlx_stream,
    inputs: &[mlx_array],
) -> Result<[Array; N]> {
    if stream.ctx.is_null() || inputs.is_empty() || inputs.iter().any(|a| a.ctx.is_null()) || N == 0
    {
        return Err(format!(
            "{} needs live MLX inputs, outputs and stream",
            op.name().to_string_lossy()
        ));
    }
    let name = op.name();
    let payload = Box::new(Payload {
        state: Box::new(op),
        name,
    });
    let api = NxrtMlxPrimitive {
        state: Box::into_raw(payload).cast(),
        name: name.as_ptr(),
        release: Some(release),
        equal: Some(equal::<P>),
        infer: Some(infer::<P>),
        encode: Some(encode::<P>),
    };
    let mut outputs = [mlx_array {
        ctx: ptr::null_mut(),
    }; N];
    let status = check(|error| unsafe {
        nxrt_mlx_apply(
            api,
            stream,
            inputs.as_ptr(),
            inputs.len(),
            outputs.as_mut_ptr(),
            N,
            error,
        )
    });
    let owned = outputs.map(Array::from_raw);
    status?;
    Ok(owned)
}

/// A view cannot escape the MLX callback, including when it refers to encoder scratch.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub(crate) struct View<'a>(mlx_array, PhantomData<&'a ()>);
impl<'a> View<'a> {
    pub fn shape(self) -> &'a [i32] {
        let rank = unsafe { mlx_array_ndim(self.0) };
        if rank == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(mlx_array_shape(self.0), rank) }
    }
    pub fn dtype(self) -> mlx_dtype {
        unsafe { mlx_array_dtype(self.0) }
    }
    pub fn len(self) -> usize {
        unsafe { mlx_array_size(self.0) }
    }
    pub fn contiguous(self) -> bool {
        let mut c = false;
        unsafe { _mlx_array_is_row_contiguous(&mut c, self.0) == 0 && c }
    }
    pub fn address(self) -> Result<(usize, usize)> {
        let (mut addr, mut offset) = (0, 0);
        check(|e| unsafe { nxrt_mlx_address(self.0, &mut addr, &mut offset, e) })?;
        Ok((addr, offset))
    }
    // Call only on row-contiguous operands during encoding. MLX data()
    // already includes the slice offset. Empty inputs touch no memory.
    fn byte_span(self) -> Result<(usize, usize)> {
        let len = self.len();
        if len == 0 {
            return Ok((0, 0));
        }
        let start = self.address()?.0;
        let bytes = len
            .checked_mul(unsafe { mlx_array_itemsize(self.0) })
            .filter(|&n| n > 0 && start != 0 && start.checked_add(n).is_some())
            .ok_or("invalid Metal state buffer range, check input shape and backing storage")?;
        Ok((start, bytes))
    }
    pub fn allocate(self) -> Result<()> {
        check(|e| unsafe { nxrt_mlx_allocate(self.0, e) })
    }
    pub fn share(self, src: Self) -> Result<()> {
        if self.shape() != src.shape() || self.dtype() != src.dtype() {
            return Err("shared MLX outputs require identical layouts".into());
        }
        check(|e| unsafe { nxrt_mlx_share(self.0, src.0, e) })
    }
}

/// Inputs may share read-only storage. Each external write must be
/// disjoint from every other live operand, including other destinations.
/// Validate evaluated, row-contiguous views before encoding any copy or
/// kernel. An inactive destination is a placeholder and is never accessed.
pub(crate) fn check_state_writes<const N: usize>(
    inputs: &[View<'_>],
    first: usize,
    active: [bool; N],
) -> Result<()> {
    if !active.contains(&true) {
        return Ok(());
    }
    let mut spans = [None; N];
    for (slot, write) in active.into_iter().enumerate() {
        if write {
            let i = first + slot;
            spans[slot] = Some((i, inputs[i].byte_span()?));
        }
    }
    for (j, input) in inputs.iter().enumerate() {
        let (addr, size) = if (first..first + N).contains(&j) {
            let Some((_, span)) = spans[j - first] else {
                continue;
            };
            span
        } else {
            input.byte_span()?
        };
        for &(i, (dst, bytes)) in spans.iter().flatten() {
            if i != j && crate::shadow::ranges_overlap(dst, bytes, addr, size) {
                return Err(format!(
                    "Metal state destination at input {i} overlaps input {j}, provide disjoint buffers"
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn state_writes_check_evaluated_metal_slices_before_dispatch() {
    crate::mlx::install_error_handler();
    let stream = crate::mlx::Stream::new_default_gpu();
    let values = [2.0f32; 32];
    let array = Array::from_data(values.as_ptr().cast(), &[32], mlx_dtype__MLX_FLOAT32);
    let slice = |start: i32, stop: i32| {
        let mut raw = unsafe { mlx_array_new() };
        // SAFETY: the one-dimensional bounds stay live for the synchronous
        // slice call. Each retained array is evaluated before borrowing it.
        assert_eq!(
            unsafe {
                mlx_slice(
                    &mut raw,
                    array.as_raw(),
                    &start,
                    1,
                    &stop,
                    1,
                    &1,
                    1,
                    stream.as_raw(),
                )
            },
            0
        );
        let part = Array::from_raw(raw);
        assert_eq!(unsafe { mlx_array_eval(part.as_raw()) }, 0);
        part
    };
    let left = slice(0, 8);
    let middle = slice(4, 12);
    let right = slice(8, 16);
    let empty = slice(4, 4);
    fn view(array: &Array) -> View<'_> {
        View(array.as_raw(), PhantomData)
    }
    let (a, b, c, zero) = (view(&left), view(&middle), view(&right), view(&empty));
    assert_eq!(b.address().unwrap().0, a.address().unwrap().0 + 16);
    // A write can straddle two adjacent slots, even at 16-byte alignment.
    for pair in [[a, b], [b, a], [b, c], [a, a]] {
        let error = check_state_writes(&pair, 1, [true]).unwrap_err();
        assert!(
            error.contains("destination at input 1 overlaps input 0"),
            "{error}"
        );
    }
    assert!(check_state_writes(&[zero, a, b], 1, [true, true]).is_err());
    assert!(check_state_writes(&[zero, a, c, b], 1, [true, true]).is_err());
    check_state_writes(&[zero, a, c], 1, [true, true]).unwrap();
    check_state_writes(&[a, a, c, c], 2, [true, false]).unwrap();
    check_state_writes(&[a, a, c, c], 2, [false, true]).unwrap();
    check_state_writes(&[a, a, b], 1, [false, false]).unwrap();
}

pub(crate) struct Encoder<'a>(*mut c_void, PhantomData<&'a ()>);
pub(crate) enum Arg<'a> {
    Read(View<'a>),
    Write(View<'a>),
    Words(&'a [u32]),
}
struct Library(*mut c_void);
// Metal libraries are immutable and retained across all device submissions.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe { nxrt_mlx_library_free(self.0) }
    }
}
pub(crate) struct ShaderLibrary {
    bytes: &'static [u8],
    loaded: OnceLock<(usize, Library)>,
}
impl ShaderLibrary {
    pub const fn new(bytes: &'static [u8]) -> Self {
        Self {
            bytes,
            loaded: OnceLock::new(),
        }
    }
    fn load(&self, encoder: &Encoder<'_>) -> Result<&Library> {
        let mut device = 0;
        check(|e| unsafe { nxrt_mlx_device_id(encoder.0, &mut device, e) })?;
        if self.loaded.get().is_none() {
            if self.bytes.is_empty() {
                return Err(
                    "Metal library unavailable, rebuild using a supported Xcode Metal toolchain"
                        .into(),
                );
            }
            let mut handle = ptr::null_mut();
            check(|e| unsafe {
                nxrt_mlx_library(
                    encoder.0,
                    self.bytes.as_ptr(),
                    self.bytes.len(),
                    &mut handle,
                    e,
                )
            })?;
            let _ = self.loaded.set((device, Library(handle)));
        }
        let (id, lib) = self
            .loaded
            .get()
            .ok_or("MLX Metal library failed to initialize")?;
        if device != *id {
            return Err("MLX stream device differs from the loaded Metal library".into());
        }
        Ok(lib)
    }
}
impl<'a> Encoder<'a> {
    pub fn scratch(&self, shape: &[i32], dtype: mlx_dtype) -> Result<View<'a>> {
        validate_size(shape, dtype)?;
        let mut raw = mlx_array {
            ctx: ptr::null_mut(),
        };
        check(|e| unsafe {
            nxrt_mlx_scratch(self.0, shape.as_ptr(), shape.len(), dtype, &mut raw, e)
        })?;
        Ok(View(raw, PhantomData))
    }
    pub fn barrier(&self) -> Result<()> {
        check(|e| unsafe { nxrt_mlx_barrier(self.0, e) })
    }
    pub fn dispatch(
        &self,
        lib: &ShaderLibrary,
        name: &CStr,
        args: &[Arg<'_>],
        grid: [usize; 3],
        threads: usize,
    ) -> Result<()> {
        let lib = lib.load(self)?;
        let mut bindings = [NxrtMlxBinding {
            array: mlx_array {
                ctx: ptr::null_mut(),
            },
            bytes: ptr::null(),
            size: 0,
            write: false,
        }; 31];
        if args.len() > bindings.len() || grid.contains(&0) || threads == 0 {
            return Err(format!(
                "invalid Metal dispatch for {name:?}, grid {grid:?}, {} bindings",
                args.len()
            ));
        }
        for (b, a) in bindings.iter_mut().zip(args) {
            match a {
                Arg::Read(v) | Arg::Write(v) => {
                    b.array = v.0;
                    b.write = matches!(a, Arg::Write(_));
                }
                Arg::Words(w) => {
                    b.bytes = w.as_ptr().cast();
                    b.size = std::mem::size_of_val(*w);
                }
            }
        }
        check(|e| unsafe {
            nxrt_mlx_dispatch(
                self.0,
                lib.0,
                name.as_ptr(),
                bindings.as_ptr(),
                args.len(),
                grid.as_ptr(),
                [threads, 1, 1].as_ptr(),
                e,
            )
        })
        .map_err(|e| format!("Metal dispatch {name:?} failed: {e}"))
    }
    pub fn aligned<const N: usize>(
        &self,
        lib: &ShaderLibrary,
        copy: &CStr,
        mut inputs: [View<'a>; N],
        alignment: [usize; N],
    ) -> Result<[View<'a>; N]> {
        let mut copied = false;
        for (a, align) in inputs.iter_mut().zip(alignment) {
            let (addr, offset) = a.address()?;
            if (addr | offset) % align == 0 {
                continue;
            }
            let tmp = self.scratch(a.shape(), a.dtype())?;
            let bytes = a.len() * unsafe { mlx_dtype_size(a.dtype()) };
            if bytes != 0 {
                self.dispatch(
                    lib,
                    copy,
                    &[
                        Arg::Read(*a),
                        Arg::Write(tmp),
                        Arg::Words(&[bytes as u32, (bytes >> 32) as u32]),
                    ],
                    [bytes.min(65536).div_ceil(256), 1, 1],
                    256,
                )?;
                copied = true;
            }
            *a = tmp;
        }
        if copied {
            self.barrier()?
        }
        Ok(inputs)
    }
}

/// Own the MLX CustomKernel, never its placeholder inputs.
#[derive(PartialEq)]
pub(crate) struct Captured(*mut c_void);
// As with mlx-c's Metal factory, the immutable primitive is shared by MLX evaluations.
unsafe impl Send for Captured {}
unsafe impl Sync for Captured {}
impl Drop for Captured {
    fn drop(&mut self) {
        unsafe { nxrt_mlx_capture_free(self.0) }
    }
}
impl Captured {
    pub fn new(graph: &Array) -> Result<Self> {
        let mut p = ptr::null_mut();
        check(|e| unsafe { nxrt_mlx_capture(graph.as_raw(), &mut p, e) })?;
        Ok(Self(p))
    }
    pub fn eval(&self, ctx: &Encoder<'_>) -> Result<()> {
        check(|e| unsafe { nxrt_mlx_delegate(ctx.0, self.0, e) })
    }
}
pub(crate) fn device_supports_nax(stream: mlx_stream) -> bool {
    if !cfg!(has_metal4_nax) {
        return false;
    }
    let mut arch = [0; 128];
    let (mut family, mut available) = (false, false);
    check(|e| unsafe {
        nxrt_mlx_device_info(
            stream,
            arch.as_mut_ptr(),
            arch.len(),
            &mut family,
            &mut available,
            e,
        )
    })
    .is_ok()
        && family
        && available
        && architecture_supports_nax(unsafe { CStr::from_ptr(arch.as_ptr()) }.to_bytes())
}
pub(crate) fn architecture_supports_nax(arch: &[u8]) -> bool {
    let Some((&tier, stem)) = arch.split_last() else {
        return false;
    };
    let Some(rest) = stem
        .rsplit(|&c| c == b'_')
        .next()
        .and_then(|s| s.strip_prefix(b"g"))
    else {
        return false;
    };
    if !tier.is_ascii_alphabetic() || rest.is_empty() || !rest.iter().all(u8::is_ascii_digit) {
        return false;
    }
    let generation = rest.iter().fold(0u32, |v, c| {
        v.saturating_mul(10).saturating_add((c - b'0') as u32)
    });
    generation
        >= if tier.eq_ignore_ascii_case(&b'p') {
            18
        } else {
            17
        }
}
