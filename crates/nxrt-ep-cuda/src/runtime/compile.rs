use super::*;

impl CudaRuntime {
    pub(super) fn compile_nvrtc_cubin(
        &self,
        module_key: &'static str,
        src: &str,
        include_paths: &[String],
    ) -> Result<Vec<u8>> {
        let source = CString::new(src).map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep: compiling NVRTC module '{module_key}': source contains a NUL byte"
            ))
        })?;
        let name = CString::new(module_key).expect("static module key cannot contain a NUL byte");
        let program =
            cudarc::nvrtc::result::create_program(source.as_c_str(), Some(name.as_c_str()))
                .map_err(|error| {
                    EpError::KernelFailed(format!(
                        "cuda_ep: creating NVRTC CUBIN module '{module_key}': {error:?}"
                    ))
                })?;
        let mut options = include_paths
            .iter()
            .map(|path| format!("--include-path={path}"))
            .collect::<Vec<_>>();
        options.push(format!("--gpu-architecture={}", self.cubin_arch));

        // SAFETY: `program` is live until the matching destroy call below.
        let compile_result = unsafe { cudarc::nvrtc::result::compile_program(program, &options) };
        if let Err(error) = compile_result {
            // SAFETY: compilation may fail, but the live program still owns its log.
            let log = unsafe { cudarc::nvrtc::result::get_program_log(program) }
                .ok()
                .map(|bytes| {
                    // SAFETY: NVRTC returns a NUL-terminated compiler log.
                    unsafe { CStr::from_ptr(bytes.as_ptr()) }
                        .to_string_lossy()
                        .into_owned()
                })
                .unwrap_or_else(|| "<compiler log unavailable>".into());
            // SAFETY: this is the single destroy for the live program.
            let _ = unsafe { cudarc::nvrtc::result::destroy_program(program) };
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: compiling NVRTC CUBIN module '{module_key}' failed ({error:?}); compiler log:\n{log}"
            )));
        }

        let cubin: Result<Vec<u8>> = (|| {
            let mut size = 0usize;
            // SAFETY: `program` compiled successfully and `size` is writable.
            unsafe { cudarc::nvrtc::sys::nvrtcGetCUBINSize(program, &mut size) }
                .result()
                .map_err(|error| {
                    EpError::KernelFailed(format!(
                        "cuda_ep: getting NVRTC CUBIN size for '{module_key}': {error:?}"
                    ))
                })?;
            let mut image = vec![0u8; size];
            // SAFETY: `image` has the exact size reported by NVRTC.
            unsafe { cudarc::nvrtc::sys::nvrtcGetCUBIN(program, image.as_mut_ptr().cast()) }
                .result()
                .map_err(|error| {
                    EpError::KernelFailed(format!(
                        "cuda_ep: getting NVRTC CUBIN for '{module_key}': {error:?}"
                    ))
                })?;
            Ok(image)
        })();
        // SAFETY: this is the single destroy for the live program.
        let destroy_result = unsafe { cudarc::nvrtc::result::destroy_program(program) };
        let image = cubin?;
        destroy_result.map_err(|error| {
            EpError::KernelFailed(format!(
                "cuda_ep: destroying NVRTC CUBIN program '{module_key}': {error:?}"
            ))
        })?;
        Ok(image)
    }

    pub fn require_nvrtc_half_headers(&self, op: &str) -> Result<()> {
        // Ask for the header this actually needs rather than for a non-empty
        // include list. The list may be non-empty because the `crt/` tree from
        // `nvidia-cuda-nvcc` was found while `cuda_fp16.h` is still missing, and
        // then this would wave the kernel through to fail inside NVRTC instead.
        if !nvrtc_include_paths()
            .iter()
            .any(|path| Path::new(path).join("cuda_fp16.h").is_file())
        {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: f16/bf16 NVRTC kernels require cuda_fp16.h and cuda_bf16.h. \
                 Install the CUDA runtime headers (for pip CUDA 13: `pip install \
                 nvidia-cuda-runtime`; alternatively set CUDA_HOME/CUDA_PATH)."
            )));
        }
        Ok(())
    }

    /// Headers the tensor-core kernels need on top of the half-precision ones.
    ///
    /// `mma.h` ships in `nvidia-cuda-runtime`, but it includes `crt/mma.h`,
    /// which ships in `nvidia-cuda-nvcc`. Installing only the first gets as far
    /// as NVRTC and then fails with
    /// `catastrophic error: cannot open source file "crt/mma.h"` — an error
    /// that names a file rather than the wheel that carries it, which is a long
    /// detour from the fix.
    pub fn require_nvrtc_tensor_core_headers(&self, op: &str) -> Result<()> {
        self.require_nvrtc_half_headers(op)?;
        if !nvrtc_include_paths()
            .iter()
            .any(|path| Path::new(path).join("crt/mma.h").is_file())
        {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: tensor-core NVRTC kernels include <mma.h>, which needs the crt/ \
                 headers. These are packaged separately from the CUDA runtime headers: `pip \
                 install nvidia-cuda-nvcc` (alternatively set CUDA_HOME/CUDA_PATH to a full \
                 toolkit, which carries both)."
            )));
        }
        Ok(())
    }

    pub fn bind(&self) -> Result<()> {
        self.context
            .bind_to_thread()
            .map_err(|e| driver_err("bind_to_thread", e))
    }

    /// Check allocation metadata only; this neither retains the producer nor
    /// orders its work, and must not be used as an import by itself.
    pub(crate) fn validate_foreign_device_range(&self, ptr: CUdeviceptr, len: usize) -> Result<()> {
        self.bind()?;
        validate_bound_foreign_device_range(&self.context, ptr, len)
    }
}
