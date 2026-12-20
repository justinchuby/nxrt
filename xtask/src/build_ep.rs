//! Native plugin distribution. Cargo identifies the artifact even for a custom
//! target directory. Runtime inputs are explicit, never inferred from PATH.
use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Clone, Copy, ValueEnum)]
enum Provider {
    Cpu,
    Ane,
    Drift,
    Mlx,
    Cuda,
    Amdgpu,
}

#[derive(Args)]
pub(super) struct Arguments {
    provider: Provider,
    /// New directory for the plugin and its optional sidecars.
    #[arg(long)]
    output: PathBuf,
    /// Trusted directory containing Drift libraries, nvidia/ or rocm/.
    #[arg(long, value_name = "DIR")]
    bundle_runtime: Option<PathBuf>,
    #[arg(long)]
    debug: bool,
}

fn library(name: &str) -> String {
    format!(
        "{}{}{}",
        std::env::consts::DLL_PREFIX,
        name,
        std::env::consts::DLL_SUFFIX
    )
}

pub(super) fn run(args: Arguments) -> Result<()> {
    let package = match args.provider {
        Provider::Cpu => "nxrt-ep-cpu-plugin",
        Provider::Ane | Provider::Mlx => {
            let package = if matches!(args.provider, Provider::Mlx) {
                "nxrt-ep-mlx"
            } else {
                "nxrt-ep-ane"
            };
            ensure!(
                cfg!(all(target_os = "macos", target_arch = "aarch64")),
                "build {package} on Apple Silicon macOS"
            );
            package
        }
        Provider::Drift => "nxrt-ep-drift",
        Provider::Cuda => {
            ensure!(
                cfg!(any(target_os = "linux", windows)),
                "build the CUDA plugin on Linux or Windows"
            );
            "nxrt-ep-cuda-plugin"
        }
        Provider::Amdgpu => {
            ensure!(
                cfg!(target_os = "linux"),
                "build the AMD GPU plugin on Linux"
            );
            "nxrt-ep-amdgpu-plugin"
        }
    };
    let filename = library(&package.replace('-', "_"));
    ensure!(
        !args.output.try_exists()?,
        "choose a new output directory to avoid stale libraries: {}",
        args.output.display()
    );
    let mut cargo = Command::new(env!("CARGO"));
    cargo.current_dir(env!("CARGO_MANIFEST_DIR")).args([
        "build",
        "--locked",
        "--lib",
        "--message-format=json-render-diagnostics",
        "-p",
        package,
    ]);
    if !args.debug {
        cargo.arg("--release");
    }
    if matches!(args.provider, Provider::Drift) {
        cargo.arg("--no-default-features");
    }
    let files = if let Some(source) = args.bundle_runtime {
        cargo.args(["--features", "bundle-runtime"]);
        let source = source
            .canonicalize()
            .with_context(|| format!("cannot open runtime directory {}", source.display()))?;
        runtime_files(args.provider, &source)?
    } else {
        if matches!(args.provider, Provider::Cuda) {
            cargo.args(["--features", "cuda"]);
        }
        vec![]
    };
    let result = cargo.stderr(std::process::Stdio::inherit()).output()?;
    ensure!(
        result.status.success(),
        "building {package} failed with {}",
        result.status
    );
    let plugin = result
        .stdout
        .split(|b| *b == b'\n')
        .filter_map(|line| serde_json::from_slice::<serde_json::Value>(line).ok())
        .filter(|event| event["reason"] == "compiler-artifact")
        .find_map(|event| {
            event["filenames"]
                .as_array()?
                .iter()
                .filter_map(|v| v.as_str())
                .map(PathBuf::from)
                .find(|path| {
                    path.file_name()
                        .is_some_and(|file| file == filename.as_str())
                })
        })
        .with_context(|| format!("Cargo did not report {filename}"))?;
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&args.output)?;
    for (source, relative) in files {
        let dest = args.output.join(relative);
        fs::create_dir_all(dest.parent().unwrap())?;
        fs::copy(&source, &dest).with_context(|| format!("cannot stage {}", source.display()))?;
    }
    // Publish the entry point only after every dependency was copied.
    fs::copy(plugin, args.output.join(filename))?;
    Ok(())
}

fn runtime_files(provider: Provider, root: &Path) -> Result<Vec<(PathBuf, PathBuf)>> {
    let mut files = Vec::new();
    match provider {
        Provider::Cpu | Provider::Ane => {
            anyhow::bail!("this plugin needs no redistributable runtime. Omit --bundle-runtime")
        }
        Provider::Mlx => {
            anyhow::bail!(
                "MLX requires the scoped SDK at MLX_PREFIX. Omit --bundle-runtime and keep the SDK installed at that path"
            )
        }
        Provider::Drift => {
            for backend in ["metal", "opencl", "opengl_es", "webgpu"] {
                let name = PathBuf::from(library(&format!("nxrt_drift_{backend}")));
                let path = root.join(&name);
                if path.is_file() {
                    files.push((path, name));
                }
            }
            ensure!(
                !files.is_empty(),
                "no native nxrt_drift_<backend> library in {}",
                root.display()
            );
            let notice = root.join("ML-Drift-LICENSE");
            if notice.is_file() {
                files.push((notice, "ML-Drift-LICENSE".into()));
            }
        }
        Provider::Cuda | Provider::Amdgpu => {
            let tree = match provider {
                Provider::Cuda => "nvidia",
                _ => "rocm",
            };
            collect(root, Path::new(tree), &mut files)?;
            if matches!(provider, Provider::Cuda) {
                check_cuda(&files)?;
            } else {
                for file in [
                    "rocm/lib/libamdhip64.so",
                    "rocm/lib/libmigraphx_c.so",
                    "rocm/lib/libhiprtc.so",
                ] {
                    ensure!(
                        files.iter().any(|(_, p)| p == Path::new(file)),
                        "missing {file} under {}",
                        root.display()
                    );
                }
            }
        }
    }
    Ok(files)
}

// A distribution root is curated by the caller, including redistributable
// libraries, private dependencies, headers, data files and notices.
fn collect(root: &Path, relative: &Path, files: &mut Vec<(PathBuf, PathBuf)>) -> Result<()> {
    let path = root.join(relative);
    let metadata = fs::symlink_metadata(&path)
        .with_context(|| format!("cannot inspect {}", path.display()))?;
    if metadata.is_dir() {
        for entry in fs::read_dir(path)? {
            collect(root, &relative.join(entry?.file_name()), files)?;
        }
    } else {
        let file = path.canonicalize()?;
        ensure!(
            file.starts_with(root) && file.is_file(),
            "expected a file inside the runtime tree at {}",
            path.display()
        );
        let name = relative
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_ascii_lowercase();
        ensure!(
            !name.starts_with("libcuda.so") && name != "nvcuda.dll",
            "exclude host GPU drivers and stubs from {}",
            path.display()
        );
        files.push((file, relative.to_owned()));
    }
    Ok(())
}

fn check_cuda(files: &[(PathBuf, PathBuf)]) -> Result<()> {
    use nxrt_cuda_version_guard::{HostOs, wheel_component_directories};
    let os = if cfg!(windows) {
        HostOs::Windows
    } else {
        HostOs::Linux
    };
    for (component, linux, windows) in [
        ("cuda_runtime", "libcudart.so.13", "cudart64_13.dll"),
        ("cuda_nvrtc", "libnvrtc.so.13", "nvrtc64_130_0.dll"),
        ("cublas", "libcublasLt.so.13", "cublasLt64_13.dll"),
        ("cublas", "libcublas.so.13", "cublas64_13.dll"),
        ("cufft", "libcufft.so.12", "cufft64_12.dll"),
        ("nvjitlink", "libnvJitLink.so.13", "nvJitLink_130_0.dll"),
        ("cudnn", "libcudnn.so.9", "cudnn64_9.dll"),
    ] {
        let name = if cfg!(windows) { windows } else { linux };
        let dirs = wheel_component_directories(component, os);
        ensure!(
            dirs.iter()
                .any(|dir| files.iter().any(|(_, p)| *p == dir.join(name))),
            "missing {name} in the NVIDIA runtime tree. Supply the complete CUDA 13 redistributable layout with headers and private dependencies"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_keeps_its_scoped_sdk_external() {
        let err = runtime_files(Provider::Mlx, Path::new(".")).unwrap_err();
        assert!(err.to_string().contains("MLX_PREFIX"));
    }

    #[test]
    fn drift_packages_only_known_native_backends() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        fs::write(root.join(library("unused")), [])?;
        assert!(runtime_files(Provider::Drift, &root).is_err());
        for backend in ["metal", "opencl"] {
            fs::write(root.join(library(&format!("nxrt_drift_{backend}"))), [])?;
        }
        assert_eq!(runtime_files(Provider::Drift, &root)?.len(), 2);
        assert!(runtime_files(Provider::Cpu, &root).is_err());
        Ok(())
    }

    #[test]
    fn rocm_requires_its_entry_points_and_keeps_private_files() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let dir = root.join("rocm/lib");
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("libamdhip64.so"), [])?;
        assert!(runtime_files(Provider::Amdgpu, &root).is_err());
        fs::write(dir.join("libmigraphx_c.so"), [])?;
        fs::write(dir.join("libhiprtc.so"), [])?;
        fs::write(root.join("rocm/LICENSE"), [])?;
        assert_eq!(runtime_files(Provider::Amdgpu, &root)?.len(), 4);
        Ok(())
    }

    #[test]
    fn cuda_bundle_keeps_headers_and_rejects_driver() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let cuda = root.join("nvidia/cu13");
        let dir = cuda.join(if cfg!(windows) { "bin" } else { "lib" });
        fs::create_dir_all(&dir)?;
        fs::create_dir_all(cuda.join("include"))?;
        fs::write(cuda.join("include/cuda_fp16.h"), [])?;
        assert!(runtime_files(Provider::Cuda, &root).is_err());
        let names = if cfg!(windows) {
            [
                "cudart64_13.dll",
                "nvrtc64_130_0.dll",
                "cublasLt64_13.dll",
                "cublas64_13.dll",
                "cufft64_12.dll",
                "nvJitLink_130_0.dll",
                "cudnn64_9.dll",
            ]
        } else {
            [
                "libcudart.so.13",
                "libnvrtc.so.13",
                "libcublasLt.so.13",
                "libcublas.so.13",
                "libcufft.so.12",
                "libnvJitLink.so.13",
                "libcudnn.so.9",
            ]
        };
        for name in names {
            fs::write(dir.join(name), [])?;
        }
        let files = runtime_files(Provider::Cuda, &root)?;
        assert!(
            files
                .iter()
                .any(|(_, p)| p.ends_with("include/cuda_fp16.h"))
        );
        fs::write(dir.join("libcuda.so.1"), [])?;
        assert!(
            runtime_files(Provider::Cuda, &root)
                .unwrap_err()
                .to_string()
                .contains("drivers")
        );
        Ok(())
    }
}
