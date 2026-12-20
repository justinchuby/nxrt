#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "build_metal.rs"]
mod metal;

fn main() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if std::env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin") {
        metal::build();
    }
}
