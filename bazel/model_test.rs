//! Stage real files so model package containment checks work with runfiles.
use std::{
    env, fs, io,
    path::PathBuf,
    process::{Command, ExitCode},
};

fn main() -> io::Result<ExitCode> {
    let mut args = env::args_os().skip(1);
    let harness = fs::canonicalize(args.next().expect("expected a Rust test harness"))?;
    let fixture = PathBuf::from("tests/fixtures").join(args.next().expect("expected a fixture"));
    let tmp = PathBuf::from(env::var_os("TEST_TMPDIR").expect("run with bazel test"));
    for dir in ["crates/nxrt-cli", "crates/nxrt-engine"] {
        fs::create_dir_all(tmp.join(dir))?;
    }
    fs::create_dir_all(tmp.join(&fixture))?;
    for entry in fs::read_dir(&fixture)? {
        let file = entry?;
        fs::copy(file.path(), tmp.join(&fixture).join(file.file_name()))?;
    }
    if let Some(cli) = args.next() {
        fs::copy(cli, tmp.join(format!("nxrt{}", env::consts::EXE_SUFFIX)))?;
    }
    let status = Command::new(harness).current_dir(tmp).status()?;
    Ok(if status.success() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
