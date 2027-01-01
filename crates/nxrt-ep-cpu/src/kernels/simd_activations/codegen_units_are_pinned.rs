/// Both shipping profiles must still build this crate as a single codegen
/// unit.
///
/// `bench` is checked too because a per-package override does not inherit
/// from `release`, so dropping it would leave `cargo bench` measuring the
/// de-vectorized build -- the one place a wrong number is most expensive.
#[test]
fn the_workspace_pins_one_codegen_unit_for_this_crate() {
    for profile in ["release", "bench"] {
        assert_pinned(profile);
    }
}

fn assert_pinned(profile: &str) {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("crates/<pkg> has a workspace root two levels up")
        .join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest)
        .unwrap_or_else(|e| panic!("read {}: {e}", manifest.display()));
    let header = format!("[profile.{profile}.package.nxrt-ep-cpu]");
    let Some(start) = text.find(&header) else {
        panic!(
            "{} no longer contains {header}; building this crate as the \
                 default sixteen codegen units de-vectorizes the AVX2 \
                 elementwise kernels and costs up to 2.65x",
            manifest.display()
        );
    };
    let section = &text[start + header.len()..];
    let section = &section[..section.find("\n[").unwrap_or(section.len())];
    let pinned = section.lines().any(|line| {
        let line = line.trim();
        line.starts_with("codegen-units")
            && line.split_once('=').is_some_and(|(_, value)| {
                // Tolerate an inline comment: the most likely future edit to
                // this line is someone explaining it, and a guard that fails
                // on its own documentation teaches people to delete it.
                let value = value.split('#').next().unwrap_or(value);
                value.trim().trim_end_matches(',') == "1"
            })
    });
    assert!(
        pinned,
        "{header} exists but does not set `codegen-units = 1`; found:{section}"
    );
}
