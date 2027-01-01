#[test]
fn no_module_outside_this_one_instantiates_run_chunked() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut offenders = Vec::new();
    let mut stack = vec![dir];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).expect("read src") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.extension().is_some_and(|e| e == "rs")
                && path.file_name().is_some_and(|f| f != "simd_activations.rs")
            {
                let text = std::fs::read_to_string(&path).expect("read source");
                for (i, line) in text.lines().enumerate() {
                    // `run_chunked_fn(` and `run_chunked_rows(` are fine: the
                    // first is not generic, the second is only used here.
                    if line.trim_start().starts_with("//") {
                        continue;
                    }
                    // Match the identifier on a word boundary, then require
                    // the next non-space token to open a call or a
                    // turbofish. That accepts `run_chunked(`, `run_chunked
                    // ::<T>(` and `run_chunked ()`, while rejecting
                    // `run_chunked_fn`, `run_chunked_rows`, test names like
                    // `silu_reaches_run_chunked_parallel_branch`, and prose
                    // that does not go on to open a call. It is a
                    // heuristic, not a parser: a call spelled through an
                    // aliased import, split across two lines, or generated
                    // by a macro would slip past it, and the literal text
                    // `run_chunked(` inside a string would trip it. It
                    // catches the accidental case, which is a plain call
                    // added in another module.
                    let is_word = |c: char| c.is_alphanumeric() || c == '_';
                    let calls = line.match_indices("run_chunked").any(|(at, _)| {
                        let before_ok = line[..at].chars().next_back().is_none_or(|c| !is_word(c));
                        let rest = line[at + "run_chunked".len()..].trim_start();
                        before_ok && (rest.starts_with('(') || rest.starts_with("::<"))
                    });
                    if calls {
                        offenders.push(format!("{}:{}", path.display(), i + 1));
                    }
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "run_chunked is generic and must only be instantiated inside \
             simd_activations.rs; instantiating it elsewhere repartitioned the \
             crate's codegen units and cost up to 2.3x (Sqrt; 1.7-1.8x on Tanh and Sigmoid). Use \
             run_chunked_fn or add a wrapper next to clip_chunked instead. \
             Offending call sites: {offenders:?}"
    );
}

/// The host branch is cold, and inlining it into `run_chunked` costs 34%.
///
/// `try_host`/`try_host_rows` decide with one relaxed load, and the split
/// they guard only runs inside an ORT session whose intra-op pool has been
/// proven parallel. `run_chunked`'s callers, meanwhile, are the hottest
/// elementwise kernels in the crate. When the branch was written inline,
/// `Relu` at 1 Mi and one thread went 236 -> 315 us with no runtime path
/// change at all -- the same codegen-unit repartitioning as above. Adding
/// an `eprintln!` for diagnosis moved it back to 237 us, which is how the
/// cause was identified. `#[inline(never)]` pins it.
#[test]
fn the_host_branch_stays_outlined() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/kernels/simd_activations.rs");
    let text = std::fs::read_to_string(&path).expect("read source");
    for name in ["fn try_host<F>", "fn try_host_rows<F>"] {
        let at = text.find(name).unwrap_or_else(|| panic!("{name} exists"));
        assert!(
            text[..at]
                .lines()
                .next_back()
                .is_some_and(|l| l.trim() == "#[inline(never)]"),
            "{name} must be preceded by #[inline(never)]: inlining the host \
                 branch into run_chunked repartitioned codegen units and cost \
                 Relu 34% at 1 Mi (236 -> 315 us) with no path change"
        );
    }
}
